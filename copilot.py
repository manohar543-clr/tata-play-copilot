import json
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

import mock_llm
from features import (
    DEFAULT_CLEAN_RECH_PATH,
    DEFAULT_CLEAN_SUBS_PATH,
    DEFAULT_DB_PATH,
    SNAP_DATE,
    build_feature_row_for_subscriber,
)
from llm_client import call_llm
from rag_policy_assistant import POLICIES_DIR, build_rag_index, format_context_block, load_policy_chunks


PRIORITY_CSV_PATH = Path("outputs/retention_priority.csv")
SEGMENTS_CSV_PATH = Path("outputs/segments.csv")
MODEL_JOBLIB_PATH = Path("outputs/churn_model.joblib")
BRIEFS_OUT_PATH = Path("outputs/retention_briefs.jsonl")
MAX_VALIDATION_RETRIES = 2


RiskBandLiteral = Literal["High", "Medium", "Low"]


class RetentionBrief(BaseModel):
    """Validated retention brief returned for a priority subscriber."""

    subscriber_id: str
    risk_band: RiskBandLiteral
    recommended_action: str
    policy_source: str


def assign_risk_band(probability: float) -> RiskBandLiteral:
    """Assign risk band from churn probability: >=0.40 High, >=0.20 Medium, else Low."""
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def build_brief_prompt_and_parser() -> tuple[ChatPromptTemplate, PydanticOutputParser]:
    """Build prompt template and PydanticOutputParser for RetentionBrief."""
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    system_template = (
        "RETENTION BRIEF ASSISTANT. Produce one valid JSON object only matching the schema below.\n"
        "Use ONLY the provided POLICY CONTEXT for retention offers, actions, and policy_source.\n"
        "Do not invent outside facts, numbers, or policy filenames.\n"
        "{format_instructions}"
    )
    human_template = (
        "FACTS:\n"
        "subscriber_id: {subscriber_id}\n"
        "risk_band: {risk_band}\n"
        "tenure_months: {tenure_months}\n"
        "failed_recharges_6m: {failed_recharges_6m}\n"
        "segment: {segment_name}\n\n"
        "{policy_context_block}"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_template),
            ("human", human_template),
        ]
    ).partial(format_instructions=parser.get_format_instructions())
    return prompt, parser


def verify_brief_consistency(
    brief: RetentionBrief,
    expected_subscriber_id: str,
    expected_risk_band: str,
    valid_policy_files: set[str],
) -> None:
    """Enforce ID, risk_band, and policy_source filename consistency rules."""
    if brief.subscriber_id.strip() != expected_subscriber_id:
        raise ValueError(
            f"subscriber_id mismatch: got {brief.subscriber_id!r}, expected {expected_subscriber_id!r}"
        )
    if brief.risk_band != expected_risk_band:
        raise ValueError(
            f"risk_band mismatch: got {brief.risk_band!r}, expected {expected_risk_band!r}"
        )
    if brief.policy_source.strip() not in valid_policy_files:
        raise ValueError(
            f"policy_source {brief.policy_source!r} is not in {sorted(valid_policy_files)}"
        )


def build_brief(
    subscriber_id: str,
    p_file: float,
    model,
    retrieve_fn,
    subs_df: pd.DataFrame,
    recharges_df: pd.DataFrame,
    segment_lookup: dict[str, str],
    valid_policy_files: set[str],
    prompt: ChatPromptTemplate,
    parser: PydanticOutputParser,
    db_path: Path = DEFAULT_DB_PATH,
    snap_date: pd.Timestamp = SNAP_DATE,
) -> dict[str, Any]:
    """Generate and validate a retention brief for a single priority subscriber."""
    sid = str(subscriber_id).strip()

    # 1. SQL lookup & feature row via shared features.py
    X_row, tenure_int, failed_int = build_feature_row_for_subscriber(
        subscriber_id=sid,
        subs_df=subs_df,
        recharges_df=recharges_df,
        db_path=db_path,
        snap_date=snap_date,
    )

    # 2. Probability check & risk_band assignment
    p_model = float(model.predict_proba(X_row)[:, 1][0])
    assert abs(float(p_file) - p_model) < 1e-4, (
        f"Probability mismatch for {sid}: file={p_file:.6f} vs model={p_model:.6f}"
    )
    risk_band = assign_risk_band(p_model)

    # 3. Segment lookup & 400/60 policy retrieval (k=3)
    segment_name = segment_lookup.get(sid, "Unknown")
    query_str = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{int(tenure_int)} months tenure and {int(failed_int)} failed recharges"
    )
    hits = retrieve_fn(query_str, k=3)
    context_lines = ["POLICY CONTEXT:"]
    for idx in range(3):
        if idx < len(hits):
            context_lines.append(f"[{hits[idx]['source']}]")
            context_lines.append(hits[idx]["text"])
        else:
            context_lines.append("[]")
            context_lines.append("")
        if idx < 2:
            context_lines.append("")
    policy_context_block = "\n".join(context_lines)

    # 4. Prompt & Pydantic validation with up to 2 retries
    prompt_value = prompt.invoke(
        {
            "subscriber_id": sid,
            "risk_band": risk_band,
            "tenure_months": int(tenure_int),
            "failed_recharges_6m": int(failed_int),
            "segment_name": segment_name,
            "policy_context_block": policy_context_block,
        }
    )
    messages: list[dict[str, str]] = []
    for msg in prompt_value.to_messages():
        if msg.type == "system":
            role = "system"
        elif msg.type == "ai":
            role = "assistant"
        else:
            role = "user"
        messages.append({"role": role, "content": str(msg.content)})

    validated_brief: RetentionBrief | None = None
    attempts_used = 0

    for attempt in range(1, MAX_VALIDATION_RETRIES + 2):
        attempts_used = attempt
        raw_reply = call_llm(messages)
        try:
            parsed: RetentionBrief = parser.parse(raw_reply)
            verify_brief_consistency(
                brief=parsed,
                expected_subscriber_id=sid,
                expected_risk_band=risk_band,
                valid_policy_files=valid_policy_files,
            )
            validated_brief = parsed
            break
        except (OutputParserException, ValueError, Exception) as exc:
            if attempt <= MAX_VALIDATION_RETRIES:
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})
            else:
                raise RuntimeError(
                    f"Failed to produce valid RetentionBrief for {sid} after {attempt} attempts: {exc}"
                ) from exc

    assert validated_brief is not None

    return {
        "subscriber_id": sid,
        "churn_probability": p_model,
        "risk_band": risk_band,
        "tenure_months": int(tenure_int),
        "failed_recharges_6m": int(failed_int),
        "segment_name": segment_name,
        "attempts": attempts_used,
        "brief": json.loads(validated_brief.model_dump_json()),
    }


def main() -> None:
    for path in (
        PRIORITY_CSV_PATH,
        SEGMENTS_CSV_PATH,
        MODEL_JOBLIB_PATH,
        DEFAULT_CLEAN_SUBS_PATH,
        DEFAULT_CLEAN_RECH_PATH,
        DEFAULT_DB_PATH,
        POLICIES_DIR,
    ):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    priority_df = pd.read_csv(PRIORITY_CSV_PATH, keep_default_na=False)
    assert len(priority_df) == 15, f"Expected 15 priority subscribers, got {len(priority_df)}"

    segments_df = pd.read_csv(SEGMENTS_CSV_PATH, keep_default_na=False)
    segment_lookup = {
        str(r["subscriber_id"]).strip(): str(r["segment_name"]).strip()
        for _, r in segments_df.iterrows()
    }

    subs_df = pd.read_csv(DEFAULT_CLEAN_SUBS_PATH, keep_default_na=False)
    recharges_df = pd.read_csv(DEFAULT_CLEAN_RECH_PATH, keep_default_na=False)
    model = joblib.load(MODEL_JOBLIB_PATH)

    policy_records = load_policy_chunks(POLICIES_DIR, size=400, overlap=60)
    assert len(policy_records) == 13, f"Expected 13 chunks for 400/60, got {len(policy_records)}"
    _, retrieve_fn = build_rag_index(policy_records, collection_name="copilot_policies_400_60")

    valid_policy_files = {
        p.name for p in sorted(POLICIES_DIR.iterdir()) if p.is_file()
    }

    prompt, parser = build_brief_prompt_and_parser()

    mock_llm.reset()
    briefs_out: list[dict[str, Any]] = []
    for _, row in priority_df.iterrows():
        sid = str(row["subscriber_id"]).strip()
        p_file = float(row["churn_probability"])
        item = build_brief(
            subscriber_id=sid,
            p_file=p_file,
            model=model,
            retrieve_fn=retrieve_fn,
            subs_df=subs_df,
            recharges_df=recharges_df,
            segment_lookup=segment_lookup,
            valid_policy_files=valid_policy_files,
            prompt=prompt,
            parser=parser,
        )
        briefs_out.append(item)

    BRIEFS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with BRIEFS_OUT_PATH.open("w", encoding="utf-8") as f:
        for obj in briefs_out:
            f.write(json.dumps(obj) + "\n")

    band_counts: dict[str, int] = {}
    action_counts: dict[str, int] = {}
    for entry in briefs_out:
        b = entry["brief"]["risk_band"]
        a = entry["brief"]["recommended_action"]
        band_counts[b] = band_counts.get(b, 0) + 1
        action_counts[a] = action_counts.get(a, 0) + 1

    print(f"=== Retention Copilot Summary ({len(briefs_out)}/15 Valid Briefs) ===")
    print(f"  Risk band counts:         {band_counts}")
    print(f"  Recommended action counts: {action_counts}")
    print(f"  Saved JSONL to:            {BRIEFS_OUT_PATH}")


if __name__ == "__main__":
    main()