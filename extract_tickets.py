import json
from pathlib import Path
from typing import Any, Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import call_llm


TICKETS_PATH = Path("data/raw/tickets.csv")
OUTPUTS_DIR = Path("outputs")
JSONL_OUT_PATH = OUTPUTS_DIR / "ticket_extractions.jsonl"
MAX_RETRIES = 2  # up to 2 retries -> 3 total attempts max


CategoryLiteral = Literal[
    "billing",
    "signal",
    "plan_change",
    "cancellation",
    "other",
]


class TicketRecord(BaseModel):
    """Structured support ticket extraction record validated with Pydantic v2."""

    subscriber_id: Optional[str] = None
    category: CategoryLiteral
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def run_schema_checks() -> None:
    """Print three hand-made checks for coercion and ValidationError field/error types."""
    print("=== Pydantic v2 Schema & Coercion Checks ===")

    # 1. String "3" coerces to integer 3 without error
    coerced = TicketRecord(
        subscriber_id="SUB-101",
        category="billing",
        urgency="3",
        wants_refund=False,
    )
    print(
        f"  1. urgency='3' -> coerced to {coerced.urgency!r} ({type(coerced.urgency).__name__}), no ValidationError"
    )

    # 2. Out-of-range urgency=9 raises ValidationError on field 'urgency'
    try:
        TicketRecord(
            subscriber_id="SUB-102",
            category="signal",
            urgency=9,
            wants_refund=False,
        )
    except ValidationError as exc:
        first_err = exc.errors()[0]
        field_name = ".".join(str(p) for p in first_err.get("loc", ()))
        err_type = first_err.get("type", "")
        print(
            f"  2. urgency=9 -> raised {type(exc).__name__} on field '{field_name}' (type={err_type})"
        )

    # 3. Invalid category="refund" raises ValidationError on field 'category'
    try:
        TicketRecord(
            subscriber_id="SUB-103",
            category="refund",
            urgency=2,
            wants_refund=True,
        )
    except ValidationError as exc:
        first_err = exc.errors()[0]
        field_name = ".".join(str(p) for p in first_err.get("loc", ()))
        err_type = first_err.get("type", "")
        print(
            f"  3. category='refund' -> raised {type(exc).__name__} on field '{field_name}' (type={err_type})"
        )


def build_prompt_and_parser() -> tuple[ChatPromptTemplate, PydanticOutputParser]:
    """Create PydanticOutputParser for TicketRecord and partial ChatPromptTemplate."""
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "TICKET EXTRACTOR\n{format_instructions}"),
            ("human", "{ticket_text}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())
    return prompt, parser


def extract_single_ticket(
    raw_text: str,
    prompt: ChatPromptTemplate,
    parser: PydanticOutputParser,
) -> tuple[str, int, Optional[dict[str, Any]]]:
    """Run extraction with up to MAX_RETRIES on OutputParserException; return status, attempts, record."""
    prompt_value = prompt.invoke({"ticket_text": raw_text})
    messages: list[dict[str, str]] = []
    for msg in prompt_value.to_messages():
        if msg.type == "system":
            role = "system"
        elif msg.type == "ai":
            role = "assistant"
        else:
            role = "user"
        messages.append({"role": role, "content": str(msg.content)})

    for attempt in range(1, MAX_RETRIES + 2):  # 1, 2, 3 (1 initial + up to 2 retries)
        raw_reply = call_llm(messages)
        try:
            parsed: TicketRecord = parser.parse(raw_reply)
            record_dict = json.loads(parsed.model_dump_json())
            return "ok", attempt, record_dict
        except OutputParserException as exc:
            if attempt <= MAX_RETRIES:
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})
            else:
                return "manual_review", attempt, None

    return "manual_review", MAX_RETRIES + 1, None


def main() -> None:
    run_schema_checks()

    if not TICKETS_PATH.exists():
        raise FileNotFoundError(f"Required input file not found: {TICKETS_PATH}")

    tickets_df = pd.read_csv(TICKETS_PATH, keep_default_na=False)
    assert len(tickets_df) == 150, f"Expected 150 tickets, got {len(tickets_df)}"

    prompt, parser = build_prompt_and_parser()

    mock_llm.reset()
    results: list[dict[str, Any]] = []

    for _, row in tickets_df.iterrows():
        ticket_id = str(row["ticket_id"])
        raw_text = str(row["text"])  # exact raw text from tickets.csv
        status, attempts, record = extract_single_ticket(raw_text, prompt, parser)
        results.append(
            {
                "ticket_id": ticket_id,
                "status": status,
                "attempts": attempts,
                "record": record,
            }
        )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with JSONL_OUT_PATH.open("w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item) + "\n")

    ok_attempt1 = sum(1 for r in results if r["status"] == "ok" and r["attempts"] == 1)
    ok_retry = sum(1 for r in results if r["status"] == "ok" and r["attempts"] > 1)
    manual_count = sum(1 for r in results if r["status"] == "manual_review")
    valid_records = [r["record"] for r in results if r["status"] == "ok" and r["record"] is not None]
    refund_true_count = sum(1 for rec in valid_records if rec.get("wants_refund") is True)
    null_sub_count = sum(1 for rec in valid_records if rec.get("subscriber_id") is None)

    print("\n=== Extraction Summary (All 150 Tickets) ===")
    print(f"  Valid on attempt 1: {ok_attempt1}")
    print(f"  Valid after retry:  {ok_retry}")
    print(f"  Manual review:      {manual_count}")
    print(f"  Valid records:      {len(valid_records)} (wants_refund=True: {refund_true_count}, subscriber_id=None: {null_sub_count})")
    print(f"  Total post calls:   {mock_llm._state['calls']}")
    print(f"  Saved JSONL to:     {JSONL_OUT_PATH}")


if __name__ == "__main__":
    main()