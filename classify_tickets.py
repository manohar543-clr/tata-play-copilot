from pathlib import Path
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from llm_client import call_llm


TICKETS_PATH = Path("data/raw/tickets.csv")
FEW_SHOT_PATH = Path("data/raw/few_shot_examples.csv")
OUTPUTS_DIR = Path("outputs")
OUT_CSV_PATH = OUTPUTS_DIR / "ticket_classification.csv"

VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}


def invoke_llm(prompt_value):
    """Convert a LangChain PromptValue to chat dicts and call call_llm."""
    msgs = [
        {
            "role": (
                "assistant"
                if m.type == "ai"
                else ("system" if m.type == "system" else "user")
            ),
            "content": m.content,
        }
        for m in prompt_value.to_messages()
    ]
    return call_llm(msgs)


def load_readable_tickets(csv_path: Path = TICKETS_PATH) -> pd.DataFrame:
    """Load tickets.csv and keep only the 146 readable rows."""
    df = pd.read_csv(csv_path, keep_default_na=False)
    df["text_clean"] = df["text"].astype(str).str.strip()
    readable = df[~df["text_clean"].isin(["", "..."])].copy().reset_index(drop=True)
    assert len(readable) == 146, f"Expected 146 readable tickets, got {len(readable)}"
    return readable


def format_few_shot_block(examples_path: Path = FEW_SHOT_PATH) -> str:
    """Format few-shot CSV rows as 'Ticket: <text>\\nLabel: <label>' blocks."""
    ex_df = pd.read_csv(examples_path, keep_default_na=False)
    blocks = []
    for _, row in ex_df.iterrows():
        ticket_text = str(row["text"]).strip()
        label_text = str(row["label"]).strip()
        blocks.append(f"Ticket: {ticket_text}\nLabel: {label_text}")
    return "\n\n".join(blocks)


def build_chain(system_prompt: str):
    """Build LCEL classification chain with the given system prompt."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("user", "{ticket_text}"),
        ]
    )
    return prompt | invoke_llm | StrOutputParser()


def classify_dataset(chain, tickets_df: pd.DataFrame) -> list[str]:
    """Reset mock_llm state and classify every ticket in tickets_df."""
    mock_llm.reset()
    inputs = [{"ticket_text": row["text_clean"]} for _, row in tickets_df.iterrows()]
    raw_preds = chain.batch(inputs)
    return [str(pred).strip() for pred in raw_preds]


def main() -> None:
    for path in (TICKETS_PATH, FEW_SHOT_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    tickets_df = load_readable_tickets(TICKETS_PATH)
    few_shot_block = format_few_shot_block(FEW_SHOT_PATH)

    weak_system = "TICKET CLASSIFIER. Classify the ticket."

    strong_zero_shot_system = (
        "TICKET CLASSIFIER. You are a customer support triage classifier for Tata Play.\n"
        "Task: Classify each incoming customer support ticket into one of these exact categories:\n"
        "billing, signal, plan_change, cancellation.\n"
        "Respond with only the label.\n"
        "Do not invent new labels or include extra commentary."
    )

    few_shot_system = (
        f"{strong_zero_shot_system}\n\n"
        "Examples:\n"
        f"{few_shot_block}"
    )

    weak_chain = build_chain(weak_system)
    zero_shot_chain = build_chain(strong_zero_shot_system)
    few_shot_chain = build_chain(few_shot_system)

    weak_preds = classify_dataset(weak_chain, tickets_df)
    zero_shot_preds = classify_dataset(zero_shot_chain, tickets_df)
    few_shot_preds = classify_dataset(few_shot_chain, tickets_df)

    total = len(tickets_df)
    weak_valid = sum(p in VALID_LABELS for p in weak_preds)
    zs_valid = sum(p in VALID_LABELS for p in zero_shot_preds)
    fs_valid = sum(p in VALID_LABELS for p in few_shot_preds)

    true_labels = tickets_df["true_category"].astype(str).str.strip().tolist()
    weak_acc = sum(p == t for p, t in zip(weak_preds, true_labels)) / total
    zs_matches = sum(p == t for p, t in zip(zero_shot_preds, true_labels))
    fs_matches = sum(p == t for p, t in zip(few_shot_preds, true_labels))

    print("=== Ticket Classification Summary (146 Readable Tickets) ===")
    print(
        f"  1. Weak prompt:        {weak_valid}/{total} valid labels | "
        f"Accuracy: {weak_acc * 100:.2f}%"
    )
    print(
        f"  2. Strong zero-shot:   {zs_valid}/{total} valid labels | "
        f"Exact matches: {zs_matches}/{total} ({zs_matches / total * 100:.2f}%)"
    )
    print(
        f"  3. Few-shot (13 ex.):  {fs_valid}/{total} valid labels | "
        f"Exact matches: {fs_matches}/{total} ({fs_matches / total * 100:.2f}%)"
    )

    out_df = pd.DataFrame(
        {
            "ticket_id": tickets_df["ticket_id"],
            "true_category": tickets_df["true_category"],
            "zero_shot": zero_shot_preds,
            "few_shot": few_shot_preds,
        }
    )
    assert list(out_df.columns) == [
        "ticket_id",
        "true_category",
        "zero_shot",
        "few_shot",
    ]
    assert len(out_df) == 146

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV_PATH, index=False)
    print(f"\nSaved 146 predictions to: {OUT_CSV_PATH}")


if __name__ == "__main__":
    main()