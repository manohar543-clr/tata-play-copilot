import re
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils import embedding_functions
import pandas as pd

import mock_llm
from llm_client import call_llm


POLICIES_DIR = Path("data/policies")
EVAL_CSV_PATH = Path("data/raw/policy_eval.csv")
OUTPUTS_DIR = Path("outputs")
RAG_EVAL_OUT_PATH = OUTPUTS_DIR / "rag_eval.csv"

SIMILARITY_THRESHOLD = 0.32
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping character chunks."""
    step = size - overlap
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def load_policy_chunks(
    policies_dir: Path = POLICIES_DIR,
    size: int = 400,
    overlap: int = 60,
) -> list[dict[str, Any]]:
    """Load policy files from policies_dir and generate chunk records with metadata."""
    if not policies_dir.exists():
        raise FileNotFoundError(f"Policies directory not found: {policies_dir}")

    records: list[dict[str, Any]] = []
    for file_path in sorted(policies_dir.iterdir()):
        if not file_path.is_file():
            continue
        raw_text = file_path.read_text(encoding="utf-8")
        parts = chunk_text(raw_text, size=size, overlap=overlap)
        for idx, chunk_str in enumerate(parts):
            chunk_id = f"{file_path.stem}_c{idx}_{size}_{overlap}"
            records.append(
                {
                    "id": chunk_id,
                    "source": file_path.name,
                    "chunk": idx,
                    "text": chunk_str,
                }
            )
    return records


def build_rag_index(
    records: list[dict[str, Any]],
    collection_name: str = "tata_play_policies",
    model_name: str = EMBEDDING_MODEL_NAME,
):
    """Build an in-memory ChromaDB cosine collection and return (collection, retrieve_fn)."""
    client = chromadb.Client()
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)

    # Recreate cleanly if re-used in the same process
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    if records:
        collection.add(
            ids=[r["id"] for r in records],
            documents=[r["text"] for r in records],
            metadatas=[{"source": r["source"], "chunk": r["chunk"]} for r in records],
        )

    def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
        """Retrieve top-k chunks with cosine similarity = 1.0 - distance."""
        res = collection.query(
            query_texts=[query],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        docs = res["documents"][0] if res.get("documents") else []
        metas = res["metadatas"][0] if res.get("metadatas") else []
        dists = res["distances"][0] if res.get("distances") else []

        hits: list[dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, dists):
            similarity = 1.0 - float(dist)
            hits.append(
                {
                    "source": str(meta.get("source", "")),
                    "chunk": int(meta.get("chunk", 0)),
                    "similarity": similarity,
                    "text": str(doc),
                }
            )
        return hits

    return collection, retrieve


def tokenize_words(text: str) -> set[str]:
    """Extract lowercase alpha tokens excluding mock_llm.STOP."""
    stop_words = set(getattr(mock_llm, "STOP", set()))
    tokens = re.findall(r"[a-z]+", text.lower())
    return {tok for tok in tokens if tok not in stop_words}


def keyword_top1_source(query: str, policy_texts_by_file: dict[str, str]) -> str:
    """Rank policy files by shared non-stop words, breaking ties alphabetically."""
    q_words = tokenize_words(query)
    best_file = ""
    best_score = -1

    for fname in sorted(policy_texts_by_file.keys()):
        doc_words = tokenize_words(policy_texts_by_file[fname])
        overlap_count = len(q_words & doc_words)
        if overlap_count > best_score:
            best_score = overlap_count
            best_file = fname
    return best_file


def format_context_block(hits: list[dict[str, Any]], k: int = 3) -> str:
    """Format top-k retrieved chunks into the required CONTEXT prompt block."""
    lines: list[str] = ["CONTEXT:"]
    for i in range(k):
        if i < len(hits):
            src = hits[i]["source"]
            txt = hits[i]["text"]
        else:
            src = ""
            txt = ""
        lines.append(f"[{src}]")
        lines.append(txt)
        if i < k - 1:
            lines.append("")
    return "\n".join(lines)


def answer_grounded(
    question: str,
    retrieve_fn,
    threshold: float = SIMILARITY_THRESHOLD,
    k: int = 3,
) -> tuple[str, list[dict[str, Any]]]:
    """Answer using retrieved context if top-1 similarity >= threshold; else fallback."""
    hits = retrieve_fn(question, k=k)
    top1_sim = hits[0]["similarity"] if hits else -1.0

    if top1_sim < threshold:
        return "I don't have enough information to answer that.", hits

    system_msg = (
        "POLICY ASSISTANT. You are a helpful Tata Play policy assistant. "
        "Answer the user's question using ONLY the provided CONTEXT blocks below. "
        "If the provided context does not contain enough information to answer accurately, "
        "say that you don't have enough information to answer that."
    )
    user_msg = f"{format_context_block(hits, k=k)}\n\nQUESTION:\n{question}"

    reply = call_llm(
        [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
    )
    return reply, hits


def answer_ungrounded(question: str) -> str:
    """Answer directly without retrieval or similarity threshold using a minimal prompt."""
    return call_llm(
        [
            {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
            {"role": "user", "content": question},
        ]
    )


def is_answerable_row(row: pd.Series) -> bool:
    """Determine whether an evaluation row represents an answerable policy question."""
    if "is_answerable" in row.index and str(row["is_answerable"]).strip() != "":
        val = str(row["is_answerable"]).strip().lower()
        if val in {"true", "1", "yes"}:
            return True
        if val in {"false", "0", "no"}:
            return False
    expected_file = str(row.get("expected_file", "")).strip()
    return expected_file not in {"", "none", "n/a", "unanswerable"}


def evaluate_config(
    eval_df: pd.DataFrame,
    policy_texts_by_file: dict[str, str],
    size: int = 400,
    overlap: int = 60,
    threshold: float = SIMILARITY_THRESHOLD,
    run_ungrounded: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run retrieval, keyword baseline, and grounded/ungrounded QA across all eval rows."""
    records = load_policy_chunks(POLICIES_DIR, size=size, overlap=overlap)
    _, retrieve_fn = build_rag_index(
        records,
        collection_name=f"policies_{size}_{overlap}",
        model_name=EMBEDDING_MODEL_NAME,
    )

    per_file_counts: dict[str, int] = {}
    for r in records:
        per_file_counts[r["source"]] = per_file_counts.get(r["source"], 0) + 1

    mock_llm.reset()

    out_rows: list[dict[str, Any]] = []
    ans_top1_hits = 0
    ans_top3_hits = 0
    ans_total = 0
    ans_top1_sims: list[float] = []
    unans_sims: list[float] = []
    unans_exact_fallback = 0
    unans_total = 0
    kw_correct = 0
    grounded_fact_hits = 0
    ungrounded_fact_hits = 0

    for _, row in eval_df.iterrows():
        question = str(row["question"]).strip()
        expected_file = str(row.get("expected_file", "")).strip()
        expected_fact = str(row.get("expected_fact", "")).strip()
        answerable = is_answerable_row(row)

        grounded_ans, hits = answer_grounded(
            question, retrieve_fn, threshold=threshold, k=3
        )
        top1_source = hits[0]["source"] if hits else ""
        top1_sim = hits[0]["similarity"] if hits else 0.0
        top3_sources = [h["source"] for h in hits]
        hit_at_3 = bool(expected_file and expected_file in top3_sources)

        if run_ungrounded:
            ungrounded_ans = answer_ungrounded(question)
        else:
            ungrounded_ans = ""

        if answerable:
            ans_total += 1
            ans_top1_sims.append(top1_sim)
            if top1_source == expected_file:
                ans_top1_hits += 1
            if hit_at_3:
                ans_top3_hits += 1
            if keyword_top1_source(question, policy_texts_by_file) == expected_file:
                kw_correct += 1
            if expected_fact and expected_fact.lower() in grounded_ans.lower():
                grounded_fact_hits += 1
            if (
                run_ungrounded
                and expected_fact
                and expected_fact.lower() in ungrounded_ans.lower()
            ):
                ungrounded_fact_hits += 1
        else:
            unans_total += 1
            unans_sims.append(top1_sim)
            if grounded_ans.strip() == "I don't have enough information to answer that.":
                unans_exact_fallback += 1

        out_rows.append(
            {
                "question": question,
                "expected_file": expected_file,
                "top1_source": top1_source,
                "top1_similarity": round(top1_sim, 4),
                "hit_at_3": hit_at_3,
                "grounded_answer": grounded_ans,
                "ungrounded_answer": ungrounded_ans,
            }
        )

    summary = {
        "total_chunks": len(records),
        "per_file_chunks": per_file_counts,
        "ans_top1_hits": ans_top1_hits,
        "ans_top3_hits": ans_top3_hits,
        "ans_total": ans_total,
        "ans_top1_min": min(ans_top1_sims) if ans_top1_sims else None,
        "ans_top1_max": max(ans_top1_sims) if ans_top1_sims else None,
        "ans_top1_mean": (
            sum(ans_top1_sims) / len(ans_top1_sims) if ans_top1_sims else None
        ),
        "unans_sims": [round(s, 4) for s in unans_sims],
        "unans_exact_fallback": unans_exact_fallback,
        "unans_total": unans_total,
        "kw_correct": kw_correct,
        "grounded_fact_hits": grounded_fact_hits,
        "ungrounded_fact_hits": ungrounded_fact_hits,
    }
    return pd.DataFrame(out_rows), summary


def main() -> None:
    if not EVAL_CSV_PATH.exists():
        raise FileNotFoundError(f"Evaluation CSV not found: {EVAL_CSV_PATH}")

    eval_df = pd.read_csv(EVAL_CSV_PATH, keep_default_na=False)
    assert len(eval_df) == 16, f"Expected 16 questions in policy_eval.csv, got {len(eval_df)}"

    policy_texts_by_file = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted(POLICIES_DIR.iterdir())
        if p.is_file()
    }

    # Primary configuration: size=400, overlap=60, threshold=0.32
    eval_out_df, s400 = evaluate_config(
        eval_df=eval_df,
        policy_texts_by_file=policy_texts_by_file,
        size=400,
        overlap=60,
        threshold=SIMILARITY_THRESHOLD,
        run_ungrounded=True,
    )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_out_df.to_csv(RAG_EVAL_OUT_PATH, index=False)

    print("=== Primary RAG Evaluation (size=400, overlap=60, threshold=0.32) ===")
    print(f"  Total chunks: {s400['total_chunks']} | Per file: {s400['per_file_chunks']}")
    print(
        f"  Answerable ({s400['ans_total']}): Top-1 hits = {s400['ans_top1_hits']}/{s400['ans_total']}, "
        f"Top-3 hits = {s400['ans_top3_hits']}/{s400['ans_total']}"
    )
    print(
        f"  Answerable Top-1 sim range: [{s400['ans_top1_min']:.4f}, {s400['ans_top1_max']:.4f}], "
        f"mean = {s400['ans_top1_mean']:.4f}"
    )
    print(f"  Unanswerable ({s400['unans_total']}) top-1 sims: {s400['unans_sims']}")
    print(
        f"  Unanswerable exact fallback: {s400['unans_exact_fallback']}/{s400['unans_total']}"
    )
    print(
        f"  Keyword baseline top-1 on answerable: {s400['kw_correct']}/{s400['ans_total']}"
    )
    print(
        f"  Grounded answers containing expected_fact: "
        f"{s400['grounded_fact_hits']}/{s400['ans_total']}"
    )
    print(
        f"  Ungrounded answers containing expected_fact: "
        f"{s400['ungrounded_fact_hits']}/{s400['ans_total']}"
    )
    print(f"  Saved evaluation CSV to: {RAG_EVAL_OUT_PATH}")

    # Comparison configuration: size=200, overlap=30
    _, s200 = evaluate_config(
        eval_df=eval_df,
        policy_texts_by_file=policy_texts_by_file,
        size=200,
        overlap=30,
        threshold=SIMILARITY_THRESHOLD,
        run_ungrounded=False,
    )
    print("\n=== Chunk Size Comparison (size=200, overlap=30) ===")
    print(f"  Total chunks: {s200['total_chunks']} | Per file: {s200['per_file_chunks']}")
    print(
        f"  Answerable Top-3 fact/file hits: {s200['ans_top3_hits']}/{s200['ans_total']} "
        f"(vs. {s400['ans_top3_hits']}/{s400['ans_total']} at 400/60)"
    )
    print(
        f"  Grounded answers containing expected_fact: {s200['grounded_fact_hits']}/{s200['ans_total']} "
        f"(vs. {s400['grounded_fact_hits']}/{s400['ans_total']} at 400/60)"
    )


if __name__ == "__main__":
    main()