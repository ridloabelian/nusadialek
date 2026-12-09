"""NusaStack RAG integration bridge for NusaDialek-4B structured JSON normalization & grounded QA."""

from __future__ import annotations

import json
from typing import Any

from .dialects import ABSTENTION_MARKER, JSON_SCHEMA_KEYS, SYSTEM_PROMPT, VARIETIES
from .metrics import extract_json_object


def validate_codeswitch_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize Task (c) JSON output ready for NusaStack RAG consumption."""
    missing = [k for k in JSON_SCHEMA_KEYS if k not in payload]
    if missing:
        raise ValueError(f"Payload missing required keys: {missing}")
    if payload["dialect"] not in VARIETIES:
        raise ValueError(f"Unsupported dialect: {payload['dialect']!r}")
    if not isinstance(payload["entities"], dict):
        raise ValueError("'entities' must be a JSON object")
    if not isinstance(payload["normalized_id"], str) or not payload["normalized_id"].strip():
        raise ValueError("'normalized_id' must be a non-empty string")
    return payload


def build_nusastack_rag_query(payload_or_raw: dict[str, Any] | str) -> dict[str, Any]:
    """Convert NusaDialek-4B normalized JSON output into a NusaStack retrieval query & filter spec."""
    if isinstance(payload_or_raw, str):
        parsed = extract_json_object(payload_or_raw)
        if parsed is None:
            raise ValueError("Could not parse valid JSON object from model output.")
    else:
        parsed = payload_or_raw
    payload = validate_codeswitch_payload(parsed)

    entities = payload["entities"]
    query_terms: list[str] = [payload["normalized_id"].strip()]
    for key in ("service_or_doc", "items", "location", "payment_method"):
        val = entities.get(key)
        if isinstance(val, list):
            query_terms.extend(str(x) for x in val if x)
        elif val:
            query_terms.append(str(val))

    return {
        "rag_query": " ".join(query_terms),
        "intent_filter": payload["intent"],
        "source_dialect": payload["dialect"],
        "source_register": payload["register"],
        "structured_entities": entities,
        "nusastack_request": {
            "query": payload["normalized_id"].strip(),
            "top_k": 3,
            "metadata": {
                "dialect": payload["dialect"],
                "register": payload["register"],
                "intent": payload["intent"],
                "entities": entities,
            },
        },
    }


def format_grounded_qa_messages(
    question: str,
    variety: str,
    retrieved_passages: list[str],
    target_register: str = "polite",
) -> list[dict[str, str]]:
    """Build ChatML messages for grounded regional-language QA with strict abstention."""
    if variety not in VARIETIES:
        raise ValueError(f"Unknown variety: {variety!r}")
    spec = VARIETIES[variety]
    context_block = "\n".join(f"[{idx + 1}] {p.strip()}" for idx, p in enumerate(retrieved_passages) if p.strip())
    reg_note = spec.polite_label if target_register == "polite" else spec.casual_label
    user_prompt = (
        f"Konteks Referensi:\n{context_block}\n\n"
        f"Pertanyaan ({spec.display_name} - {reg_note}): {question}\n\n"
        f"Instruksi: Jawab pertanyaan di atas secara ringkas dan akurat dalam bahasa {spec.display_name} "
        f"({reg_note}) HANYA menggunakan fakta yang tertulis pada Konteks Referensi. "
        f"Jika jawabannya tidak tercantum di konteks, tulis persis: \"{ABSTENTION_MARKER}\""
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def run_with_nusastack(
    normalized_payload: dict[str, Any] | str,
    corpus: list[str],
    top_k: int = 3,
) -> dict[str, Any]:
    """Bridge normalized dialect JSON to `nusastack.NusaRetriever` if installed, else lexical fallback."""
    rag_req = build_nusastack_rag_query(normalized_payload)
    query = rag_req["nusastack_request"]["query"]

    try:
        from nusastack import NusaRetriever  # type: ignore

        retriever = NusaRetriever()
        hits = retriever.search(query, corpus=corpus, top_k=top_k)
        backend = "nusastack.NusaRetriever"
    except Exception:
        # Lightweight deterministic token-overlap fallback when ONNX runtime/nusastack is not present
        q_toks = set(query.lower().split())
        scored = []
        for idx, doc in enumerate(corpus):
            d_toks = set(doc.lower().split())
            ov = len(q_toks & d_toks) / max(1, len(q_toks))
            scored.append({"index": idx, "score": round(ov, 4), "text": doc})
        scored.sort(key=lambda x: x["score"], reverse=True)
        hits = scored[:top_k]
        backend = "lexical_fallback"

    return {
        "backend": backend,
        "rag_request": rag_req,
        "hits": hits,
        "qa_messages_preview": format_grounded_qa_messages(
            question=query,
            variety=rag_req["source_dialect"],
            retrieved_passages=[h["text"] for h in hits],
        ),
        "raw_json": json.dumps(rag_req["nusastack_request"], ensure_ascii=False),
    }
