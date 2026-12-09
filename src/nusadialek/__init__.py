"""NusaDialek-4B v1.0: Nusantara Regional Languages, Polite Register & Code-Switching LLM."""

from __future__ import annotations

from .dialects import (
    ABSTENTION_MARKER,
    BASE_MODEL_ID,
    DATASET_REPO_ID,
    GGUF_REPO_ID,
    JSON_SCHEMA_KEYS,
    LORA_REPO_ID,
    SPACE_REPO_ID,
    SYSTEM_PROMPT,
    TASK_TYPES,
    UMKM_INTENTS,
    VARIETIES,
    VARIETY_ORDER,
)
from .metrics import (
    aggregate_eval_results,
    chrf_pp,
    score_codeswitch_json,
    score_grounded_qa,
    score_register_conversion,
    score_translation,
    token_f1,
)
from .rag_bridge import build_nusastack_rag_query, format_grounded_qa_messages, run_with_nusastack
from .register_engine import parse_indonesian_idr, transform_jawa_sentence

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ABSTENTION_MARKER",
    "BASE_MODEL_ID",
    "DATASET_REPO_ID",
    "GGUF_REPO_ID",
    "JSON_SCHEMA_KEYS",
    "LORA_REPO_ID",
    "SPACE_REPO_ID",
    "SYSTEM_PROMPT",
    "TASK_TYPES",
    "UMKM_INTENTS",
    "VARIETIES",
    "VARIETY_ORDER",
    "aggregate_eval_results",
    "build_nusastack_rag_query",
    "chrf_pp",
    "format_grounded_qa_messages",
    "parse_indonesian_idr",
    "run_with_nusastack",
    "score_codeswitch_json",
    "score_grounded_qa",
    "score_register_conversion",
    "score_translation",
    "token_f1",
    "transform_jawa_sentence",
]
