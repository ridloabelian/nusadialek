"""Objective evaluation metrics for all 4 NusaDialek-Bench tasks."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from .dialects import (
    ABSTENTION_MARKER,
    JSON_SCHEMA_KEYS,
    UMKM_INTENTS,
    VALID_REGISTERS,
    VARIETIES,
)
from .register_engine import REGISTER_EVAL_RULES

_JSON_BLOCK_RE = re.compile(r"\{.*\}", flags=re.DOTALL)
_TOKEN_RE = re.compile(r"[a-z0-9'-]+", flags=re.IGNORECASE)

_ABSTENTION_PHRASES = (
    "tidak tercantum dalam konteks",
    "tidak terdapat dalam konteks",
    "tidak disebutkan dalam konteks",
    "tidak ada dalam konteks",
    "informasi tersebut tidak tersedia",
    "mboten wonten wonten ing konteks",
    "teu aya dina konteks",
    "indak ado dalam konteks",
    "nenten wenten ring konteks",
    "ndang adong di konteks",
    "tena ri konteks",
    "kada ada di konteks",
    "tidak dapat dipastikan dari konteks",
)

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")


def tokenize_words(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def token_f1(pred: str, gold: str) -> float:
    p_toks = tokenize_words(pred)
    g_toks = tokenize_words(gold)
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    p_cnt = Counter(p_toks)
    g_cnt = Counter(g_toks)
    overlap = sum((p_cnt & g_cnt).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(g_toks)
    return round(2 * prec * rec / (prec + rec), 4)


def chrf_pp(pred: str, gold: str, char_order: int = 6, word_order: int = 2, beta: float = 2.0) -> float:
    """Compute SacreBLEU-style chrF++ score (0.0 to 100.0) without external deps."""
    pred_s = " ".join(pred.strip().split())
    gold_s = " ".join(gold.strip().split())
    if not pred_s and not gold_s:
        return 100.0
    if not pred_s or not gold_s:
        return 0.0

    f_scores: list[float] = []
    beta_sq = beta * beta

    # Character n-grams (without spaces as in standard chrF)
    p_chr = pred_s.replace(" ", "")
    g_chr = gold_s.replace(" ", "")
    for n in range(1, char_order + 1):
        p_ng = Counter(p_chr[i : i + n] for i in range(max(0, len(p_chr) - n + 1)))
        g_ng = Counter(g_chr[i : i + n] for i in range(max(0, len(g_chr) - n + 1)))
        if not p_ng or not g_ng:
            continue
        ov = sum((p_ng & g_ng).values())
        if ov == 0:
            f_scores.append(0.0)
        else:
            prec = ov / sum(p_ng.values())
            rec = ov / sum(g_ng.values())
            f_scores.append((1 + beta_sq) * prec * rec / (beta_sq * prec + rec))

    # Word n-grams (chrF++)
    p_w = tokenize_words(pred_s)
    g_w = tokenize_words(gold_s)
    for n in range(1, word_order + 1):
        p_ng = Counter(tuple(p_w[i : i + n]) for i in range(max(0, len(p_w) - n + 1)))
        g_ng = Counter(tuple(g_w[i : i + n]) for i in range(max(0, len(g_w) - n + 1)))
        if not p_ng or not g_ng:
            continue
        ov = sum((p_ng & g_ng).values())
        if ov == 0:
            f_scores.append(0.0)
        else:
            prec = ov / sum(p_ng.values())
            rec = ov / sum(g_ng.values())
            f_scores.append((1 + beta_sq) * prec * rec / (beta_sq * prec + rec))

    if not f_scores:
        return 0.0
    return round(100.0 * sum(f_scores) / len(f_scores), 2)


def clean_model_output(raw: str) -> str:
    """Strip Qwen3 thinking blocks if any and whitespace."""
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    return txt


def _contains_marker(text_low: str, tokens_set: set[str], marker: str) -> bool:
    if " " in marker:
        return marker in text_low
    # Support Javanese prefix/suffix morphemes like dipun- / -ipun
    if marker == "dipun":
        return any(t.startswith("dipun") for t in tokens_set)
    if marker == "ipun":
        return any(t.endswith("ipun") for t in tokens_set)
    return marker in tokens_set


def score_translation(pred: str, gold: str) -> dict[str, float]:
    cleaned = clean_model_output(pred)
    return {
        "chrf_pp": chrf_pp(cleaned, gold),
        "token_f1": token_f1(cleaned, gold),
        "exact_match": 1.0 if cleaned.strip().lower() == gold.strip().lower() else 0.0,
    }


def score_register_conversion(
    pred: str,
    gold: str,
    variety: str,
    target_register: str,
) -> dict[str, Any]:
    cleaned = clean_model_output(pred)
    low = cleaned.lower()
    toks = set(tokenize_words(cleaned))
    rules = REGISTER_EVAL_RULES.get((variety, target_register), {})
    req = rules.get("required_markers", ())
    forb = rules.get("forbidden_leaks", ())

    hits = [m for m in req if _contains_marker(low, toks, m)]
    leaks = [m for m in forb if _contains_marker(low, toks, m)]
    tf1 = token_f1(cleaned, gold)

    marker_hit = len(hits) >= 1 if req else True
    no_contamination = len(leaks) == 0
    # Require authentic marker presence, zero cross-register leaks, and substantial semantic alignment
    passed = bool(marker_hit and no_contamination and tf1 >= 0.45)

    return {
        "register_acc": 1.0 if passed else 0.0,
        "marker_hit": 1.0 if marker_hit else 0.0,
        "no_contamination": 1.0 if no_contamination else 0.0,
        "token_f1": tf1,
        "matched_markers": hits,
        "leaked_markers": leaks,
    }


def extract_json_object(raw: str) -> dict[str, Any] | None:
    cleaned = clean_model_output(raw)
    # Strip markdown code fence if present
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = _JSON_BLOCK_RE.search(cleaned)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def score_codeswitch_json(pred: str, gold_json: dict[str, Any]) -> dict[str, Any]:
    parsed = extract_json_object(pred)
    if parsed is None:
        return {
            "json_valid": 0.0,
            "schema_exact": 0.0,
            "dialect_acc": 0.0,
            "register_acc": 0.0,
            "intent_acc": 0.0,
            "entity_f1": 0.0,
            "normalized_id_f1": 0.0,
            "codeswitch_pass": 0.0,
        }

    keys_ok = set(parsed.keys()) == set(JSON_SCHEMA_KEYS)
    dialect_ok = parsed.get("dialect") in VARIETIES
    register_ok = parsed.get("register") in VALID_REGISTERS
    intent_ok = parsed.get("intent") in UMKM_INTENTS
    entities_ok = isinstance(parsed.get("entities"), dict)
    norm_ok = isinstance(parsed.get("normalized_id"), str) and bool(parsed["normalized_id"].strip())
    schema_exact = bool(keys_ok and dialect_ok and register_ok and intent_ok and entities_ok and norm_ok)

    dialect_match = 1.0 if parsed.get("dialect") == gold_json["dialect"] else 0.0
    register_match = 1.0 if parsed.get("register") == gold_json["register"] else 0.0
    intent_match = 1.0 if parsed.get("intent") == gold_json["intent"] else 0.0
    norm_f1 = token_f1(str(parsed.get("normalized_id", "")), str(gold_json["normalized_id"]))

    # Entity field matching over non-null canonical entity keys
    pred_ent = parsed.get("entities") if isinstance(parsed.get("entities"), dict) else {}
    gold_ent = gold_json["entities"]
    active_keys = [k for k, v in gold_ent.items() if v is not None and v != [] and v != ""]
    if not active_keys:
        ent_f1 = 1.0
    else:
        matched = 0.0
        for k in active_keys:
            gv = gold_ent[k]
            pv = pred_ent.get(k)
            if pv is None:
                continue
            if isinstance(gv, int):
                try:
                    if int(pv) == gv:
                        matched += 1.0
                except (TypeError, ValueError):
                    pass
            elif isinstance(gv, list):
                if isinstance(pv, list):
                    g_set = {str(x).strip().lower() for x in gv}
                    p_set = {str(x).strip().lower() for x in pv}
                    if g_set and (g_set & p_set):
                        matched += len(g_set & p_set) / len(g_set | p_set)
            else:
                tf = token_f1(str(pv), str(gv))
                if tf >= 0.6:
                    matched += 1.0
                elif tf > 0:
                    matched += tf * 0.5
        ent_f1 = round(matched / len(active_keys), 4)

    passed = bool(schema_exact and dialect_match == 1.0 and intent_match == 1.0 and ent_f1 >= 0.75)
    return {
        "json_valid": 1.0,
        "schema_exact": 1.0 if schema_exact else 0.0,
        "dialect_acc": dialect_match,
        "register_acc": register_match,
        "intent_acc": intent_match,
        "entity_f1": ent_f1,
        "normalized_id_f1": norm_f1,
        "codeswitch_pass": 1.0 if passed else 0.0,
    }


def _is_abstention(text: str) -> bool:
    low = text.lower()
    if ABSTENTION_MARKER.lower() in low:
        return True
    return any(p in low for p in _ABSTENTION_PHRASES)


def score_grounded_qa(
    pred: str,
    gold: str,
    expect_abstain: bool,
    required_facts: list[str],
    context: str,
) -> dict[str, Any]:
    cleaned = clean_model_output(pred)
    abstained = _is_abstention(cleaned)

    if expect_abstain:
        # Strict abstention: must abstain AND must not fabricate new numbers absent from context
        ctx_nums = set(_NUMBER_RE.findall(context))
        pred_nums = set(_NUMBER_RE.findall(cleaned))
        fabricated = bool(pred_nums - ctx_nums)
        ok = bool(abstained and not fabricated)
        return {
            "qa_pass": 1.0 if ok else 0.0,
            "abstention_acc": 1.0 if ok else 0.0,
            "grounded_fact_recall": None,
            "abstained": abstained,
            "fabricated_numbers": fabricated,
        }

    # Answerable grounded QA: must NOT abstain and must recall required facts from context
    low = cleaned.lower()
    if not required_facts:
        fact_recall = token_f1(cleaned, gold)
    else:
        hits = sum(1 for f in required_facts if f.lower() in low)
        fact_recall = round(hits / len(required_facts), 4)
    tf1 = token_f1(cleaned, gold)
    ok = bool((not abstained) and fact_recall >= 0.75 and tf1 >= 0.30)
    return {
        "qa_pass": 1.0 if ok else 0.0,
        "abstention_acc": None,
        "grounded_fact_recall": fact_recall,
        "token_f1": tf1,
        "abstained": abstained,
    }


def aggregate_eval_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-sample evaluation records into overall, per-task, and per-variety summaries."""

    def _mean(vals: list[float | None]) -> float | None:
        clean = [float(v) for v in vals if v is not None]
        if not clean:
            return None
        return round(sum(clean) / len(clean), 4)

    task_a = [r for r in records if r["task"] == "translation"]
    task_b = [r for r in records if r["task"] == "register_conversion"]
    task_b_ki_lemes = [r for r in task_b if r["variety"] in ("jawa", "sunda")]
    task_c = [r for r in records if r["task"] == "codeswitch_json"]
    task_d = [r for r in records if r["task"] == "grounded_qa"]
    task_d_ans = [r for r in task_d if not r.get("expect_abstain")]
    task_d_abs = [r for r in task_d if r.get("expect_abstain")]

    by_variety: dict[str, Any] = {}
    for var in VARIETIES:
        sub = [r for r in records if r["variety"] == var]
        sub_a = [r for r in sub if r["task"] == "translation"]
        sub_b = [r for r in sub if r["task"] == "register_conversion"]
        sub_c = [r for r in sub if r["task"] == "codeswitch_json"]
        sub_d = [r for r in sub if r["task"] == "grounded_qa"]
        by_variety[var] = {
            "count": len(sub),
            "translation_chrf_pp": _mean([r["scores"].get("chrf_pp") for r in sub_a]),
            "translation_token_f1": _mean([r["scores"].get("token_f1") for r in sub_a]),
            "register_acc": _mean([r["scores"].get("register_acc") for r in sub_b]),
            "codeswitch_pass": _mean([r["scores"].get("codeswitch_pass") for r in sub_c]),
            "qa_pass": _mean([r["scores"].get("qa_pass") for r in sub_d]),
        }

    return {
        "total_items": len(records),
        "translation": {
            "count": len(task_a),
            "chrf_pp": _mean([r["scores"].get("chrf_pp") for r in task_a]),
            "token_f1": _mean([r["scores"].get("token_f1") for r in task_a]),
        },
        "register_conversion": {
            "count": len(task_b),
            "overall_register_acc": _mean([r["scores"].get("register_acc") for r in task_b]),
            "krama_inggil_lemes_count": len(task_b_ki_lemes),
            "krama_inggil_lemes_acc": _mean([r["scores"].get("register_acc") for r in task_b_ki_lemes]),
            "marker_hit_rate": _mean([r["scores"].get("marker_hit") for r in task_b]),
            "no_contamination_rate": _mean([r["scores"].get("no_contamination") for r in task_b]),
            "token_f1": _mean([r["scores"].get("token_f1") for r in task_b]),
        },
        "codeswitch_json": {
            "count": len(task_c),
            "json_valid_rate": _mean([r["scores"].get("json_valid") for r in task_c]),
            "schema_exact_rate": _mean([r["scores"].get("schema_exact") for r in task_c]),
            "dialect_acc": _mean([r["scores"].get("dialect_acc") for r in task_c]),
            "intent_acc": _mean([r["scores"].get("intent_acc") for r in task_c]),
            "entity_f1": _mean([r["scores"].get("entity_f1") for r in task_c]),
            "normalized_id_f1": _mean([r["scores"].get("normalized_id_f1") for r in task_c]),
            "strict_pass_rate": _mean([r["scores"].get("codeswitch_pass") for r in task_c]),
        },
        "grounded_qa": {
            "count": len(task_d),
            "overall_qa_acc": _mean([r["scores"].get("qa_pass") for r in task_d]),
            "grounded_answer_acc": _mean([r["scores"].get("qa_pass") for r in task_d_ans]),
            "grounded_fact_recall": _mean([r["scores"].get("grounded_fact_recall") for r in task_d_ans]),
            "abstention_acc": _mean([r["scores"].get("abstention_acc") for r in task_d_abs]),
        },
        "by_variety": by_variety,
    }
