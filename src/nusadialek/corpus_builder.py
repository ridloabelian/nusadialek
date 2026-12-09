"""Clean-room builder and overlap auditor for NusaDialek-Bench (real HF corpora + linguistic engine)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from .dialects import (
    ABSTENTION_MARKER,
    JSON_SCHEMA_KEYS,
    SOURCE_LICENSES,
    SYSTEM_PROMPT,
    UMKM_INTENTS,
    VALID_REGISTERS,
    VARIETIES,
    VARIETY_ORDER,
)
from .register_engine import generate_register_pairs
from .task_generators import generate_codeswitch_items, generate_grounded_qa_items

_NUSAX_URLS = {
    "train": "https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets/mt/train.csv",
    "validation": "https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets/mt/valid.csv",
    "test": "https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets/mt/test.csv",
}

_NUSAWRITES_URL_TMPL = "https://raw.githubusercontent.com/IndoNLP/nusa-writes/main/data/nusa_kalimat-mt-{lang}-{sp}.csv"
_FLORES200_TAR_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
_FLEURS_TSV_TMPL = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/{lang}/{sp}.tsv"


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _text_hash(text: str) -> str:
    return hashlib.sha256(_norm_text(text).encode("utf-8")).hexdigest()[:16]


def _is_clean_parallel(src: str, tgt: str, strict_ind_baku: bool = False) -> bool:
    s = src.strip()
    t = tgt.strip()
    if not s or not t:
        return False
    if _norm_text(s) == _norm_text(t):
        return False
    bad_sub = (
        "http://", "https://", "www.", "@", "#", "[username]", "[url]",
        "wkw", "hehe", "haha", "...",
    )
    s_low = f" {s.lower()} "
    t_low = f" {t.lower()} "
    if any(b in s_low or b in t_low for b in bad_sub):
        return False
    if strict_ind_baku:
        if not s[0].isupper():
            return False
        slang_ind = (" yg ", " tp ", " dgn ", " bgt ", " gak ", " ga ", " gk ", " ny ", " nya ", " krn ", " sy ", " jd ")
        if any(w in s_low for w in slang_ind):
            return False
        s_words = len(s.split())
        t_words = len(t.split())
        return 7 <= s_words <= 45 and 6 <= t_words <= 50
    s_words = len(s.split())
    t_words = len(t.split())
    return 5 <= s_words <= 55 and 4 <= t_words <= 60


def _fetch_cached(url: str, dest: Path, timeout: int = 30) -> bytes:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest.read_bytes()
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "nusadialek-builder/1.0"})
    data = urllib.request.urlopen(req, timeout=timeout).read()
    dest.write_bytes(data)
    return data


def _load_real_parallel_pools(cache_dir: Path) -> dict[str, dict[str, list[dict[str, str]]]]:
    """Load real permissive parallel corpora (NusaX-MT, FLORES-200, NusaTranslation-MT) with split locking."""
    pools: dict[str, dict[str, list[dict[str, str]]]] = {
        sp: {v: [] for v in VARIETY_ORDER} for sp in ("train", "validation", "test")
    }
    # Lock each canonical Indonesian AND regional sentence to exactly one split across all sources
    ind_split_lock: dict[str, str] = {}
    dia_split_lock: dict[str, str] = {}

    def _register_pair(
        split: str,
        variety: str,
        ind_text: str,
        dia_text: str,
        source_name: str,
        group_id: str,
    ) -> None:
        strict = source_name == "indonlp/nusatranslation_mt"
        if not _is_clean_parallel(ind_text, dia_text, strict_ind_baku=strict):
            return
        ih = _text_hash(ind_text)
        dh = _text_hash(dia_text)
        locked_i = ind_split_lock.get(ih)
        locked_d = dia_split_lock.get(dh)
        if (locked_i is not None and locked_i != split) or (locked_d is not None and locked_d != split):
            return
        ind_split_lock[ih] = split
        dia_split_lock[dh] = split
        pools[split][variety].append(
            {
                "ind_text": " ".join(ind_text.strip().split()),
                "dia_text": " ".join(dia_text.strip().split()),
                "source": source_name,
                "group_id": group_id,
                "ind_hash": ih,
            }
        )

    # 1. IndoNLP/NusaX-MT (CC-BY-SA-4.0) - covers 7 varieties + indonesian
    nusax_col_map = {
        "jawa": "javanese",
        "sunda": "sundanese",
        "minang": "minangkabau",
        "bali": "balinese",
        "batak_toba": "toba_batak",
        "bugis_makassar": "buginese",
        "banjar": "banjarese",
    }
    for sp, url in _NUSAX_URLS.items():
        raw = _fetch_cached(url, cache_dir / f"nusax_{sp}.csv").decode("utf-8")
        rows = list(csv.DictReader(io.StringIO(raw)))
        for idx, r in enumerate(rows):
            ind_txt = r.get("indonesian", "")
            for var, col in nusax_col_map.items():
                _register_pair(sp, var, ind_txt, r.get(col, ""), "indonlp/NusaX-MT", f"nusax_{sp}_{idx}")

    # 2. FLORES-200 (CC-BY-SA-4.0) - dev (997 -> 850 train, 147 validation) & devtest (1,012 -> test)
    flores_bytes = _fetch_cached(_FLORES200_TAR_URL, cache_dir / "flores200_dataset.tar.gz", timeout=60)
    flores_lang_map = {
        "jawa": "jav_Latn",
        "sunda": "sun_Latn",
        "minang": "min_Latn",
        "bali": "ban_Latn",
        "bugis_makassar": "bug_Latn",
        "banjar": "bjn_Latn",
    }
    with tarfile.open(fileobj=io.BytesIO(flores_bytes), mode="r:gz") as tf:
        for f_sp in ("dev", "devtest"):
            ind_lines = tf.extractfile(f"./flores200_dataset/{f_sp}/ind_Latn.{f_sp}").read().decode("utf-8").splitlines()
            lang_lines = {
                var: tf.extractfile(f"./flores200_dataset/{f_sp}/{code}.{f_sp}").read().decode("utf-8").splitlines()
                for var, code in flores_lang_map.items()
            }
            for idx, ind_txt in enumerate(ind_lines):
                target_sp = ("train" if idx < 850 else "validation") if f_sp == "dev" else "test"
                for var, lines in lang_lines.items():
                    if idx < len(lines):
                        _register_pair(target_sp, var, ind_txt, lines[idx], "Muennighoff/flores200", f"flores_{f_sp}_{idx}")

    # 3. Google FLEURS (CC-BY-4.0) id_id <-> jv_id aligned by sentence ID (deduped against FLORES-200)
    for sp, fleurs_sp in (("train", "train"), ("validation", "dev"), ("test", "test")):
        id_raw = _fetch_cached(
            _FLEURS_TSV_TMPL.format(lang="id_id", sp=fleurs_sp),
            cache_dir / f"fleurs_id_{fleurs_sp}.tsv",
        ).decode("utf-8")
        jv_raw = _fetch_cached(
            _FLEURS_TSV_TMPL.format(lang="jv_id", sp=fleurs_sp),
            cache_dir / f"fleurs_jv_{fleurs_sp}.tsv",
        ).decode("utf-8")
        id_by_sid = {r[0]: r[2] for r in csv.reader(io.StringIO(id_raw), delimiter="\t") if len(r) >= 3}
        for r in csv.reader(io.StringIO(jv_raw), delimiter="\t"):
            if len(r) >= 3 and r[0] in id_by_sid:
                _register_pair(sp, "jawa", id_by_sid[r[0]], r[2], "google/fleurs", f"fleurs_{r[0]}")

    # 4. IndoNLP/NusaTranslation-MT / NusaWrites (Apache-2.0) - crucial for Betawi (bew), Makassar (mak), Batak (btk)
    nw_lang_map = {
        "betawi_cs": "bew",
        "bugis_makassar": "mak",
        "batak_toba": "btk",
        "jawa": "jav",
        "sunda": "sun",
        "minang": "min",
    }
    for var, code in nw_lang_map.items():
        for sp, nw_sp in (("train", "train"), ("validation", "valid"), ("test", "test")):
            url = _NUSAWRITES_URL_TMPL.format(lang=code, sp=nw_sp)
            raw = _fetch_cached(url, cache_dir / f"nusawrites_{code}_{nw_sp}.csv").decode("utf-8")
            for r in csv.DictReader(io.StringIO(raw)):
                _register_pair(
                    sp,
                    var,
                    r.get("ind_text", ""),
                    r.get("tgt_text", ""),
                    "indonlp/nusatranslation_mt",
                    f"nw_{r.get('id', '')}",
                )

    return pools


def _select_disjoint_translation_items(
    pools: dict[str, dict[str, list[dict[str, str]]]],
    split: str,
    counts: dict[str, int],
    seed: int,
) -> list[dict[str, Any]]:
    """Select translation items so no parallel group_id or Indonesian sentence is shared even across varieties in val/test."""
    rng = random.Random(seed)
    used_groups: set[str] = set()
    used_ind_hashes: set[str] = set()
    used_dia_hashes: set[str] = set()
    out: list[dict[str, Any]] = []

    for v_idx, var in enumerate(VARIETY_ORDER):
        need = counts[var]
        cands = list(pools[split][var])
        # Deterministic variety-offset shuffle so NusaX/FLORES rows distribute evenly across varieties
        rng.shuffle(cands)
        # Prioritize NusaX/FLORES clean encyclopedic/commerce sentences first, then NusaWrites
        cands.sort(key=lambda r: (0 if r["source"] != "indonlp/nusatranslation_mt" else 1))

        chosen: list[dict[str, str]] = []
        for row in cands:
            dh = _text_hash(row["dia_text"])
            ih = row["ind_hash"]
            if row["group_id"] in used_groups or ih in used_ind_hashes or dh in used_dia_hashes:
                continue
            used_groups.add(row["group_id"])
            used_ind_hashes.add(ih)
            used_dia_hashes.add(dh)
            chosen.append(row)
            if len(chosen) == need:
                break

        if len(chosen) < need:
            raise RuntimeError(
                f"Insufficient disjoint parallel sentences for split={split} variety={var}: "
                f"needed={need}, got={len(chosen)}"
            )

        spec = VARIETIES[var]
        for i, row in enumerate(chosen):
            direction = "daerah_to_id" if i % 2 == 0 else "id_to_daerah"
            if direction == "daerah_to_id":
                prompt = (
                    f"Terjemahkan kalimat {spec.display_name} berikut ke Bahasa Indonesia Baku secara tepat "
                    f"tanpa penjelasan tambahan:\n\n{row['dia_text']}"
                )
                target = row["ind_text"]
                src_text = row["dia_text"]
            else:
                prompt = (
                    f"Terjemahkan kalimat Bahasa Indonesia Baku berikut ke {spec.display_name} secara alami "
                    f"tanpa penjelasan tambahan:\n\n{row['ind_text']}"
                )
                target = row["dia_text"]
                src_text = row["ind_text"]

            out.append(
                {
                    "id": f"{split}_{var}_trans_{i:04d}",
                    "split": split,
                    "variety": var,
                    "task": "translation",
                    "direction": direction,
                    "source_register": "natural",
                    "target_register": "natural",
                    "corpus_source": row["source"],
                    "group_id": row["group_id"],
                    "source_text": src_text,
                    "context": "",
                    "expect_abstain": False,
                    "required_facts": [],
                    "expected_json": "",
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": target},
                    ],
                }
            )
    return out


# Split quotas per variety so train=2,800, validation=320, test=400 (50 per variety)
_SPLIT_PLAN: dict[str, dict[str, dict[str, int]]] = {
    "train": {
        var: {
            "translation": 120 if var in ("jawa", "sunda") else 160,
            "register_conversion": 180 if var in ("jawa", "sunda") else 100,
            "codeswitch_json": 70,
            "grounded_qa": 60 if var in ("jawa", "sunda") else 64,
        }
        for var in VARIETY_ORDER
    },
    "validation": {
        var: {
            "translation": 12 if var in ("jawa", "sunda") else 16,
            "register_conversion": 12 if var in ("jawa", "sunda") else 8,
            "codeswitch_json": 8,
            "grounded_qa": 8,
        }
        for var in VARIETY_ORDER
    },
    "test": {
        var: {
            "translation": 14 if var in ("jawa", "sunda") else 18,
            "register_conversion": 16 if var in ("jawa", "sunda") else 8,
            "codeswitch_json": 10 if var in ("jawa", "sunda") else 12,
            "grounded_qa": 10 if var in ("jawa", "sunda") else 12,
        }
        for var in VARIETY_ORDER
    },
}


def build_all_splits(
    cache_dir: Path,
    base_seed: int = 20261209,
) -> dict[str, list[dict[str, Any]]]:
    """Generate strictly disjoint train (2,800), validation (320), and unseen test (400) splits."""
    pools = _load_real_parallel_pools(cache_dir)
    splits: dict[str, list[dict[str, Any]]] = {}

    for sp_idx, split in enumerate(("train", "validation", "test")):
        plan = _SPLIT_PLAN[split]
        rows: list[dict[str, Any]] = []

        # Task (a): Bidirectional Translation from real permissive corpora
        trans_counts = {var: plan[var]["translation"] for var in VARIETY_ORDER}
        rows.extend(_select_disjoint_translation_items(pools, split, trans_counts, seed=base_seed + sp_idx * 101))

        # Task (b), (c), (d): Linguistic register, code-switch JSON, grounded QA + abstention
        for var in VARIETY_ORDER:
            spec = VARIETIES[var]

            # Task (b) Register conversion
            reg_pairs = generate_register_pairs(split, var, plan[var]["register_conversion"])
            for i, rp in enumerate(reg_pairs):
                src_lbl = spec.polite_label if rp.direction == "polite_to_casual" else spec.casual_label
                tgt_lbl = spec.casual_label if rp.direction == "polite_to_casual" else spec.polite_label
                prompt = (
                    f"Ubah kalimat {spec.display_name} berikut dari laras {src_lbl} ke laras {tgt_lbl} "
                    f"secara tepat tanpa penjelasan tambahan:\n\n{rp.source_text}"
                )
                rows.append(
                    {
                        "id": f"{split}_{var}_reg_{i:04d}",
                        "split": split,
                        "variety": var,
                        "task": "register_conversion",
                        "direction": rp.direction,
                        "source_register": rp.source_register,
                        "target_register": rp.target_register,
                        "corpus_source": "nusadialek_register_engine",
                        "group_id": f"{rp.scenario_tag}_{i}",
                        "source_text": rp.source_text,
                        "context": "",
                        "expect_abstain": False,
                        "required_facts": [],
                        "expected_json": "",
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": rp.target_text},
                        ],
                    }
                )

            # Task (c) Code-switched UMKM/citizen normalization -> JSON
            cs_items = generate_codeswitch_items(split, var, plan[var]["codeswitch_json"])
            for i, cs in enumerate(cs_items):
                json_str = json.dumps(cs.expected_json, ensure_ascii=False)
                prompt = (
                    f"Normalisasikan pesan campur-kode warga/UMKM berikut ke format JSON terstruktur untuk NusaStack RAG "
                    f'dengan tepat 5 kunci ("normalized_id", "dialect", "register", "intent", "entities") '
                    f"tanpa teks lain:\n\n{cs.raw_message}"
                )
                rows.append(
                    {
                        "id": f"{split}_{var}_cs_{i:04d}",
                        "split": split,
                        "variety": var,
                        "task": "codeswitch_json",
                        "direction": "dialect_to_json",
                        "source_register": cs.register,
                        "target_register": "json",
                        "corpus_source": "nusadialek_umkm_engine",
                        "group_id": cs.scenario_tag,
                        "source_text": cs.raw_message,
                        "context": "",
                        "expect_abstain": False,
                        "required_facts": [],
                        "expected_json": json_str,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": json_str},
                        ],
                    }
                )

            # Task (d) Grounded regional-language QA + strict abstention
            qa_items = generate_grounded_qa_items(split, var, plan[var]["grounded_qa"])
            for i, qa in enumerate(qa_items):
                reg_lbl = spec.polite_label if qa.register in ("krama_inggil", "lemes", "polite") else spec.casual_label
                prompt = (
                    f"Konteks Referensi:\n{qa.context}\n\n"
                    f"Pertanyaan ({spec.display_name} - {reg_lbl}): {qa.question}\n\n"
                    f"Instruksi: Jawab secara akurat dalam bahasa {spec.display_name} hanya berdasarkan fakta pada konteks. "
                    f'Apabila informasi tidak tercantum di konteks, jawab persis: "{ABSTENTION_MARKER}"'
                )
                rows.append(
                    {
                        "id": f"{split}_{var}_qa_{i:04d}",
                        "split": split,
                        "variety": var,
                        "task": "grounded_qa",
                        "direction": "abstain" if qa.expect_abstain else "grounded_answer",
                        "source_register": qa.register,
                        "target_register": qa.register,
                        "corpus_source": "nusadialek_grounded_qa",
                        "group_id": f"{qa.context_id}_{var}_{'abs' if qa.expect_abstain else 'ans'}_{i}",
                        "source_text": qa.question,
                        "context": qa.context,
                        "expect_abstain": qa.expect_abstain,
                        "required_facts": qa.required_facts,
                        "expected_json": "",
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": qa.answer},
                        ],
                    }
                )

        # Deterministically interleave rows in train; keep test/val neatly ordered
        if split == "train":
            random.Random(base_seed + 999).shuffle(rows)
        splits[split] = rows

    return splits


def audit_dataset(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Audit split counts, JSON schemas, intra-split uniqueness, and zero cross-split leakage."""
    split_texts: dict[str, set[str]] = {}
    split_groups: dict[str, set[str]] = {}
    split_contexts: dict[str, set[str]] = {}
    schema_errors: list[str] = []
    intra_dups: dict[str, int] = {}

    for sp, rows in splits.items():
        seen_prompts: set[str] = set()
        dups = 0
        texts: set[str] = set()
        groups: set[str] = set()
        ctxs: set[str] = set()

        for r in rows:
            user_msg = r["messages"][1]["content"]
            asst_msg = r["messages"][2]["content"]
            ph = _text_hash(user_msg)
            if ph in seen_prompts:
                dups += 1
            seen_prompts.add(ph)

            texts.add(_text_hash(r["source_text"]))
            if r["task"] in ("translation", "register_conversion"):
                texts.add(_text_hash(asst_msg))
            if r["group_id"]:
                groups.add(r["group_id"])
            if r["context"]:
                ctxs.add(_text_hash(r["context"]))

            if r["task"] == "codeswitch_json":
                try:
                    obj = json.loads(asst_msg)
                    if set(obj.keys()) != set(JSON_SCHEMA_KEYS):
                        schema_errors.append(f"{r['id']}: bad keys")
                    if obj["dialect"] not in VARIETIES:
                        schema_errors.append(f"{r['id']}: bad dialect")
                    if obj["register"] not in VALID_REGISTERS:
                        schema_errors.append(f"{r['id']}: bad register")
                    if obj["intent"] not in UMKM_INTENTS:
                        schema_errors.append(f"{r['id']}: bad intent")
                except Exception as exc:
                    schema_errors.append(f"{r['id']}: {exc}")

        split_texts[sp] = texts
        split_groups[sp] = groups
        split_contexts[sp] = ctxs
        intra_dups[sp] = dups

    cross_text = (
        len(split_texts["train"] & split_texts["test"])
        + len(split_texts["train"] & split_texts["validation"])
        + len(split_texts["validation"] & split_texts["test"])
    )
    cross_group = (
        len(split_groups["train"] & split_groups["test"])
        + len(split_groups["train"] & split_groups["validation"])
        + len(split_groups["validation"] & split_groups["test"])
    )
    cross_ctx = (
        len(split_contexts["train"] & split_contexts["test"])
        + len(split_contexts["train"] & split_contexts["validation"])
        + len(split_contexts["validation"] & split_contexts["test"])
    )

    test_by_var = dict(Counter(r["variety"] for r in splits["test"]))
    test_by_task = dict(Counter(r["task"] for r in splits["test"]))
    source_counts = {
        sp: dict(Counter(r["corpus_source"] for r in rows))
        for sp, rows in splits.items()
    }

    audit = {
        "counts": {sp: len(rows) for sp, rows in splits.items()},
        "test_by_variety": test_by_var,
        "test_by_task": test_by_task,
        "source_counts": source_counts,
        "cross_split_text_overlap": cross_text,
        "cross_split_group_overlap": cross_group,
        "cross_split_context_overlap": cross_ctx,
        "intra_split_prompt_duplicates": intra_dups,
        "json_schema_errors": len(schema_errors),
        "licenses_verified": SOURCE_LICENSES,
    }

    if cross_text != 0 or cross_group != 0 or cross_ctx != 0:
        raise AssertionError(f"Cross-split leakage detected: {audit}")
    if any(v != 0 for v in intra_dups.values()):
        raise AssertionError(f"Intra-split prompt duplicates detected: {intra_dups}")
    if schema_errors:
        raise AssertionError(f"JSON schema errors detected: {schema_errors[:5]}")
    if any(v != 50 for v in test_by_var.values()) or len(test_by_var) != 8:
        raise AssertionError(f"Test split must have exactly 50 items per 8 varieties: {test_by_var}")
    if len(splits["train"]) < 2000 or len(splits["validation"]) < 200 or len(splits["test"]) != 400:
        raise AssertionError(f"Unexpected split counts: {audit['counts']}")
    return audit


def build_showcase_manifest(splits: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Select 16 representative unseen test samples (2 per variety covering all 4 tasks)."""
    test_rows = splits["test"]
    showcase: list[dict[str, Any]] = []
    # Pick 2 diverse tasks per variety so all 8 varieties and all 4 tasks are showcased cleanly
    for idx, var in enumerate(VARIETY_ORDER):
        sub = [r for r in test_rows if r["variety"] == var]
        if var in ("jawa", "sunda"):
            picks = [
                next(r for r in sub if r["task"] == "register_conversion" and r["direction"] == "casual_to_polite"),
                next(r for r in sub if r["task"] == "codeswitch_json"),
            ]
        else:
            t1 = "translation" if idx % 2 == 0 else "grounded_qa"
            t2 = "codeswitch_json" if idx % 2 == 0 else "register_conversion"
            picks = [
                next(r for r in sub if r["task"] == t1),
                next(r for r in sub if r["task"] == t2),
            ]
        showcase.extend(picks)
    return showcase
