#!/usr/bin/env python3
"""Build and audit NusaDialek-Bench (train >= 2,800, val = 320, unseen test = 400) + Parquet shards."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nusadialek.corpus_builder import (  # noqa: E402
    audit_dataset,
    build_all_splits,
    build_showcase_manifest,
)
from nusadialek.register_engine import parse_indonesian_idr  # noqa: E402


def _verify_idr_parser() -> None:
    cases = {
        "1,5jt": 1_500_000,
        "250rb": 250_000,
        "Rp1.250.000,-": 1_250_000,
        "375rb": 375_000,
        "1,75jt": 1_750_000,
    }
    for raw, expected in cases.items():
        got = parse_indonesian_idr(raw)
        if got != expected:
            raise AssertionError(f"IDR parse mismatch for {raw!r}: got {got}, expected {expected}")


def _write_parquet(rows: list[dict[str, Any]], out_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table(
        {
            "id": [r["id"] for r in rows],
            "split": [r["split"] for r in rows],
            "variety": [r["variety"] for r in rows],
            "task": [r["task"] for r in rows],
            "direction": [r["direction"] for r in rows],
            "source_register": [r["source_register"] for r in rows],
            "target_register": [r["target_register"] for r in rows],
            "corpus_source": [r["corpus_source"] for r in rows],
            "group_id": [r["group_id"] for r in rows],
            "source_text": [r["source_text"] for r in rows],
            "context": [r["context"] for r in rows],
            "expect_abstain": [bool(r["expect_abstain"]) for r in rows],
            "required_facts": [list(r["required_facts"]) for r in rows],
            "expected_json": [r["expected_json"] for r in rows],
            "messages": [json.dumps(r["messages"], ensure_ascii=False) for r in rows],
        }
    )
    pq.write_table(table, out_path, compression="snappy")


def build_all(
    out_dir: Path,
    cache_dir: Path,
    base_seed: int = 20261209,
    audit_only: bool = False,
    skip_parquet: bool = False,
) -> dict[str, Any]:
    _verify_idr_parser()
    splits = build_all_splits(cache_dir=cache_dir, base_seed=base_seed)
    audit = audit_dataset(splits)
    audit["base_seed"] = base_seed
    audit["idr_parser_verified"] = True

    showcase = build_showcase_manifest(splits)
    audit["showcase_count"] = len(showcase)

    if audit_only:
        audit["parquet_exported"] = False
        print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)
        return audit

    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir = out_dir / "data"
    parquet_ok = False
    if not skip_parquet:
        try:
            import pyarrow.parquet  # noqa: F401

            parquet_dir.mkdir(parents=True, exist_ok=True)
            parquet_ok = True
        except ImportError:
            print("[build_dataset] pyarrow unavailable; skipping Parquet export.", file=sys.stderr, flush=True)

    for sp, rows in splits.items():
        jsonl_path = out_dir / f"{sp}.jsonl"
        jsonl_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
        if parquet_ok:
            _write_parquet(rows, parquet_dir / f"{sp}-00000-of-00001.parquet")
        print(f"[build_dataset] {sp}: {len(rows)} samples", flush=True)

    audit["parquet_exported"] = parquet_ok
    (out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "showcase_manifest.json").write_text(
        json.dumps(showcase, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("[build_dataset] AUDIT_PASS:", json.dumps(audit, ensure_ascii=False), flush=True)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and audit NusaDialek-Bench")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "out_nusadialek_bench")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache_corpora")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--skip-parquet", action="store_true")
    args = parser.parse_args()
    build_all(args.out_dir, args.cache_dir, base_seed=args.seed, audit_only=args.audit_only, skip_parquet=args.skip_parquet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
