#!/usr/bin/env python3
"""Publish NusaDialek-4B interactive playground Space after syncing evaluated data artifacts."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nusadialek.dialects import SPACE_REPO_ID  # noqa: E402


def main() -> int:
    artifacts_dir = ROOT / "artifacts"
    space_dir = ROOT / "space_playground"
    data_dir = space_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("eval_metrics.json", "showcase_samples.json"):
        src = artifacts_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing {src}; sync Colab artifacts first.")
        shutil.copy2(src, data_dir / fname)

    api = HfApi()
    api.create_repo(
        repo_id=SPACE_REPO_ID,
        repo_type="space",
        space_sdk="static",
        private=False,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(space_dir),
        repo_id=SPACE_REPO_ID,
        repo_type="space",
        commit_message="Deploy NusaDialek-4B v1.0 interactive 8-dialect & NusaStack RAG Space",
    )
    print(f"PUBLISHED_SPACE: https://huggingface.co/spaces/{SPACE_REPO_ID}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
