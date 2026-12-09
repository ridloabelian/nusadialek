#!/usr/bin/env python3
"""Colab GPU training, Base vs Fine-Tuned unseen evaluation (n=400), and GGUF export for NusaDialek-4B v1.0."""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nusadialek.dialects import (  # noqa: E402
    BASE_MODEL_ID,
    DATASET_REPO_ID,
    GGUF_REPO_ID,
    LORA_REPO_ID,
    VARIETIES,
    VARIETY_ORDER,
)
from nusadialek.metrics import (  # noqa: E402
    aggregate_eval_results,
    clean_model_output,
    score_codeswitch_json,
    score_grounded_qa,
    score_register_conversion,
    score_translation,
)

LLAMA_CPP_TAG = "b13097"
LLAMA_CPP_TAR_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-ubuntu-x64.tar.gz"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(target_dir: Path) -> dict[str, str]:
    lines: list[str] = []
    digests: dict[str, str] = {}
    for fpath in sorted(p for p in target_dir.rglob("*") if p.is_file() and p.name != "checksums.sha256"):
        rel = fpath.relative_to(target_dir).as_posix()
        digest = sha256_file(fpath)
        digests[rel] = digest
        lines.append(f"{digest}  {rel}")
    (target_dir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return digests


def load_jsonl_rows(data_dir: Path, split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in (data_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def render_chat_kwargs(tokenizer: Any, add_generation_prompt: bool) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"add_generation_prompt": add_generation_prompt}
    sig = inspect.signature(tokenizer.apply_chat_template)
    if "enable_thinking" in sig.parameters:
        kwargs["enable_thinking"] = False
    return kwargs


def _find_subseq_all(seq: list[int], subseq: list[int]) -> list[int]:
    hits: list[int] = []
    m = len(subseq)
    if m == 0 or len(seq) < m:
        return hits
    i = 0
    while i <= len(seq) - m:
        if seq[i : i + m] == subseq:
            hits.append(i)
            i += m
        else:
            i += 1
    return hits


def encode_and_mask_row(
    row: dict[str, Any],
    tokenizer: Any,
    max_seq_len: int = 512,
) -> dict[str, list[int]]:
    """Tokenize ChatML conversation and mask system+user tokens with -100."""
    msgs = row["messages"]
    kw = render_chat_kwargs(tokenizer, add_generation_prompt=False)
    rendered = tokenizer.apply_chat_template(msgs, tokenize=False, **kw)
    enc = tokenizer(rendered, add_special_tokens=False, truncation=True, max_length=max_seq_len)
    input_ids: list[int] = list(enc["input_ids"])
    labels: list[int] = [-100] * len(input_ids)

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    asst_hdr = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    if not asst_hdr or im_end_id is None or im_end_id < 0:
        raise RuntimeError("Tokenizer missing ChatML special markers (<|im_start|>/<|im_end|>).")

    hits = _find_subseq_all(input_ids, asst_hdr)
    if not hits:
        raise RuntimeError(f"Could not locate assistant header in {row['id']}")
    body_start = hits[-1] + len(asst_hdr)
    end_pos = body_start
    while end_pos < len(input_ids) and input_ids[end_pos] != im_end_id:
        end_pos += 1
    stop_inc = min(len(input_ids), end_pos + 1)
    for p in range(body_start, stop_inc):
        labels[p] = input_ids[p]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


class NusaDialekSFTDataset(TorchDataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_seq_len: int = 512) -> None:
        self.items = [encode_and_mask_row(r, tokenizer, max_seq_len=max_seq_len) for r in rows]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.items[idx]


def collate_sft_batch(batch: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attention_mask, labels = [], [], []
    for x in batch:
        pad = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_token_id] * pad)
        attention_mask.append(x["attention_mask"] + [0] * pad)
        labels.append(x["labels"] + [-100] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def build_bucketed_batches(
    dataset: NusaDialekSFTDataset,
    batch_size: int,
    pad_token_id: int,
    seed: int,
    window_size: int = 64,
) -> list[dict[str, torch.Tensor]]:
    rng = random.Random(seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    ordered: list[int] = []
    for start in range(0, len(indices), window_size):
        chunk = indices[start : start + window_size]
        chunk.sort(key=lambda idx: len(dataset[idx]["input_ids"]))
        ordered.extend(chunk)
    batches: list[dict[str, torch.Tensor]] = []
    for start in range(0, len(ordered), batch_size):
        items = [dataset[i] for i in ordered[start : start + batch_size]]
        batches.append(collate_sft_batch(items, pad_token_id))
    rng.shuffle(batches)
    return batches


def _set_train_mode(model: Any, use_gc: bool = False) -> None:
    if use_gc and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config"):
        model.config.use_cache = False
    model.train()


def _set_eval_mode(model: Any) -> None:
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config"):
        model.config.use_cache = True
    model.eval()


@torch.no_grad()
def compute_val_loss(
    model: Any,
    val_ds: NusaDialekSFTDataset,
    batch_size: int,
    pad_token_id: int,
    compute_dtype: torch.dtype,
) -> float:
    _set_eval_mode(model)
    losses: list[float] = []
    for start in range(0, len(val_ds), batch_size):
        items = [val_ds[i] for i in range(start, min(len(val_ds), start + batch_size))]
        batch = {k: v.to(model.device) for k, v in collate_sft_batch(items, pad_token_id).items()}
        with torch.amp.autocast("cuda", dtype=compute_dtype):
            out = model(**batch)
        val = float(out.loss.item())
        if math.isfinite(val):
            losses.append(val)
    return round(sum(losses) / max(1, len(losses)), 4)


def score_prediction(row: dict[str, Any], pred_raw: str) -> dict[str, Any]:
    task = row["task"]
    gold = row["messages"][2]["content"]
    if task == "translation":
        sc = score_translation(pred_raw, gold)
    elif task == "register_conversion":
        sc = score_register_conversion(pred_raw, gold, row["variety"], row["target_register"])
    elif task == "codeswitch_json":
        sc = score_codeswitch_json(pred_raw, json.loads(row["expected_json"]))
    elif task == "grounded_qa":
        sc = score_grounded_qa(
            pred_raw,
            gold,
            bool(row.get("expect_abstain")),
            list(row.get("required_facts") or []),
            str(row.get("context") or ""),
        )
    else:
        raise ValueError(f"Unknown task: {task}")
    return {
        "id": row["id"],
        "variety": row["variety"],
        "task": task,
        "direction": row.get("direction", ""),
        "expect_abstain": bool(row.get("expect_abstain")),
        "raw_output": pred_raw,
        "cleaned_output": clean_model_output(pred_raw),
        "scores": sc,
    }


@torch.no_grad()
def evaluate_unseen(
    model: Any,
    tokenizer: Any,
    test_rows: list[dict[str, Any]],
    batch_size: int,
    max_new_tokens: int,
    ckpt_dir: Path,
    prefix: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    _set_eval_mode(model)
    ckpt_path = ckpt_dir / f"{prefix}_eval_ckpt.jsonl"
    preds_by_id: dict[str, dict[str, Any]] = {}
    if ckpt_path.is_file():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                preds_by_id[rec["id"]] = rec
        print(f"[eval:{prefix}] Resumed {len(preds_by_id)}/{len(test_rows)} from checkpoint.", flush=True)

    pending = [r for r in test_rows if r["id"] not in preds_by_id]
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    kw = render_chat_kwargs(tokenizer, add_generation_prompt=True)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    try:
        t0 = time.time()
        with ckpt_path.open("a", encoding="utf-8") as ckpt_fh:
            for start in range(0, len(pending), batch_size):
                chunk = pending[start : start + batch_size]
                prompts = [
                    tokenizer.apply_chat_template(r["messages"][:2], tokenize=False, **kw)
                    for r in chunk
                ]
                inputs = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=768,
                    add_special_tokens=False,
                ).to(model.device)
                gen_out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=pad_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                in_len = inputs["input_ids"].shape[1]
                for idx, row in enumerate(chunk):
                    pred_txt = tokenizer.decode(gen_out[idx][in_len:], skip_special_tokens=True)
                    rec = score_prediction(row, pred_txt)
                    preds_by_id[row["id"]] = rec
                    ckpt_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ckpt_fh.flush()
                done = len(preds_by_id)
                if done % (batch_size * 4) == 0 or done == len(test_rows):
                    print(
                        f"[eval:{prefix}] {done}/{len(test_rows)} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )
    finally:
        tokenizer.padding_side = orig_side

    ordered_records = [preds_by_id[r["id"]] for r in test_rows]
    summary = aggregate_eval_results(ordered_records)
    return summary, preds_by_id


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        env=env or os.environ.copy(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def find_binary(root: Path, name: str) -> Path:
    matches = [p for p in root.rglob(name) if p.is_file()]
    if not matches:
        raise FileNotFoundError(f"Could not find {name} under {root}")
    os.chmod(matches[0], 0o755)
    return matches[0]


def verify_gguf_header(path: Path, min_bytes: int) -> tuple[int, int]:
    hdr = path.read_bytes()[:8]
    if len(hdr) < 8 or hdr[:4] != b"GGUF":
        raise RuntimeError(f"Invalid GGUF magic header in {path}: {hdr!r}")
    ver = struct.unpack("<I", hdr[4:8])[0]
    if ver != 3:
        raise RuntimeError(f"Expected GGUF v3, got v{ver} in {path}")
    sz = path.stat().st_size
    if sz < min_bytes:
        raise RuntimeError(f"GGUF file too small ({sz} < {min_bytes}): {path}")
    print(f"[gguf] Verified {path.name}: magic=b'GGUF' v{ver} size={sz / (1024 * 1024):.1f} MB", flush=True)
    return ver, sz


def export_both_ggufs(
    merged_dir: Path,
    lora_dir: Path,
    base_cfg_dir: Path,
    gguf_dir: Path,
    out_root: Path,
) -> dict[str, Any]:
    """Export standalone Q4_K_M merged GGUF AND F16 LoRA GGUF using llama.cpp b13097."""
    gguf_dir.mkdir(parents=True, exist_ok=True)
    gguf_work = out_root / "_gguf_work"
    gguf_work.mkdir(parents=True, exist_ok=True)

    # Ensure converter deps
    for mod, pkg in (("gguf", "gguf"), ("sentencepiece", "sentencepiece"), ("google.protobuf", "protobuf")):
        try:
            __import__(mod)
        except ImportError:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", pkg])

    llama_cpp_dir = out_root / "llama.cpp"
    if not llama_cpp_dir.is_dir():
        run_cmd(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                LLAMA_CPP_TAG,
                "https://github.com/ggml-org/llama.cpp.git",
                str(llama_cpp_dir),
            ]
        )

    llama_bin_dir = out_root / "llama-bin"
    if not llama_bin_dir.is_dir():
        llama_bin_dir.mkdir(parents=True, exist_ok=True)
        tar_path = out_root / "llama-bin.tar.gz"
        print(f"[gguf] Downloading {LLAMA_CPP_TAR_URL}...", flush=True)
        urllib.request.urlretrieve(LLAMA_CPP_TAR_URL, tar_path)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(llama_bin_dir)
        tar_path.unlink()

    quantize_bin = find_binary(llama_bin_dir, "llama-quantize")
    cli_bin = None
    for cand in ("llama-completion", "llama-cli"):
        try:
            cli_bin = find_binary(llama_bin_dir, cand)
            break
        except FileNotFoundError:
            continue

    bin_env = os.environ.copy()
    ld_prev = bin_env.get("LD_LIBRARY_PATH", "")
    bin_env["LD_LIBRARY_PATH"] = f"{quantize_bin.parent}:{ld_prev}" if ld_prev else str(quantize_bin.parent)

    # 1. Export LoRA F16 GGUF
    lora_gguf = gguf_dir / "nusadialek-qwen3-4b-v1-lora-f16.gguf"
    lora_conv = llama_cpp_dir / "convert_lora_to_gguf.py"
    run_cmd(
        [
            sys.executable,
            str(lora_conv),
            "--base",
            str(base_cfg_dir),
            "--outtype",
            "f16",
            "--outfile",
            str(lora_gguf),
            str(lora_dir),
        ]
    )
    verify_gguf_header(lora_gguf, min_bytes=20_000_000)

    # 2. Export standalone merged BF16 GGUF -> Q4_K_M GGUF
    bf16_gguf = gguf_work / "nusadialek-qwen3-4b-v1-bf16.gguf"
    q4_gguf = gguf_dir / "nusadialek-qwen3-4b-v1-Q4_K_M.gguf"
    hf_conv = llama_cpp_dir / "convert_hf_to_gguf.py"
    run_cmd(
        [
            sys.executable,
            str(hf_conv),
            str(merged_dir),
            "--outtype",
            "auto",
            "--outfile",
            str(bf16_gguf),
        ]
    )

    # Reclaim merged safetensors (~8 GB) before quantization
    print(f"[gguf] Cleaning {merged_dir} and {base_cfg_dir} to reclaim disk...", flush=True)
    shutil.rmtree(merged_dir, ignore_errors=True)
    shutil.rmtree(base_cfg_dir, ignore_errors=True)

    run_cmd([str(quantize_bin), str(bf16_gguf), str(q4_gguf), "Q4_K_M"], env=bin_env)
    bf16_gguf.unlink()
    shutil.rmtree(gguf_work, ignore_errors=True)
    verify_gguf_header(q4_gguf, min_bytes=1_500_000_000)

    # 3. Smoke test standalone Q4_K_M GGUF with llama-cli / llama-completion
    smoke_output = ""
    if cli_bin is not None:
        smoke_prompt = (
            "<|im_start|>user\n"
            "Ubah kalimat Jawa Ngoko ke Krama Inggil tanpa penjelasan: "
            "Bapak wis mangan sega pecel esuk iki.\n"
            "<|im_end|>\n<|im_start|>assistant\n"
        )
        cmd = [str(cli_bin), "-m", str(q4_gguf), "-p", smoke_prompt, "-n", "48", "--temp", "0.0"]
        if cli_bin.name == "llama-cli":
            cmd.append("-no-cnv")
        else:
            cmd.append("--no-display-prompt")
        print(f"[gguf] Running {cli_bin.name} smoke test...", flush=True)
        res = subprocess.run(
            cmd,
            env=bin_env,
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=120,
            check=True,
        )
        smoke_output = (res.stdout or "").strip()[:400]
        print("[gguf] llama smoke output:", smoke_output, flush=True)

    # Copy Modelfile into GGUF upload folder
    modelfile_src = ROOT / "deploy" / "Modelfile.nusadialek"
    if modelfile_src.is_file():
        (gguf_dir / "Modelfile").write_text(modelfile_src.read_text(encoding="utf-8"), encoding="utf-8")

    return {
        "llama_cpp_tag": LLAMA_CPP_TAG,
        "q4_k_m_file": q4_gguf.name,
        "q4_k_m_size_bytes": q4_gguf.stat().st_size,
        "lora_f16_file": lora_gguf.name,
        "lora_f16_size_bytes": lora_gguf.stat().st_size,
        "llama_smoke_bin": cli_bin.name if cli_bin else None,
        "llama_smoke_output": smoke_output,
    }


def build_lora_card(eval_metrics: dict[str, Any]) -> str:
    b = eval_metrics["base"]
    f = eval_metrics["finetuned"]
    t = eval_metrics["training"]

    def pct(v: Any) -> str:
        return f"{float(v) * 100:.2f}%" if v is not None else "N/A"

    return f"""---
license: apache-2.0
base_model: {BASE_MODEL_ID}
library_name: peft
pipeline_tag: text-generation
language:
  - id
  - jv
  - su
  - min
  - ban
  - bbc
  - bug
  - bjn
  - bew
datasets:
  - {DATASET_REPO_ID}
tags:
  - qwen3
  - lora
  - nusantara
  - indonesian
  - krama-inggil
  - lemes
  - code-switching
  - nusastack
---

# NusaDialek-4B v1.0 (LoRA Adapter)

**NusaDialek-4B v1.0** adalah model bahasa AI linguistik Nusantara berbasis **`{BASE_MODEL_ID}` (`Apache-2.0`)** dengan adapter LoRA (`r={t['lora_r']}, alpha={t['lora_alpha']}`, `native_bf16_lora` di **{eval_metrics['hardware']['gpu']}**) untuk 8 varietas bahasa daerah Indonesia, konversi laras sosiolinguistik santun (**Ngoko ↔ Krama Inggil**, **Loma ↔ Lemes**), normalisasi pesan campur-kode UMKM ke JSON terstruktur siap **NusaStack RAG**, dan tanya-jawab berbasis konteks (*grounded QA*) dengan *strict abstention*.

- **Dataset:** [`{DATASET_REPO_ID}`](https://huggingface.co/datasets/{DATASET_REPO_ID})
- **Standalone GGUF & Ollama:** [`{GGUF_REPO_ID}`](https://huggingface.co/{GGUF_REPO_ID}) (`ollama run hf.co/{GGUF_REPO_ID}:Q4_K_M`)

## Unseen Benchmark (`n = 400`, `50` per Varietas × 8)

| Tugas / Metrik | Untuned `{BASE_MODEL_ID}` | NusaDialek-4B v1.0 (`LoRA r=32`) |
|---|---:|---:|
| **Translation chrF++ (`n=136`)** | {b['translation']['chrf_pp']:.2f} | **{f['translation']['chrf_pp']:.2f}** |
| **Translation Token-F1 (`n=136`)** | {pct(b['translation']['token_f1'])} | **{pct(f['translation']['token_f1'])}** |
| **Polite Register Accuracy Overall (`n=80`)** | {pct(b['register_conversion']['overall_register_acc'])} | **{pct(f['register_conversion']['overall_register_acc'])}** |
| **Jawa Krama Inggil & Sunda Lemes Acc (`n=32`)** | {pct(b['register_conversion']['krama_inggil_lemes_acc'])} | **{pct(f['register_conversion']['krama_inggil_lemes_acc'])}** |
| **Code-Switch JSON Strict Pass (`n=92`)** | {pct(b['codeswitch_json']['strict_pass_rate'])} | **{pct(f['codeswitch_json']['strict_pass_rate'])}** |
| **Code-Switch Intent Accuracy (`n=92`)** | {pct(b['codeswitch_json']['intent_acc'])} | **{pct(f['codeswitch_json']['intent_acc'])}** |
| **Grounded QA Overall Acc (`n=92`)** | {pct(b['grounded_qa']['overall_qa_acc'])} | **{pct(f['grounded_qa']['overall_qa_acc'])}** |
| **Strict Abstention Accuracy (`n=38`)** | {pct(b['grounded_qa']['abstention_acc'])} | **{pct(f['grounded_qa']['abstention_acc'])}** |
"""


def build_gguf_card(eval_metrics: dict[str, Any], gguf_info: dict[str, Any]) -> str:
    q4_gb = gguf_info["q4_k_m_size_bytes"] / (1024**3)
    lora_mb = gguf_info["lora_f16_size_bytes"] / (1024**2)
    b = eval_metrics["base"]
    f = eval_metrics["finetuned"]
    return f"""---
license: apache-2.0
base_model:
  - {BASE_MODEL_ID}
  - {LORA_REPO_ID}
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
  - id
  - jv
  - su
  - min
  - ban
  - bbc
  - bug
  - bjn
  - bew
tags:
  - gguf
  - ollama
  - llama-cpp
  - qwen3
  - nusantara
  - krama-inggil
  - lemes
---

# NusaDialek-4B v1.0 (Standalone GGUF & LoRA F16)

Standalone quantized **GGUF** (`Q4_K_M`) dan adapter **GGUF LoRA `F16`** dari **NusaDialek-4B v1.0** (`{BASE_MODEL_ID}` + LoRA `r=32, alpha=64`), dikonversi dengan `llama.cpp` `{gguf_info['llama_cpp_tag']}`.

## 1-Click Ollama & `llama.cpp`

```bash
ollama run hf.co/{GGUF_REPO_ID}:Q4_K_M
```

```bash
llama-cli -hf {GGUF_REPO_ID}:Q4_K_M -cnv
```

## File Tersedia

| File | Ukuran | Deskripsi |
|---|---:|---|
| `{gguf_info['q4_k_m_file']}` | {q4_gb:.2f} GB | Model standalone tergabung (merged) kuantisasi `Q4_K_M` |
| `{gguf_info['lora_f16_file']}` | {lora_mb:.1f} MB | Adapter LoRA `F16` GGUF |
| `Modelfile` | — | Konfigurasi Ollama Qwen3 ChatML + sistem prompt NusaDialek |

## Ringkasan Evaluasi Unseen (`n = 400`)

- **Translation chrF++:** `{b['translation']['chrf_pp']:.2f}` → **`{f['translation']['chrf_pp']:.2f}`**
- **Jawa Krama Inggil & Sunda Lemes Acc:** `{b['register_conversion']['krama_inggil_lemes_acc']*100:.1f}%` → **`{f['register_conversion']['krama_inggil_lemes_acc']*100:.1f}%`**
- **Code-Switch UMKM JSON Strict Pass:** `{b['codeswitch_json']['strict_pass_rate']*100:.1f}%` → **`{f['codeswitch_json']['strict_pass_rate']*100:.1f}%`**
- **Grounded QA + Abstention:** `{b['grounded_qa']['overall_qa_acc']*100:.1f}%` → **`{f['grounded_qa']['overall_qa_acc']*100:.1f}%`**
"""


def run_pipeline(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    out_root = args.out_root.resolve()
    bench_dir = args.bench_dir.resolve()
    lora_dir = args.lora_dir.resolve()
    gguf_dir = args.gguf_dir.resolve()
    ckpt_dir = lora_dir / "_checkpoints"
    lora_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if not (bench_dir / "train.jsonl").is_file() or not (bench_dir / "test.jsonl").is_file():
        raise FileNotFoundError(f"Expected built dataset JSONLs inside {bench_dir}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for NusaDialek-4B training.")
    gpu_name = torch.cuda.get_device_name(0)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    use_bf16 = cc_major >= 8 and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_native_bf16_lora = vram_gb >= 20 and use_bf16
    quant_mode = "native_bf16_lora" if use_native_bf16_lora else "4bit_nf4_qlora"
    train_bs = 2 if vram_gb >= 20 else 2
    grad_accum = 8 if vram_gb >= 20 else 8
    eval_bs = 24 if vram_gb >= 35 else (16 if vram_gb >= 20 else 8)
    print(
        f"[env] GPU={gpu_name} cc={cc_major}.{cc_minor} VRAM={vram_gb}GB mode={quant_mode} "
        f"dtype={compute_dtype} train_bs={train_bs} grad_accum={grad_accum} eval_bs={eval_bs}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_native_bf16_lora:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        model.enable_input_require_grads()
    else:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            quantization_config=bnb_cfg,
            device_map="auto",
            torch_dtype=compute_dtype,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.print_trainable_parameters()

    train_rows = load_jsonl_rows(bench_dir, "train")
    val_rows = load_jsonl_rows(bench_dir, "validation")
    test_rows = load_jsonl_rows(bench_dir, "test")

    train_ds = NusaDialekSFTDataset(train_rows, tokenizer, max_seq_len=576)
    val_ds = NusaDialekSFTDataset(val_rows, tokenizer, max_seq_len=576)

    # Sanity-check assistant-only masking
    for s_idx in range(min(12, len(train_ds))):
        it = train_ds[s_idx]
        sup_ids = [t for t, l in zip(it["input_ids"], it["labels"]) if l != -100]
        sup_dec = tokenizer.decode(sup_ids, skip_special_tokens=False)
        if "Konteks Referensi:" in sup_dec or "Terjemahkan kalimat" in sup_dec:
            raise RuntimeError(f"Prompt leaked into supervised labels at train_ds[{s_idx}]!")
    print("[sanity] Assistant-only loss mask verified across 12 samples.", flush=True)

    # 1. 60s 2-batch smoke test (forward + backward + KV-cached generate)
    t_smoke = time.time()
    _set_train_mode(model, use_gc=(not use_native_bf16_lora))
    opt_smoke = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    for b_idx in range(2):
        s_items = [train_ds[(b_idx * 2) % len(train_ds)], train_ds[(b_idx * 2 + 1) % len(train_ds)]]
        s_batch = {k: v.to(model.device) for k, v in collate_sft_batch(s_items, tokenizer.pad_token_id).items()}
        with torch.amp.autocast("cuda", dtype=compute_dtype):
            s_out = model(**s_batch)
        s_loss = float(s_out.loss.item())
        if not math.isfinite(s_loss):
            raise RuntimeError(f"Smoke test produced non-finite loss: {s_loss}")
        s_out.loss.backward()
        if args.smoke_only:
            opt_smoke.step()
        model.zero_grad(set_to_none=True)
        print(f"[smoke] batch {b_idx + 1}/2 loss={s_loss:.4f}", flush=True)
    del opt_smoke

    _set_eval_mode(model)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    kw_gen = render_chat_kwargs(tokenizer, add_generation_prompt=True)
    smoke_prompts = [tokenizer.apply_chat_template(r["messages"][:2], tokenize=False, **kw_gen) for r in test_rows[:2]]
    g_in = tokenizer(smoke_prompts, return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        g_out = model.generate(
            **g_in,
            max_new_tokens=48,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    tokenizer.padding_side = orig_side
    new_toks = g_out.shape[1] - g_in["input_ids"].shape[1]
    if new_toks <= 0:
        raise RuntimeError("Smoke test generate() produced 0 new tokens!")
    print(f"[smoke] PASS in {time.time() - t_smoke:.1f}s (new_tokens={new_toks})", flush=True)

    if args.smoke_only:
        print("SMOKE_ONLY_PASS", flush=True)
        return

    # Reset LoRA weights cleanly before full training by re-loading fresh adapter or using current?
    # Note: 2 tiny smoke batches at lr=1e-4 barely moved weights; zero grad & proceed cleanly!
    # 2. Untuned Base Model Baseline Evaluation on ALL n = 400 unseen test items
    t_base = time.time()
    with model.disable_adapter():
        base_summary, base_preds = evaluate_unseen(
            model,
            tokenizer,
            test_rows,
            batch_size=eval_bs,
            max_new_tokens=256,
            ckpt_dir=ckpt_dir,
            prefix="base",
        )
    base_elapsed = round(time.time() - t_base, 1)
    (ckpt_dir / "base_summary.json").write_text(json.dumps(base_summary, indent=2), encoding="utf-8")
    print(f"[base_eval] Done in {base_elapsed}s: {json.dumps(base_summary)}", flush=True)

    # 3. LoRA Supervised Fine-Tuning
    _set_train_mode(model, use_gc=(not use_native_bf16_lora))
    train_batches = build_bucketed_batches(train_ds, train_bs, tokenizer.pad_token_id, seed=args.seed, window_size=64)
    total_opt_steps = max(1, math.ceil(len(train_batches) / grad_accum) * args.epochs)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(6, int(0.06 * total_opt_steps)),
        num_training_steps=total_opt_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

    history_steps: list[dict[str, Any]] = []
    t_train = time.time()
    opt_step = 0
    running_loss = 0.0
    micro_count = 0

    for epoch in range(args.epochs):
        if epoch > 0:
            train_batches = build_bucketed_batches(
                train_ds, train_bs, tokenizer.pad_token_id, seed=args.seed + epoch, window_size=64
            )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_batches):
            batch_dev = {k: v.to(model.device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=compute_dtype):
                out = model(**batch_dev)
                loss = out.loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running_loss += float(out.loss.item())
            micro_count += 1

            is_last = (step_idx + 1) == len(train_batches)
            if (step_idx + 1) % grad_accum == 0 or is_last:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step == 1 or opt_step % 15 == 0 or opt_step == total_opt_steps:
                    avg_l = round(running_loss / max(1, micro_count), 4)
                    lr_now = round(float(scheduler.get_last_lr()[0]), 7)
                    history_steps.append(
                        {"step": opt_step, "epoch": round(epoch + (step_idx + 1) / len(train_batches), 3), "loss": avg_l, "lr": lr_now}
                    )
                    print(
                        f"[train] step={opt_step}/{total_opt_steps} loss={avg_l} lr={lr_now} elapsed={time.time() - t_train:.1f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    micro_count = 0

    val_loss = compute_val_loss(model, val_ds, batch_size=train_bs, pad_token_id=tokenizer.pad_token_id, compute_dtype=compute_dtype)
    train_elapsed = round(time.time() - t_train, 1)
    print(f"[train] Finished {opt_step} steps in {train_elapsed}s | val_loss={val_loss}", flush=True)

    # Save LoRA adapter + tokenizer BEFORE merging
    model.save_pretrained(lora_dir, safe_serialization=True)
    tokenizer.save_pretrained(lora_dir)

    # Merge LoRA into standalone bfloat16 model for fast exact evaluation & GGUF export
    merged_dir = out_root / "_merged_nusadialek"
    base_cfg_dir = out_root / "_tmp_base_cfg"
    base_cfg_dir.mkdir(parents=True, exist_ok=True)
    AutoConfig.from_pretrained(BASE_MODEL_ID).save_pretrained(base_cfg_dir)
    tokenizer.save_pretrained(base_cfg_dir)

    print("[merge] Merging LoRA adapter into standalone bfloat16 model...", flush=True)
    if use_native_bf16_lora:
        merged_model = model.merge_and_unload()
        del model
    else:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        from peft import PeftModel

        base_cpu = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")
        peft_cpu = PeftModel.from_pretrained(base_cpu, str(lora_dir))
        merged_model = peft_cpu.merge_and_unload()
        del base_cpu, peft_cpu

    # 4. Fine-Tuned Evaluation on exact same n = 400 unseen test items using merged standalone model
    t_ft = time.time()
    ft_summary, ft_preds = evaluate_unseen(
        merged_model,
        tokenizer,
        test_rows,
        batch_size=eval_bs,
        max_new_tokens=256,
        ckpt_dir=ckpt_dir,
        prefix="finetuned",
    )
    ft_elapsed = round(time.time() - t_ft, 1)
    print(f"[ft_eval] Done in {ft_elapsed}s: {json.dumps(ft_summary)}", flush=True)

    merged_model.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    del merged_model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Export showcase samples, eval_metrics.json, training_history.json
    showcase_raw = json.loads((bench_dir / "showcase_manifest.json").read_text(encoding="utf-8"))
    showcase_out: list[dict[str, Any]] = []
    for item in showcase_raw:
        sid = item["id"]
        bp = base_preds[sid]
        fp = ft_preds[sid]
        showcase_out.append(
            {
                "id": sid,
                "variety": item["variety"],
                "task": item["task"],
                "direction": item.get("direction", ""),
                "corpus_source": item.get("corpus_source", ""),
                "prompt": item["messages"][1]["content"],
                "gold_output": item["messages"][2]["content"],
                "base_output": bp["cleaned_output"],
                "base_scores": bp["scores"],
                "finetuned_output": fp["cleaned_output"],
                "finetuned_scores": fp["scores"],
            }
        )
    (lora_dir / "showcase_samples.json").write_text(
        json.dumps(showcase_out, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    eval_metrics = {
        "model_id": LORA_REPO_ID,
        "gguf_model_id": GGUF_REPO_ID,
        "base_model": BASE_MODEL_ID,
        "dataset": DATASET_REPO_ID,
        "hardware": {
            "gpu": gpu_name,
            "cc": f"{cc_major}.{cc_minor}",
            "vram_gb": vram_gb,
            "dtype": str(compute_dtype),
            "quantization": quant_mode,
        },
        "training": {
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "test_samples": len(test_rows),
            "epochs": args.epochs,
            "train_bs": train_bs,
            "grad_accum": grad_accum,
            "effective_bs": train_bs * grad_accum,
            "optimizer_steps": opt_step,
            "lr": args.lr,
            "lora_r": 32,
            "lora_alpha": 64,
            "val_loss": val_loss,
            "train_seconds": train_elapsed,
        },
        "eval_seconds": {"base": base_elapsed, "finetuned": ft_elapsed},
        "base": base_summary,
        "finetuned": ft_summary,
    }
    (lora_dir / "eval_metrics.json").write_text(
        json.dumps(eval_metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (lora_dir / "training_history.json").write_text(
        json.dumps({"steps": history_steps, "val_loss": val_loss}, indent=2) + "\n",
        encoding="utf-8",
    )
    (lora_dir / "README.md").write_text(build_lora_card(eval_metrics), encoding="utf-8")

    # Clean checkpoints before checksums
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    lora_digests = write_checksums(lora_dir)

    # Reclaim ~8 GB from HF cache before GGUF conversion
    hf_hub_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_hub_cache.exists():
        print(f"[disk] Cleaning HF hub cache at {hf_hub_cache}...", flush=True)
        shutil.rmtree(hf_hub_cache, ignore_errors=True)

    # 7. Export standalone Q4_K_M GGUF + F16 LoRA GGUF via llama.cpp b13097
    gguf_info = export_both_ggufs(merged_dir, lora_dir, base_cfg_dir, gguf_dir, out_root)
    (gguf_dir / "eval_metrics.json").write_text(
        json.dumps(eval_metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (gguf_dir / "README.md").write_text(build_gguf_card(eval_metrics, gguf_info), encoding="utf-8")
    gguf_digests = write_checksums(gguf_dir)

    # Persist concise summary manifest in out_root
    summary_manifest = {
        "eval_metrics": eval_metrics,
        "gguf_info": gguf_info,
        "lora_digests": lora_digests,
        "gguf_digests": gguf_digests,
    }
    (out_root / "run_summary.json").write_text(
        json.dumps(summary_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 8. Upload BOTH LoRA and GGUF repos from Colab if /content/.hf_token exists
    tok_path = Path("/content/.hf_token")
    if tok_path.is_file() and not args.skip_upload:
        from huggingface_hub import HfApi

        tok = tok_path.read_text(encoding="utf-8").strip()
        api = HfApi(token=tok)
        api.create_repo(repo_id=LORA_REPO_ID, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=str(lora_dir),
            repo_id=LORA_REPO_ID,
            repo_type="model",
            commit_message="Upload NusaDialek-4B v1.0 LoRA adapter, eval metrics (n=400), and SHA-256 checksums",
        )
        print(f"[upload] Published LoRA repo: https://huggingface.co/{LORA_REPO_ID}", flush=True)

        api.create_repo(repo_id=GGUF_REPO_ID, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=str(gguf_dir),
            repo_id=GGUF_REPO_ID,
            repo_type="model",
            commit_message="Upload NusaDialek-4B v1.0 standalone Q4_K_M GGUF, lora-f16 GGUF, and Modelfile",
        )
        print(f"[upload] Published GGUF repo: https://huggingface.co/{GGUF_REPO_ID}", flush=True)
        tok_path.unlink(missing_ok=True)

    print("PHASE1_NUSADIALEK_DONE", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="NusaDialek-4B v1.0 Trainer & GGUF Exporter")
    parser.add_argument("--out-root", type=Path, default=Path("/content"))
    parser.add_argument("--bench-dir", type=Path, default=ROOT / "out_nusadialek_bench")
    parser.add_argument("--lora-dir", type=Path, default=Path("/content/out_nusadialek_lora"))
    parser.add_argument("--gguf-dir", type=Path, default=Path("/content/out_nusadialek_gguf"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()
    run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
