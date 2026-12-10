# NusaDialek-4B v1.0 (`ridloabelian/nusadialek-qwen3-4b-lora`)

[![Dataset](https://img.shields.io/badge/HF%20Dataset-ridloabelian%2Fnusadialek--bench-blue)](https://huggingface.co/datasets/ridloabelian/nusadialek-bench)
[![Model LoRA](https://img.shields.io/badge/HF%20LoRA-ridloabelian%2Fnusadialek--qwen3--4b--lora-green)](https://huggingface.co/ridloabelian/nusadialek-qwen3-4b-lora)
[![Model GGUF](https://img.shields.io/badge/HF%20GGUF-ridloabelian%2Fnusadialek--qwen3--4b--gguf-teal)](https://huggingface.co/ridloabelian/nusadialek-qwen3-4b-gguf)
[![Playground](https://img.shields.io/badge/HF%20Space-nusadialek--playground-purple)](https://huggingface.co/spaces/ridloabelian/nusadialek-playground)
[![License](https://img.shields.io/badge/License-Apache--2.0-orange)](LICENSE)
[![CI](https://github.com/ridloabelian/nusadialek/actions/workflows/ci.yml/badge.svg)](https://github.com/ridloabelian/nusadialek/actions/workflows/ci.yml)

**NusaDialek-4B v1.0** adalah model AI linguistik Nusantara berbasis **`Qwen/Qwen3-4B-Instruct-2507` (`Apache-2.0`)** dengan adapter LoRA (`r=32, alpha=64`, native `bf16`) serta ekspor **GGUF** (`nusadialek-qwen3-4b-v1-Q4_K_M.gguf` + `nusadialek-qwen3-4b-v1-lora-f16.gguf`) menggunakan `llama.cpp` release **`b13097`**.

---

## Cakupan 8 Varietas Nusantara & 4 Tugas

- **8 Varietas Nusantara:**
  1. **Jawa** (`Ngoko` & `Krama Inggil`)
  2. **Sunda** (`Loma` & `Lemes`)
  3. **Minangkabau**
  4. **Bali**
  5. **Batak Toba**
  6. **Bugis / Makassar**
  7. **Banjar**
  8. **Betawi & Urban Nusantara Code-Switching**
- **4 Tugas Terintegrasi:**
  1. **Penerjemahan Dua Arah (`Daerah <-> Indonesia Baku`)** berbasis korpus paralel manusia berlisensi permisif: `indonlp/NusaX-MT` (`CC-BY-SA-4.0`), `Muennighoff/flores200` (`CC-BY-SA-4.0`), `indonlp/nusatranslation_mt` (`Apache-2.0`), dan `google/fleurs` (`CC-BY-4.0`).
  2. **Konversi Laras Sosiolinguistik Santun (`Ngoko <-> Krama Inggil`, `Loma <-> Lemes`)** yang membedakan *Krama Andhap/Madya* vs *Krama Inggil* serta *Lemes keur Sorangan* vs *Lemes keur Batur*.
  3. **Normalisasi Pesan UMKM/Warga Campur-Kode -> JSON 5-Kunci** (`normalized_id`, `dialect`, `register`, `intent`, `entities`) siap disambungkan ke **NusaStack RAG** (`src/nusadialek/rag_bridge.py`).
  4. **Tanya-Jawab Regional Berbasis Konteks (*Grounded Regional QA*)** dengan penolakan tegas (*strict abstention*) saat fakta tidak tercantum dalam konteks.

---

## Audit Korpus `NusaDialek-Bench` (`ridloabelian/nusadialek-bench`)

- **Split Disjoint:** `train = 3,224` | `validation = 320` | `test = 400` (`50` item per varietas × `8` varietas)
- **Komposisi Test Unseen (`n = 400`):** `translation = 136`, `register_conversion = 80`, `codeswitch_json = 92`, `grounded_qa = 92`
- **Verifikasi Nol Kebocoran:** `cross_split_text_overlap = 0`, `cross_split_group_overlap = 0`, `cross_split_context_overlap = 0`, `intra_split_prompt_duplicates = 0`, `json_schema_errors = 0`

---

## Hasil Evaluasi Unseen (`n = 400`): Base vs NusaDialek-4B v1.0

Pelatihan dijalankan pada **`NVIDIA L4` (`22.0 GB`)** dalam `torch.bfloat16` (`epochs=3`, `effective_bs=16`, `optimizer_steps=606`, `lr=2.0e-4`, `val_loss=1.6503`, durasi `2,583.0` detik).

### Ringkasan Per Tugas (`n = 400`)

| Tugas | Metrik Utama | Untuned Base (`Qwen3-4B-Instruct-2507`) | NusaDialek-4B v1.0 (Merged FT) | Delta |
|---|---|---:|---:|---:|
| **Translation (`n=136`)** | chrF++ / Token-F1 | `34.5238` / `0.3186` | **`40.3944`** / **`0.3926`** | **`+5.8706`** / `+0.0740` |
| **Register Conversion (`n=80`)** | Overall Register Acc | `11.25%` (`0.1125`) | **`70.00%`** (`0.7000`) | **`+58.75 pp`** |
| **Register (`Krama Inggil / Lemes`, `n=32`)** | Krama Inggil / Lemes Acc | `0.00%` (`0.0000`) | **`50.00%`** (`0.5000`) | **`+50.00 pp`** |
| **Register Markers / Cleanliness (`n=80`)** | Marker Hit / No-Contam | `40.00%` / `36.25%` | **`93.75%`** / **`78.75%`** | `+53.75 pp` / `+42.50 pp` |
| **Code-Switch UMKM JSON (`n=92`)** | Exact Schema / Dialect / Intent | `0.00%` / `0.00%` / `0.00%` | **`100.00%`** / **`100.00%`** / **`100.00%`** | **`+100.00 pp`** |
| **Code-Switch UMKM JSON (`n=92`)** | Strict Pass / Entity-F1 / Norm-F1 | `0.00%` / `0.1686` / `0.0363` | **`96.74%`** / **`0.8845`** / **`0.9773`** | **`+96.74 pp`** |
| **Grounded Regional QA (`n=92`)** | Overall QA / Grounded / Abstention | `73.91%` / `57.41%` / `97.37%` | **`88.04%`** / **`83.33%`** / `94.74%` | **`+14.13 pp`** (`+25.92 pp` grounded) |

### Rincian Per Varietas (`n = 50` per varietas)

| Varietas | Translation chrF++ (Base -> FT) | Register Acc (Base -> FT) | Code-Switch Pass (Base -> FT) | Grounded QA Pass (Base -> FT) |
|---|---:|---:|---:|---:|
| **Jawa** | `40.1350 -> 44.9486` | `0.00% -> 62.50%` | `0.00% -> 100.00%` | `90.00% -> 80.00%` |
| **Sunda** | `36.2171 -> 39.9514` | `0.00% -> 37.50%` | `0.00% -> 100.00%` | `60.00% -> 80.00%` |
| **Minangkabau** | `42.9728 -> 46.2817` | `0.00% -> 50.00%` | `0.00% -> 100.00%` | `75.00% -> 83.33%` |
| **Bali** | `32.4261 -> 40.8039` | `0.00% -> 75.00%` | `0.00% -> 91.67%` | `83.33% -> 100.00%` |
| **Batak Toba** | `27.4450 -> 33.7800` | `0.00% -> 75.00%` | `0.00% -> 91.67%` | `66.67% -> 83.33%` |
| **Bugis / Makassar** | `24.1222 -> 29.9439` | `0.00% -> 100.00%` | `0.00% -> 100.00%` | `58.33% -> 75.00%` |
| **Banjar** | `35.8722 -> 41.6717` | `50.00% -> 100.00%` | `0.00% -> 91.67%` | `75.00% -> 100.00%` |
| **Betawi & CS** | `38.6228 -> 46.6878` | `62.50% -> 100.00%` | `0.00% -> 100.00%` | `83.33% -> 100.00%` |

---

## Ekspor GGUF (`llama.cpp b13097`) & Jalankan 1-Klik dengan Ollama

Semua berkas GGUF terverifikasi header `magic = b'GGUF'` versi `3` dan lulus *smoke test* inferensi dengan `llama-completion` (`b13097`):

```bash
ollama run hf.co/ridloabelian/nusadialek-qwen3-4b-gguf:Q4_K_M
```

| Repositori / Berkas | Ukuran | SHA-256 Digest |
|---|---:|---|
| [`nusadialek-qwen3-4b-v1-Q4_K_M.gguf`](https://huggingface.co/ridloabelian/nusadialek-qwen3-4b-gguf/blob/main/nusadialek-qwen3-4b-v1-Q4_K_M.gguf) | `2,497,278,976` B | `81da1db1f17f5ff1ef2d56aa3b708ef5443e2cb4869bda3fcaf2381b5323c001` |
| [`nusadialek-qwen3-4b-v1-lora-f16.gguf`](https://huggingface.co/ridloabelian/nusadialek-qwen3-4b-gguf/blob/main/nusadialek-qwen3-4b-v1-lora-f16.gguf) | `132,156,096` B | `967ab4b1055c68568a29179f1a08ad06049535f3fd7c3b5fc4ca3e4a912b803c` |
| [`Modelfile`](https://huggingface.co/ridloabelian/nusadialek-qwen3-4b-gguf/blob/main/Modelfile) | — | `0826fff3e438d41b4120dfec06e39d62bd8ca9b0dd048074640d5dc25a95cc3c` |
| [`adapter_model.safetensors`](https://huggingface.co/ridloabelian/nusadialek-qwen3-4b-lora/blob/main/adapter_model.safetensors) | — | `acadf26961910fe79e23a62284c18a2fc0fc7a4a2f9bb36f6846e647038ae14c` |

---

## Pengujian Lokal

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

---

## Struktur Repositori

- `src/nusadialek/` — `dialects.py`, `register_engine.py`, `task_generators.py`, `corpus_builder.py`, `metrics.py`, `rag_bridge.py`
- `scripts/build_dataset.py` — Generator & auditor kebocoran `NusaDialek-Bench` (`train=3,224`, `val=320`, `test=400`)
- `scripts/publish_dataset.py` & `scripts/publish_hub.py` — Publikasi HF Dataset & HF Space (`ridloabelian/nusadialek-playground`)
- `colab_jobs/phase1_nusadialek_qwen3_4b.py` — Pipeline training `bf16` LoRA, evaluasi unseen `n=400`, dan ekspor GGUF `b13097`
- `artifacts/` — Hasil audit dataset, `eval_metrics.json`, `run_summary.json`, `training_history.json`, `showcase_samples.json`, dan checksum `.sha256`
- `deploy/Modelfile.nusadialek` — Modelfile Ollama Qwen3 ChatML
- `space_playground/` — UI interaktif HF Space (`ridloabelian/nusadialek-playground`)
- `tests/` — Suite unit & integration test

---

## Tautan Ekosistem

- **HF Dataset:** https://huggingface.co/datasets/ridloabelian/nusadialek-bench
- **HF LoRA Adapter:** https://huggingface.co/ridloabelian/nusadialek-qwen3-4b-lora
- **HF GGUF (Standalone Q4_K_M + LoRA F16):** https://huggingface.co/ridloabelian/nusadialek-qwen3-4b-gguf
- **HF Playground Space:** https://huggingface.co/spaces/ridloabelian/nusadialek-playground
- **GitHub Repository:** https://github.com/ridloabelian/nusadialek
- **NusaStack Unified Pipeline (`nusastack>=2.1.0`):** https://github.com/ridloabelian/nusastack · [Starter Kit](https://github.com/ridloabelian/nusastack-starter-kit)

### Pengujian Lokal

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m compileall -q src scripts tests
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m pytest -v
```

---

## Lisensi

**Apache-2.0** (korpus paralel hulu berlisensi permisif `CC-BY-4.0`, `CC-BY-SA-4.0`, dan `Apache-2.0`).
