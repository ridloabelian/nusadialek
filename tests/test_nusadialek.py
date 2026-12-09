"""Unit and integration tests for NusaDialek-4B v1.0 (zero external network dependencies)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from nusadialek.corpus_builder import audit_dataset
from nusadialek.dialects import (
    ABSTENTION_MARKER,
    BASE_MODEL_ID,
    JSON_SCHEMA_KEYS,
    SOURCE_LICENSES,
    VARIETIES,
    VARIETY_ORDER,
)
from nusadialek.metrics import (
    aggregate_eval_results,
    chrf_pp,
    score_codeswitch_json,
    score_grounded_qa,
    score_register_conversion,
    score_translation,
)
from nusadialek.rag_bridge import build_nusastack_rag_query, format_grounded_qa_messages, run_with_nusastack
from nusadialek.register_engine import (
    generate_register_pairs,
    parse_indonesian_idr,
    transform_jawa_sentence,
)
from nusadialek.task_generators import generate_codeswitch_items, generate_grounded_qa_items

ROOT = Path(__file__).resolve().parents[1]


class TestNusaDialekCore(unittest.TestCase):
    def test_eight_varieties_and_permissive_licenses(self) -> None:
        self.assertEqual(len(VARIETY_ORDER), 8)
        self.assertEqual(BASE_MODEL_ID, "Qwen/Qwen3-4B-Instruct-2507")
        for var in VARIETY_ORDER:
            spec = VARIETIES[var]
            self.assertTrue(len(spec.honorifics) >= 5)
            self.assertTrue(len(spec.corpus_sources) >= 1)
        for src, meta in SOURCE_LICENSES.items():
            self.assertIn(meta["license"], {"CC-BY-4.0", "CC-BY-SA-4.0", "Apache-2.0", "MIT"}, msg=src)

    def test_idr_parser(self) -> None:
        self.assertEqual(parse_indonesian_idr("15jt"), 15_000_000)
        self.assertEqual(parse_indonesian_idr("1,75jt"), 1_750_000)
        self.assertEqual(parse_indonesian_idr("250rb"), 250_000)
        self.assertEqual(parse_indonesian_idr("Rp1.250.000,-"), 1_250_000)
        self.assertEqual(parse_indonesian_idr("375k"), 375_000)

    def test_jawa_krama_inggil_and_sunda_lemes_sociolinguistic_accuracy(self) -> None:
        # Krama Inggil for honored addressee vs Krama Andhap/Madya for self
        honored = transform_jawa_sentence("Kowe wis mangan lan lunga menyang pasar?", "krama_inggil", "honor")
        self.assertIn("Panjenengan", honored)
        self.assertIn("dhahar", honored)
        self.assertIn("tindak", honored)

        self_sent = transform_jawa_sentence("Aku wis mangan lan lunga menyang pasar", "krama_inggil", "self")
        self.assertIn("Kula", self_sent)
        self.assertIn("nedha", self_sent)
        self.assertIn("kesah", self_sent)

        # Register scoring passes clean target & rejects low-register leakage
        for var in VARIETY_ORDER:
            pairs = generate_register_pairs("test", var, 8)
            self.assertEqual(len(pairs), 8)
            for p in pairs:
                res = score_register_conversion(p.target_text, p.target_text, var, p.target_register)
                self.assertEqual(res["register_acc"], 1.0, msg=f"Failed self-score for {var} {p.target_register}: {res}")
                bad = score_register_conversion(p.source_text, p.target_text, var, p.target_register)
                self.assertEqual(bad["register_acc"], 0.0, msg=f"Leaked source accepted for {var} {p.target_register}")

    def test_disjoint_register_codeswitch_and_qa_generators(self) -> None:
        for var in VARIETY_ORDER:
            # Verify zero cross-split overlap across generated register, codeswitch, and QA texts
            reg_train = {p.source_text for p in generate_register_pairs("train", var, 40)}
            reg_val = {p.source_text for p in generate_register_pairs("validation", var, 8)}
            reg_test = {p.source_text for p in generate_register_pairs("test", var, 8)}
            self.assertEqual(len(reg_train & reg_test), 0)
            self.assertEqual(len(reg_train & reg_val), 0)
            self.assertEqual(len(reg_val & reg_test), 0)

            cs_train = generate_codeswitch_items("train", var, 30)
            cs_test = generate_codeswitch_items("test", var, 12)
            self.assertEqual(len({x.raw_message for x in cs_train} & {x.raw_message for x in cs_test}), 0)
            for item in cs_test:
                self.assertEqual(tuple(item.expected_json.keys()), JSON_SCHEMA_KEYS)
                sc = score_codeswitch_json(json.dumps(item.expected_json), item.expected_json)
                self.assertEqual(sc["codeswitch_pass"], 1.0)

            qa_train = generate_grounded_qa_items("train", var, 40)
            qa_test = generate_grounded_qa_items("test", var, 10)
            self.assertEqual(len({x.context for x in qa_train} & {x.context for x in qa_test}), 0)
            for q in qa_test:
                sc = score_grounded_qa(q.answer, q.answer, q.expect_abstain, q.required_facts, q.context)
                self.assertEqual(sc["qa_pass"], 1.0, msg=f"QA score failed: {q} -> {sc}")
                if q.expect_abstain:
                    # Hallucinating a number must fail strict abstention
                    hallu = score_grounded_qa(
                        f"{ABSTENTION_MARKER} Biayanya sekitar Rp999.000.",
                        q.answer,
                        True,
                        [],
                        q.context,
                    )
                    self.assertEqual(hallu["qa_pass"], 0.0)

    def test_metrics_and_rag_bridge(self) -> None:
        t_res = score_translation("Kula badhe tindak dhateng peken.", "Kula badhe tindak dhateng peken.")
        self.assertEqual(t_res["chrf_pp"], 100.0)
        self.assertEqual(t_res["token_f1"], 1.0)

        sample_json = {
            "normalized_id": "Saya ingin menanyakan syarat pengajuan KUR Rp15.000.000 di Malang.",
            "dialect": "jawa",
            "register": "krama_inggil",
            "intent": "umkm_financing_kur",
            "entities": {
                "items": ["kopi liberika jambi"],
                "quantity": None,
                "amount_idr": 15_000_000,
                "location": "Malang",
                "payment_method": None,
                "service_or_doc": "KUR UMKM",
            },
        }
        rag_out = run_with_nusastack(
            sample_json,
            corpus=[
                "Program KUR Mikro Malang menawarkan bunga 6% per tahun dengan plafon Rp50.000.000.",
                "Jadwal pasar malam berlangsung setiap hari Sabtu.",
            ],
        )
        self.assertEqual(rag_out["rag_request"]["intent_filter"], "umkm_financing_kur")
        self.assertEqual(len(rag_out["hits"]), 2)
        msgs = format_grounded_qa_messages("Pinten bungane KUR?", "jawa", [rag_out["hits"][0]["text"]])
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("Konteks Referensi:", msgs[1]["content"])

        req = build_nusastack_rag_query(json.dumps(sample_json))
        self.assertEqual(req["source_dialect"], "jawa")

        agg = aggregate_eval_results(
            [
                {"task": "translation", "variety": "jawa", "scores": t_res},
                {"task": "codeswitch_json", "variety": "jawa", "scores": score_codeswitch_json(json.dumps(sample_json), sample_json)},
            ]
        )
        self.assertEqual(agg["total_items"], 2)
        self.assertEqual(agg["translation"]["chrf_pp"], 100.0)
        self.assertEqual(agg["codeswitch_json"]["strict_pass_rate"], 1.0)

    def test_audit_rejects_cross_split_leakage(self) -> None:
        base_msg = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Terjemahkan: Halo dunia empat kata"},
            {"role": "assistant", "content": "Sugeng enjang sedaya tiyang"},
        ]
        # Build minimal dummy splits that intentionally leak a group_id and verify audit_dataset catches it
        row = {
            "id": "x1",
            "split": "train",
            "variety": "jawa",
            "task": "translation",
            "direction": "id_to_daerah",
            "source_register": "natural",
            "target_register": "natural",
            "corpus_source": "test",
            "group_id": "leaked_group_1",
            "source_text": "Halo dunia empat kata",
            "context": "",
            "expect_abstain": False,
            "required_facts": [],
            "expected_json": "",
            "messages": base_msg,
        }
        row_t = dict(row, id="x2", split="test")
        with self.assertRaises(AssertionError):
            audit_dataset({"train": [row], "validation": [], "test": [row_t]})

    def test_deploy_modelfile_and_artifacts_schema(self) -> None:
        modelfile = ROOT / "deploy" / "Modelfile.nusadialek"
        self.assertTrue(modelfile.is_file())
        content = modelfile.read_text(encoding="utf-8")
        self.assertIn("ridloabelian/nusadialek-qwen3-4b-gguf:Q4_K_M", content)

        audit_file = ROOT / "artifacts" / "dataset_audit.json"
        if audit_file.is_file():
            audit = json.loads(audit_file.read_text(encoding="utf-8"))
            self.assertGreaterEqual(audit["counts"]["train"], 2000)
            self.assertGreaterEqual(audit["counts"]["validation"], 200)
            self.assertEqual(audit["counts"]["test"], 400)
            self.assertEqual(audit["cross_split_text_overlap"], 0)
            self.assertEqual(audit["cross_split_group_overlap"], 0)
            self.assertEqual(audit["cross_split_context_overlap"], 0)


if __name__ == "__main__":
    unittest.main()
