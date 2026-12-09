"""Canonical metadata, licensing provenance, and prompts for 8 Nusantara varieties."""

from __future__ import annotations

from dataclasses import dataclass

BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
DATASET_REPO_ID = "ridloabelian/nusadialek-bench"
LORA_REPO_ID = "ridloabelian/nusadialek-qwen3-4b-lora"
GGUF_REPO_ID = "ridloabelian/nusadialek-qwen3-4b-gguf"
SPACE_REPO_ID = "ridloabelian/nusadialek-playground"

TASK_TYPES: tuple[str, ...] = (
    "translation",
    "register_conversion",
    "codeswitch_json",
    "grounded_qa",
)

UMKM_INTENTS: tuple[str, ...] = (
    "umkm_order_pricing",
    "umkm_payment_confirmation",
    "umkm_financing_kur",
    "public_service_licensing",
    "logistics_delivery_status",
    "citizen_complaint_feedback",
)

VALID_REGISTERS: tuple[str, ...] = (
    "ngoko",
    "krama_inggil",
    "loma",
    "lemes",
    "casual",
    "polite",
    "code_switch",
)

JSON_SCHEMA_KEYS: tuple[str, ...] = (
    "normalized_id",
    "dialect",
    "register",
    "intent",
    "entities",
)

ABSTENTION_MARKER = "Informasi tersebut tidak tercantum dalam konteks yang diberikan."

SYSTEM_PROMPT = (
    "Anda adalah NusaDialek-4B v1.0, model bahasa AI ahli linguistik Nusantara untuk "
    "8 varietas bahasa daerah Indonesia (Jawa, Sunda, Minangkabau, Bali, Batak Toba, "
    "Bugis/Makassar, Banjar, dan Betawi/Code-Switching). Patuhi instruksi tugas secara presisi:\n"
    "- Untuk terjemahan dan konversi laras bahasa (register), berikan HANYA teks hasil tanpa penjelasan tambahan.\n"
    "- Untuk normalisasi pesan campur-kode ke JSON, keluarkan HANYA JSON valid sesuai skema "
    '{"normalized_id", "dialect", "register", "intent", "entities"}.\n'
    "- Untuk tanya-jawab berbasis konteks, jawab hanya berdasarkan fakta pada konteks dalam bahasa yang diminta; "
    "jika informasi tidak ada di konteks, nyatakan penolakan secara tegas tanpa mengarang."
)


@dataclass(frozen=True)
class VarietySpec:
    code: str
    display_name: str
    iso_codes: tuple[str, ...]
    registers: tuple[str, str]
    casual_label: str
    polite_label: str
    honorifics: tuple[str, ...]
    corpus_sources: tuple[str, ...]
    description: str


VARIETIES: dict[str, VarietySpec] = {
    "jawa": VarietySpec(
        code="jawa",
        display_name="Jawa (Ngoko & Krama Inggil)",
        iso_codes=("jav", "jv"),
        registers=("ngoko", "krama_inggil"),
        casual_label="Ngoko",
        polite_label="Krama Inggil",
        honorifics=("panjenengan", "dalem", "kula", "dhahar", "sare", "tindak", "rawuh", "ngendika", "mundhut", "paring"),
        corpus_sources=("indonlp/NusaX-MT", "Muennighoff/flores200", "indonlp/nusatranslation_mt", "google/fleurs"),
        description="Bahasa Jawa dengan undha-usuk Ngoko, Krama Madya/Andhap, dan Krama Inggil.",
    ),
    "sunda": VarietySpec(
        code="sunda",
        display_name="Sunda (Loma & Lemes)",
        iso_codes=("sun", "su"),
        registers=("loma", "lemes"),
        casual_label="Loma",
        polite_label="Lemes",
        honorifics=("abdi", "simkuring", "salira", "tuang", "kulem", "angkat", "sumping", "sasauran", "ngagaleuh", "maparin"),
        corpus_sources=("indonlp/NusaX-MT", "Muennighoff/flores200", "indonlp/nusatranslation_mt"),
        description="Bahasa Sunda dengan tatakrama basa Loma, Lemes keur Sorangan, dan Lemes keur Batur.",
    ),
    "minang": VarietySpec(
        code="minang",
        display_name="Minangkabau",
        iso_codes=("min",),
        registers=("casual", "polite"),
        casual_label="Kato Sama Gadang (Kasual)",
        polite_label="Kato Mandaki (Sopan)",
        honorifics=("ambo", "sanak", "uda", "uni", "mamak", "inio", "tarimo kasih"),
        corpus_sources=("indonlp/NusaX-MT", "Muennighoff/flores200", "indonlp/nusatranslation_mt"),
        description="Bahasa Minangkabau dengan laras Kato Nan Ampek (Kato Sama Gadang dan Kato Mandaki).",
    ),
    "bali": VarietySpec(
        code="bali",
        display_name="Bali",
        iso_codes=("ban",),
        registers=("casual", "polite"),
        casual_label="Basa Ketah/Andap",
        polite_label="Basa Alus",
        honorifics=("tiang", "ratu", "ida", "jerone", "nunas", "ngajeng", "mantuk", "matur suksma"),
        corpus_sources=("indonlp/NusaX-MT", "Muennighoff/flores200"),
        description="Bahasa Bali dengan tingkatan Sor-Singgih Basa (Basa Ketah/Andap dan Basa Alus).",
    ),
    "batak_toba": VarietySpec(
        code="batak_toba",
        display_name="Batak Toba",
        iso_codes=("bbc", "btk"),
        registers=("casual", "polite"),
        casual_label="Hata Biasa",
        polite_label="Hata Hormat (Santabi)",
        honorifics=("hamu", "santabi", "amang", "inang", "tulang", "nantulang", "mauliate godang"),
        corpus_sources=("indonlp/NusaX-MT", "indonlp/nusatranslation_mt"),
        description="Bahasa Batak Toba dengan sapaan kekerabatan Dalihan Na Tolu dan ungkapan hormat santabi.",
    ),
    "bugis_makassar": VarietySpec(
        code="bugis_makassar",
        display_name="Bugis/Makassar",
        iso_codes=("bug", "mak"),
        registers=("casual", "polite"),
        casual_label="Biasa",
        polite_label="Sopan (Tabe')",
        honorifics=("tabe'", "iye'", "ki'", "ri idi'", "daeng", "puang", "tarima kasi"),
        corpus_sources=("indonlp/NusaX-MT", "Muennighoff/flores200", "indonlp/nusatranslation_mt"),
        description="Rumpun Bugis dan Makassar dengan partikel hormat tabe', iye', dan klitika -ki'.",
    ),
    "banjar": VarietySpec(
        code="banjar",
        display_name="Banjar",
        iso_codes=("bjn",),
        registers=("casual", "polite"),
        casual_label="Banjar Kasual (Aku/Ikam)",
        polite_label="Banjar Halus (Ulun/Pian)",
        honorifics=("ulun", "pian", "sampiyan", "julak", "acil", "tarima kasih banyak"),
        corpus_sources=("indonlp/NusaX-MT", "Muennighoff/flores200"),
        description="Bahasa Banjar Hulu/Kuala dengan pronomina hormat ulun (saya) dan pian/sampiyan (Anda).",
    ),
    "betawi_cs": VarietySpec(
        code="betawi_cs",
        display_name="Betawi & Urban Nusantara Code-Switching",
        iso_codes=("bew",),
        registers=("code_switch", "polite"),
        casual_label="Betawi & Urban Campur-Kode",
        polite_label="Indonesia Baku Santun",
        honorifics=("abang", "mpok", "bapak", "ibu", "mohon", "terima kasih"),
        corpus_sources=("indonlp/nusatranslation_mt",),
        description="Dialek Betawi dan ragam campur-kode urban Nusantara untuk komunikasi warga dan UMKM.",
    ),
}

VARIETY_ORDER: tuple[str, ...] = tuple(VARIETIES.keys())

SOURCE_LICENSES: dict[str, dict[str, str]] = {
    "indonlp/NusaX-MT": {
        "license": "CC-BY-SA-4.0",
        "repo_license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/indonlp/NusaX-MT",
    },
    "Muennighoff/flores200": {
        "license": "CC-BY-SA-4.0",
        "repo_license": "CC-BY-SA-4.0",
        "url": "https://huggingface.co/datasets/Muennighoff/flores200",
    },
    "indonlp/nusatranslation_mt": {
        "license": "Apache-2.0",
        "repo_license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/indonlp/nusatranslation_mt",
    },
    "google/fleurs": {
        "license": "CC-BY-4.0",
        "repo_license": "CC-BY-4.0",
        "url": "https://huggingface.co/datasets/google/fleurs",
    },
}
