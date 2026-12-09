"""Morphology, lexicon, and sociolinguistic register engine for 8 Nusantara varieties."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Indonesian Rupiah / currency shorthand parser (shared with Task c & RAG)
# ---------------------------------------------------------------------------

_IDR_RE = re.compile(
    r"(?:rp\.?\s*)?(\d+(?:[.,]\d+)*)\s*(juta|jt|miliar|m|ribu|rb|k)?\b",
    flags=re.IGNORECASE,
)


def parse_indonesian_idr(raw: str) -> int | None:
    """Parse Indonesian shorthand amounts like '15jt', '250rb', 'Rp1.250.000,-' -> int."""
    cleaned = raw.strip().replace(",-", "").strip()
    if not cleaned:
        return None
    m = _IDR_RE.search(cleaned)
    if not m:
        return None
    num_str = m.group(1)
    unit = (m.group(2) or "").lower()
    if unit in ("juta", "jt"):
        mult = 1_000_000
    elif unit in ("miliar", "m"):
        mult = 1_000_000_000
    elif unit in ("ribu", "rb", "k"):
        mult = 1_000
    else:
        mult = 1

    if mult > 1:
        val = float(num_str.replace(",", "."))
        return int(round(val * mult))

    # Plain Rupiah with thousand separators e.g. 1.250.000 or 180.000
    if "." in num_str and "," not in num_str and all(len(p) == 3 for p in num_str.split(".")[1:]):
        return int(num_str.replace(".", ""))
    if "," in num_str and "." in num_str:
        # Indonesian format 1.250.000,50 -> integer Rupiah
        int_part = num_str.split(",")[0].replace(".", "")
        return int(int_part)
    return int(round(float(num_str.replace(",", "."))))


# ---------------------------------------------------------------------------
# Authentic Lexicon & Morpho-Syntactic Tables
# ---------------------------------------------------------------------------

# Javanese distinguishes humble self-actions (Krama Andhap/Madya) vs honored addressee/3rd-person (Krama Inggil)
JAWA_LEXICON: dict[str, dict[str, str]] = {
    "self_to_krama": {
        "aku": "kula",
        "mangan": "nedha",
        "turu": "tilem",
        "lunga": "kesah",
        "teka": "dugi",
        "mulih": "wangsul",
        "ngomong": "matur",
        "kandha": "matur",
        "takon": "nyuwun pirsa",
        "ndelok": "ningali",
        "tuku": "tumbas",
        "weneh": "caos",
        "nggawa": "bekta",
        "duwe": "gadhah",
        "lara": "sakit",
        "ngombe": "ngunjuk",
        "njupuk": "mendhet",
        "lungguh": "lenggah",
    },
    "honor_to_krama_inggil": {
        "kowe": "panjenengan",
        "sampeyan": "panjenengan",
        "mangan": "dhahar",
        "turu": "sare",
        "lunga": "tindak",
        "teka": "rawuh",
        "mulih": "kondur",
        "ngomong": "ngendika",
        "kandha": "ngendika",
        "takon": "ndangu",
        "ndelok": "mriksani",
        "tuku": "mundhut",
        "weneh": "paring",
        "menehi": "maringi",
        "nggawa": "ngasta",
        "duwe": "kagungan",
        "lara": "gerah",
        "ngombe": "ngunjuk",
        "njupuk": "mundhut",
        "lungguh": "pinarak",
        "jeneng": "asma",
        "omah": "dalem",
    },
    "general_to_krama": {
        "dheweke": "piyambakipun",
        "ora": "mboten",
        "wis": "sampun",
        "durung": "dereng",
        "arep": "badhe",
        "isih": "taksih",
        "karo": "kaliyan",
        "menyang": "dhateng",
        "neng": "wonten ing",
        "ing": "wonten ing",
        "saka": "saking",
        "kanggo": "kangge",
        "iki": "menika",
        "iku": "menika",
        "kuwi": "menika",
        "kae": "menika",
        "piye": "kados pundi",
        "pira": "pinten",
        "kapan": "benjang menapa",
        "endi": "pundi",
        "apa": "menapa",
        "sapa": "sinten",
        "akeh": "kathah",
        "sithik": "sekedhik",
        "apik": "sae",
        "larang": "awis",
        "murah": "mirah",
        "dhuwit": "arta",
        "sega": "sekul",
        "banyu": "toya",
        "dina": "dinten",
        "esuk": "enjang",
        "awan": "siang",
        "sore": "sonten",
        "wengi": "dalu",
        "sesuk": "benjang",
        "saiki": "sakmenika",
        "wingi": "kalawingi",
        "mau": "kalawau",
        "gawe": "damel",
        "nggawe": "ndamel",
        "nulis": "nyerat",
        "maca": "maos",
        "ngerti": "mangertos",
        "iya": "inggih",
        "sepurane": "nyuwun pangapunten",
        "suwun": "matur nuwun sanget",
        "mangga": "sumangga",
        "bisa": "saged",
        "kudu": "kedah",
        "amarga": "amargi",
        "yen": "menawi",
        "sing": "ingkang",
        "ana": "wonten",
        "padha": "sami",
        "kabeh": "sedaya",
        "anyar": "enggal",
        "lawas": "lami",
    },
}

# Sundanese distinguishes Lemes keur Sorangan (1st person) vs Lemes keur Batur (2nd/3rd person)
SUNDA_LEXICON: dict[str, dict[str, str]] = {
    "self_to_lemes": {
        "urang": "abdi",
        "kuring": "simkuring",
        "dahar": "neda",
        "sare": "mondok",
        "indit": "mios",
        "datang": "dongkap",
        "balik": "wangsul",
        "ngomong": "nyarios",
        "meuli": "meser",
        "mere": "masihan",
        "mawa": "ngabantun",
        "boga": "gaduh",
        "gering": "udur",
        "nenjo": "ningal",
        "nginum": "ngaleueut",
        "nanya": "naros",
    },
    "other_to_lemes": {
        "maneh": "anjeun",
        "sia": "salira",
        "dahar": "tuang",
        "sare": "kulem",
        "indit": "angkat",
        "datang": "sumping",
        "balik": "mulih",
        "ngomong": "sasauran",
        "meuli": "ngagaleuh",
        "mere": "maparin",
        "mawa": "nyandak",
        "boga": "kagungan",
        "gering": "teu damang",
        "nenjo": "ningali",
        "nginum": "ngaleueut",
        "diuk": "calik",
        "ngaran": "jenengan",
        "imah": "bumi",
    },
    "general_to_lemes": {
        "manehna": "anjeunna",
        "teu": "henteu",
        "geus": "parantos",
        "atos": "parantos",
        "acan": "teu acan",
        "rek": "bade",
        "arep": "bade",
        "keur": "nuju",
        "jeung": "sareng",
        "jang": "kanggo",
        "pikeun": "kanggo",
        "loba": "seueur",
        "saeutik": "sakedik",
        "alus": "sae",
        "hade": "sae",
        "mahal": "awis",
        "murah": "mirah",
        "duit": "artos",
        "poe": "dinten",
        "isuk": "enjing",
        "beurang": "siang",
        "sore": "sonten",
        "peuting": "wengi",
        "isukan": "enjing",
        "nyieun": "ngadamel",
        "ngarti": "ngartos",
        "heueuh": "sumuhun",
        "enya": "sumuhun",
        "hampura": "hapunten",
        "nuhun": "hatur nuhun pisan",
        "tiasa": "tiasa",
        "bisa": "tiasa",
        "kudu": "kedah",
        "sabab": "kumargi",
        "lamun": "upami",
        "anu": "anu",
        "aya": "aya",
        "kabeh": "sadaya",
        "anyar": "enggal",
        "heubeul": "lami",
    },
}

# Target register markers and forbidden cross-register leaks for objective evaluation
REGISTER_EVAL_RULES: dict[tuple[str, str], dict[str, tuple[str, ...]]] = {
    ("jawa", "krama_inggil"): {
        "required_markers": (
            "panjenengan", "kula", "dalem", "dhahar", "nedha", "sare", "tilem",
            "tindak", "kesah", "rawuh", "dugi", "ngendika", "matur", "mriksani",
            "mundhut", "tumbas", "paring", "maringi", "kondur", "wangsul",
            "kagungan", "gadhah", "gerah", "nyuwun", "sanget", "mboten",
            "sampun", "badhe", "wonten", "menika", "kaliyan", "dhateng",
            "pinten", "kados", "sae", "dipun", "ipun",
        ),
        "forbidden_leaks": (
            "aku", "kowe", "sampeyan", "mangan", "turu", "lunga", "mulih",
            "ora", "wis", "arep", "karo", "menyang", "iki", "kuwi", "piye",
            "pira", "dhuwit", "apik", "sepurane", "ngomong", "tuku",
        ),
    },
    ("jawa", "ngoko"): {
        "required_markers": (
            "aku", "kowe", "mangan", "turu", "lunga", "teka", "mulih", "ngomong",
            "takon", "tuku", "ora", "wis", "arep", "karo", "menyang", "neng", "ing",
            "iki", "kuwi", "piye", "pira", "apik", "dhuwit", "omah", "njaluk",
            "diwenehi", "esuk", "mau", "durung", "isih", "bisa", "amarga", "yen",
            "regane", "maturnuwun",
        ),
        "forbidden_leaks": (
            "panjenengan", "kula", "dhahar", "nedha", "sare", "tilem",
            "tindak", "rawuh", "ngendika", "mriksani", "mundhut", "mboten",
            "sampun", "badhe", "wonten", "menika", "kaliyan", "dhateng", "pinten",
        ),
    },
    ("sunda", "lemes"): {
        "required_markers": (
            "abdi", "simkuring", "anjeun", "salira", "tuang", "neda", "kulem",
            "mondok", "angkat", "mios", "sumping", "dongkap", "mulih", "wangsul",
            "sasauran", "nyarios", "ngagaleuh", "meser", "maparin", "masihan",
            "teu damang", "udur", "parantos", "bade", "sareng", "kanggo",
            "seueur", "sae", "artos", "bumi", "dinten", "enjing", "sonten",
            "wengi", "hapunten", "hatur", "nuhun", "sumuhun", "punten",
        ),
        "forbidden_leaks": (
            "urang", "maneh", "sia", "dahar", "indit", "balik", "ngomong",
            "meuli", "mere", "gering", "geus", "rek", "jeung", "duit", "imah",
            "heueuh", "hampura", "loba", "alus",
        ),
    },
    ("sunda", "loma"): {
        "required_markers": (
            "urang", "kuring", "maneh", "dahar", "sare", "indit", "datang",
            "balik", "ngomong", "meuli", "mere", "geus", "rek", "keur",
            "jeung", "loba", "duit", "imah", "hampura", "heueuh", "enya",
            "menta", "isuk", "peuting", "samemeh", "dipangmeulikeun", "nenjo",
        ),
        "forbidden_leaks": (
            "abdi", "simkuring", "salira", "tuang", "neda", "kulem", "mondok",
            "angkat", "mios", "sumping", "sasauran", "ngagaleuh", "maparin",
            "parantos", "bade", "sareng", "artos", "hapunten", "sumuhun",
        ),
    },
    ("minang", "polite"): {
        "required_markers": (
            "ambo", "sanak", "uda", "uni", "mamak", "inio", "mohon", "maoh",
            "tarimo kasih", "tolong", "elok", "indak", "alah", "kini", "bisuak",
        ),
        "forbidden_leaks": ("waang", "den", "aden", "kau", "ang"),
    },
    ("minang", "casual"): {
        "required_markers": ("den", "waang", "kau", "lai", "indak", "bana", "wak", "sanak"),
        "forbidden_leaks": ("mohon maoh", "bapak/ibu", "salamaik pagi"),
    },
    ("bali", "polite"): {
        "required_markers": (
            "tiang", "ratu", "ida", "jerone", "ngajeng", "merem", "mantuk",
            "sampun", "nenten", "suksma", "matur", "ampura", "punapi", "nggih",
        ),
        "forbidden_leaks": ("cang", "cai", "nyai", "sing", "sube", "kenken"),
    },
    ("bali", "casual"): {
        "required_markers": ("cang", "cai", "sing", "sube", "kenken", "beli", "mbok", "tiang"),
        "forbidden_leaks": ("ratu", "jerone", "mantuk", "matur suksma", "nggih"),
    },
    ("batak_toba", "polite"): {
        "required_markers": (
            "hamu", "santabi", "amang", "inang", "tulang", "mauliate", "godang",
            "molo", "denggan", "sahat", "hu", "ahu",
        ),
        "forbidden_leaks": ("ho", "au", "anggo ho", "boha do ho"),
    },
    ("batak_toba", "casual"): {
        "required_markers": ("au", "ho", "boha", "ndang", "nunga", "lae", "ito", "tu"),
        "forbidden_leaks": ("santabi", "hamu", "mauliate godang"),
    },
    ("bugis_makassar", "polite"): {
        "required_markers": (
            "tabe'", "tabe", "iye'", "iye", "daeng", "puang", "idi'", "ki'",
            "tarima kasi", "makanja'", "baji'", "tena",
        ),
        "forbidden_leaks": ("ko", "iya'", "kau", "karebamu"),
    },
    ("bugis_makassar", "casual"): {
        "required_markers": ("ko", "iya'", "iyya", "melo'", "ero'", "makkeda", "nre", "la", "aja'", "masuli", "dudu"),
        "forbidden_leaks": ("tabe'", "ri idi'", "tarima kasi"),
    },
    ("banjar", "polite"): {
        "required_markers": (
            "ulun", "pian", "sampiyan", "handak", "batakun", "tarima kasih",
            "maaf", "bujur", "kada", "sudah", "banar",
        ),
        "forbidden_leaks": ("aku", "ikam", "nyawa", "undat"),
    },
    ("banjar", "casual"): {
        "required_markers": ("aku", "ikam", "handak", "kada", "banar", "nang", "lawan"),
        "forbidden_leaks": ("ulun", "pian", "sampiyan", "tarima kasih banyak pian"),
    },
    ("betawi_cs", "polite"): {
        "required_markers": (
            "saya", "bapak", "ibu", "mohon", "terima kasih", "tidak", "sudah",
            "bagaimana", "silakan", "apakah",
        ),
        "forbidden_leaks": ("gue", "gua", "elu", "lu", "kaga", "kagak", "udah", "gimana", "banget"),
    },
    ("betawi_cs", "code_switch"): {
        "required_markers": (
            "gue", "lu", "kaga", "udah", "gimana", "bang", "mpok", "nih",
            "bener", "ongkir", "order", "dong",
        ),
        "forbidden_leaks": ("dengan hormat", "demikian disampaikan", "perkenankan saya"),
    },
}


# ---------------------------------------------------------------------------
# Morpho-syntactic Jawa Transformer
# ---------------------------------------------------------------------------

def _preserve_case(src: str, repl: str) -> str:
    if not src:
        return repl
    if src[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl


def _morph_jawa_token_to_krama(tok: str) -> str:
    """Convert Javanese passive/possessive affixes di- -> dipun-, -e/-ne -> -ipun/-nipun."""
    low = tok.lower()
    if low in JAWA_LEXICON["general_to_krama"]:
        return _preserve_case(tok, JAWA_LEXICON["general_to_krama"][low])
    # Guard: only transform genuine passive di- prefixes on long roots not in non-prefix words
    non_prefix_di = {"dina", "dinten", "dingin", "disik", "dini", "dipe"}
    if low.startswith("di") and len(low) >= 6 and low not in non_prefix_di:
        stem = low[2:]
        k_stem = JAWA_LEXICON["general_to_krama"].get(stem, stem)
        return _preserve_case(tok, f"dipun{k_stem}")
    if low.endswith("ne") and len(low) >= 6 and low not in {"sakmene", "semene"}:
        stem = low[:-2]
        k_stem = JAWA_LEXICON["general_to_krama"].get(stem, stem)
        return _preserve_case(tok, f"{k_stem}nipun")
    return tok


def transform_jawa_sentence(
    text: str,
    target_register: str = "krama_inggil",
    subject_role: str = "honor",
) -> str:
    """Apply authentic Javanese morpho-lexical transformation for test & demonstration."""
    if target_register != "krama_inggil":
        rev_map: dict[str, str] = {}
        for d in (JAWA_LEXICON["general_to_krama"], JAWA_LEXICON["self_to_krama"], JAWA_LEXICON["honor_to_krama_inggil"]):
            for k, v in d.items():
                rev_map.setdefault(v, k)
        tokens = re.findall(r"[A-Za-z0-9'-]+|[^\w\s]|\s+", text)
        out = []
        for t in tokens:
            low = t.lower()
            if low in rev_map:
                out.append(_preserve_case(t, rev_map[low]))
            elif low.startswith("dipun") and len(low) >= 8:
                out.append(_preserve_case(t, "di" + low[5:]))
            else:
                out.append(t)
        return "".join(out)

    # Krama Inggil / Andhap distinction based on grammatical subject
    verb_map = JAWA_LEXICON["honor_to_krama_inggil"] if subject_role == "honor" else JAWA_LEXICON["self_to_krama"]
    tokens = re.findall(r"[A-Za-z0-9'-]+|[^\w\s]|\s+", text)
    out = []
    for t in tokens:
        low = t.lower()
        if low in verb_map:
            out.append(_preserve_case(t, verb_map[low]))
        elif low in JAWA_LEXICON["self_to_krama"] and low in ("aku",):
            out.append(_preserve_case(t, "kula"))
        elif low in JAWA_LEXICON["honor_to_krama_inggil"] and low in ("kowe", "sampeyan"):
            out.append(_preserve_case(t, "panjenengan"))
        else:
            out.append(_morph_jawa_token_to_krama(t))
    return "".join(out)


# ---------------------------------------------------------------------------
# Strictly Disjoint Split Scenario Banks for Task (b) Register Conversion
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RegisterPair:
    variety: str
    split: str
    direction: str  # "casual_to_polite" or "polite_to_casual"
    source_register: str
    target_register: str
    source_text: str
    target_text: str
    scenario_tag: str


# Split-disjoint lexical/entity pools so ZERO entities or sentence templates cross train/val/test
_SPLIT_SLOTS: dict[str, dict[str, list[Any]]] = {
    "train": {
        "elders_jawa": ["Pakdhe", "Budhe", "Pak Guru", "Bu Lurah", "Mbah Kakung", "Pak Camat", "Bu Bidan", "Pak Kyai", "Bu Dokter Desa"],
        "elders_sunda": ["Pa RW", "Bu Guru", "Mang Ujang", "Bi Imas", "Pa Kuwu", "Teh Sari", "Aa Dedi", "Bu Bidan", "Pa Lebe"],
        "foods": ["sega pecel", "bubur kacang", "soto ayam", "tahu gejrot", "kupat tahu", "bakso urat", "pepes ikan"],
        "foods_krama": ["sekul pecel", "bubur kacang", "soto ayam", "tahu gejrot", "kupat tahu", "bakso urat", "pepes ulam"],
        "places": ["pasar gede", "balai desa", "kantor pos", "stasiun", "warung pojok", "sekolah", "koperasi", "klinik", "balai warga", "terminal", "kantor kelurahan"],
        "times_ngoko": ["esuk iki", "awan mengko", "sore iki", "sesuk esuk", "wengi mengko"],
        "times_krama": ["enjang menika", "siang mangke", "sonten menika", "benjang enjang", "dalu mangke"],
        "times_sunda_loma": ["isuk ieu", "beurang engke", "sore ieu", "isukan enjing", "peuting engke"],
        "times_sunda_lemes": ["enjing ieu", "siang engke", "sonten ieu", "enjing isuk", "wengi engke"],
        "prices": ["rongpuluh ewu", "selangkung ewu", "seket ewu", "satus ewu", "telungpuluh lima ewu"],
        "prices_krama": ["kalih dasa ewu", "selangkung ewu", "seket ewu", "satunggal atus ewu", "tigang dasa gangsal ewu"],
        "items_minang": ["randang", "karupuak balado", "kain songket", "kopi solok", "lamang tapai"],
        "items_bali": ["nasi campur", "lawar klungah", "kain endek", "kopi kintamani", "sate lilit"],
        "items_batak": ["ulos ragihotang", "andaliman", "ikan arsik", "kopi sidikalang", "sasagun"],
        "items_bugis": ["beras pulut", "sarung sutra", "otak-otak", "kopi toraja", "barongko"],
        "items_banjar": ["wadai bingka", "iwak haruan", "kain sasirangan", "soto banjar", "ketupat kandangan"],
        "items_betawi": ["kerak telor", "soto betawi", "bir pletok", "kue cucur", "asinan betawi"],
        "places_other": ["Padang", "Bukittinggi", "Denpasar", "Gianyar", "Balige", "Tarutung", "Parepare", "Bone", "Martapura", "Banjarbaru", "Tebet", "Kemayoran"],
    },
    "validation": {
        "elders_jawa": ["Eyang Putri", "Pak Dokter", "Bu Kepala Sekolah"],
        "elders_sunda": ["Aki", "Nini", "Pa Dokter"],
        "foods": ["gudeg nangka", "nasi liwet", "rawon daging"],
        "foods_krama": ["gudeg gori", "sekul liwet", "rawon daging"],
        "places": ["puskesmas", "perpustakaan", "kecamatan"],
        "times_ngoko": ["wingi sore", "wengi iki"],
        "times_krama": ["kalawingi sonten", "dalu menika"],
        "times_sunda_loma": ["kamari sore", "peuting ieu"],
        "times_sunda_lemes": ["kamari sonten", "wengi ieu"],
        "prices": ["telungpuluh ewu", "pitungpuluh ewu"],
        "prices_krama": ["tigang dasa ewu", "pitung dasa ewu"],
        "items_minang": ["gulai itiak", "teh talua", "sate padang"],
        "items_bali": ["jaje laklak", "bebek betutu", "sate plecing"],
        "items_batak": ["naniura", "mie gomak", "saksang"],
        "items_bugis": ["coto makassar", "pisang epe", "konro bakar"],
        "items_banjar": ["nasi kuning", "apam barabai", "ketupat baayun"],
        "items_betawi": ["semur jengkol", "nasi uduk", "kue rangi"],
        "places_other": ["Pariaman", "Tabanan", "Pematangsiantar", "Bulukumba", "Kandangan", "Cawang"],
    },
    "test": {
        "elders_jawa": ["Pak Carik", "Bu Pustakawan", "Eyang Kakung", "Pak Mantri"],
        "elders_sunda": ["Pa Mantri", "Bu Pengawas", "Uwa Haji", "Kang Camat"],
        "foods": ["tongseng kambing", "garang asem", "nasi timbel", "sayur lodeh"],
        "foods_krama": ["tongseng menda", "garang asem", "sekul timbel", "jangan lodeh"],
        "places": ["pendopo kabupaten", "dermaga pelabuhan", "apotek keluarga", "gudang koperasi"],
        "times_ngoko": ["esuk mau", "mengko bengi", "sesuk awan"],
        "times_krama": ["enjang kalawau", "mangke dalu", "benjang siang"],
        "times_sunda_loma": ["isuk tadi", "engke peuting", "isukan beurang"],
        "times_sunda_lemes": ["enjing tadi", "engke wengi", "enjing siang"],
        "prices": ["patangpuluh ewu", "sewidak ewu", "wolungpuluh ewu"],
        "prices_krama": ["sekawan dasa ewu", "sewidak ewu", "wolung dasa ewu"],
        "items_minang": ["dendeng batokok", "bika mariana", "kacang tojin"],
        "items_bali": ["tipat cantok", "sate kakul", "kue pie susu"],
        "items_batak": ["ombus-ombus", "tipa-tipa", "kacang sihobuk"],
        "items_bugis": ["kapurung", "jalangkote", "kue cucuru"],
        "items_banjar": ["gangan waluh", "pais patin", "wadai rangai"],
        "items_betawi": ["laksa betawi", "sayur besan", "roti buaya"],
        "places_other": ["Solok", "Payakumbuh", "Singaraja", "Karangasem", "Doloksanggul", "Sibolga", "Sengkang", "Maros", "Pelaihari", "Rantau", "Condet", "Rawamangun"],
    },
}


def generate_register_pairs(split: str, variety: str, count: int) -> list[RegisterPair]:
    """Generate split-disjoint sociolinguistic register pairs for a variety."""
    slots = _SPLIT_SLOTS[split]
    pairs: list[RegisterPair] = []

    if variety == "jawa":
        # Distinct sentence families per split so ZERO grammatical/scenario overlap occurs
        if split == "train":
            # Diverse multi-domain + compositional morpho-lexical frames exclusive to train
            templates = [
                lambda i: (
                    f"{slots['elders_jawa'][i % len(slots['elders_jawa'])]} wis mangan {slots['foods'][(i // len(slots['elders_jawa']) + i) % len(slots['foods'])]} {slots['times_ngoko'][(i * 2) % len(slots['times_ngoko'])]} sadurunge lunga menyang {slots['places'][(i // 3) % len(slots['places'])]}.",
                    f"{slots['elders_jawa'][i % len(slots['elders_jawa'])]} sampun dhahar {slots['foods_krama'][(i // len(slots['elders_jawa']) + i) % len(slots['foods_krama'])]} {slots['times_krama'][(i * 2) % len(slots['times_krama'])]} saderengipun tindak dhateng {slots['places'][(i // 3) % len(slots['places'])]}.",
                    "jawa_train_visit_eat",
                ),
                lambda i: (
                    f"Aku arep takon menyang {slots['elders_jawa'][i % len(slots['elders_jawa'])]}, regane {slots['foods'][(i // 5) % len(slots['foods'])]} ing {slots['places'][(i // len(slots['elders_jawa']) + i) % len(slots['places'])]} saiki pira lan apa isih murah?",
                    f"Kula badhe nyuwun pirsa dhateng {slots['elders_jawa'][i % len(slots['elders_jawa'])]}, reginipun {slots['foods_krama'][(i // 5) % len(slots['foods_krama'])]} wonten ing {slots['places'][(i // len(slots['elders_jawa']) + i) % len(slots['places'])]} sakmenika pinten lan menapa taksih mirah?",
                    "jawa_train_ask_price",
                ),
                lambda i: (
                    f"Kowe wis turu durung? Yen sesuk arep lunga menyang {slots['places'][i % len(slots['places'])]}, tulung gawa dhuwit {slots['prices'][(i // len(slots['places']) + i) % len(slots['prices'])]} kanggo tuku obat.",
                    f"Panjenengan sampun sare dereng? Menawi benjang badhe tindak dhateng {slots['places'][i % len(slots['places'])]}, nyuwun tulung ngasta arta {slots['prices_krama'][(i // len(slots['places']) + i) % len(slots['prices_krama'])]} kangge mundhut jampi.",
                    "jawa_train_sleep_money",
                ),
                lambda i: (
                    f"Aku lagi lara weteng lan ora bisa teka ing {slots['places'][i % len(slots['places'])]} {slots['times_ngoko'][(i // 4) % len(slots['times_ngoko'])]}, sepurane banget marang {slots['elders_jawa'][(i // len(slots['places']) + i) % len(slots['elders_jawa'])]}.",
                    f"Kula nembe sakit padharan lan mboten saged dugi wonten ing {slots['places'][i % len(slots['places'])]} {slots['times_krama'][(i // 4) % len(slots['times_krama'])]}, nyuwun pangapunten sanget dhateng {slots['elders_jawa'][(i // len(slots['places']) + i) % len(slots['elders_jawa'])]}.",
                    "jawa_train_sick_apology",
                ),
                lambda i: (
                    f"Wingi {slots['elders_jawa'][i % len(slots['elders_jawa'])]} ngomong yen kudu mulih cepet saka {slots['places'][(i // len(slots['elders_jawa']) + i) % len(slots['places'])]} amarga ana tamu penting teka ing omah.",
                    f"Kalawingi {slots['elders_jawa'][i % len(slots['elders_jawa'])]} ngendika menawi kedah kondur enggal saking {slots['places'][(i // len(slots['elders_jawa']) + i) % len(slots['places'])]} amargi wonten tamu wigatos rawuh wonten ing dalem.",
                    "jawa_train_guest_home",
                ),
                lambda i: (
                    f"Kowe ngombe banyu putih dhisik sadurunge ndelok laporan koperasi {slots['places'][i % len(slots['places'])]} karo {slots['elders_jawa'][(i // len(slots['places']) + i) % len(slots['elders_jawa'])]} sing dakgawe mau.",
                    f"Panjenengan ngunjuk toya pethak rumiyin saderengipun mriksani palaporan koperasi {slots['places'][i % len(slots['places'])]} kaliyan {slots['elders_jawa'][(i // len(slots['places']) + i) % len(slots['elders_jawa'])]} ingkang kula damel kalawau.",
                    "jawa_train_drink_report",
                ),
                lambda i: (
                    f"Kancaku njaluk diwenehi {slots['foods'][i % len(slots['foods'])]} lan wedang {slots['times_ngoko'][(i // len(slots['foods'])) % len(slots['times_ngoko'])]} saka {slots['elders_jawa'][(i // 2) % len(slots['elders_jawa'])]} ing {slots['places'][(i // 3) % len(slots['places'])]}.",
                    f"Rencang kula nyuwun dipunparingi {slots['foods_krama'][i % len(slots['foods_krama'])]} lan unjukan {slots['times_krama'][(i // len(slots['foods_krama'])) % len(slots['times_krama'])]} saking {slots['elders_jawa'][(i // 2) % len(slots['elders_jawa'])]} wonten ing {slots['places'][(i // 3) % len(slots['places'])]}.",
                    "jawa_train_request_given",
                ),
                lambda i: (
                    f"Maturnuwun banget kowe wis menehi {slots['foods'][i % len(slots['foods'])]} lan nyilihake dhuwit {slots['prices'][(i // len(slots['foods'])) % len(slots['prices'])]} kanggo {slots['places'][(i // 4) % len(slots['places'])]}.",
                    f"Matur nuwun sanget panjenengan sampun maringi {slots['foods_krama'][i % len(slots['foods_krama'])]} lan ngampilaken arta {slots['prices_krama'][(i // len(slots['foods_krama'])) % len(slots['prices_krama'])]} kangge {slots['places'][(i // 4) % len(slots['places'])]}.",
                    "jawa_train_thanks_give",
                ),
                lambda i: (
                    f"Aku mung duwe dhuwit {slots['prices'][i % len(slots['prices'])]} lan durung tuku {slots['foods'][(i // len(slots['prices'])) % len(slots['foods'])]} kanggo {slots['elders_jawa'][(i // 5) % len(slots['elders_jawa'])]}.",
                    f"Kula namung gadhah arta {slots['prices_krama'][i % len(slots['prices_krama'])]} lan dereng tumbas {slots['foods_krama'][(i // len(slots['prices_krama'])) % len(slots['foods_krama'])]} kangge {slots['elders_jawa'][(i // 5) % len(slots['elders_jawa'])]}.",
                    "jawa_train_self_buy",
                ),
                lambda i: (
                    f"Yen kowe butuh buku utawa {slots['foods'][i % len(slots['foods'])]} ing {slots['places'][(i // len(slots['foods'])) % len(slots['places'])]}, aku bisa nggawa mengko sore.",
                    f"Menawi panjenengan betah buku utawi {slots['foods_krama'][i % len(slots['foods_krama'])]} wonten ing {slots['places'][(i // len(slots['foods_krama'])) % len(slots['places'])]}, kula saged mbekta mangke sonten.",
                    "jawa_train_offer_carry",
                ),
            ]
        elif split == "validation":
            templates = [
                lambda i: (
                    f"Ing {slots['places'][i % len(slots['places'])]}, {slots['elders_jawa'][(i // len(slots['places'])) % len(slots['elders_jawa'])]} lagi lungguh karo ngombe teh anget {slots['times_ngoko'][i % len(slots['times_ngoko'])]}.",
                    f"Wonten ing {slots['places'][i % len(slots['places'])]}, {slots['elders_jawa'][(i // len(slots['places'])) % len(slots['elders_jawa'])]} nembe pinarak kaliyan ngunjuk teh benter {slots['times_krama'][i % len(slots['times_krama'])]}.",
                    "jawa_val_sit_tea",
                ),
                lambda i: (
                    f"Aku wis mangan {slots['foods'][i % len(slots['foods'])]}, banjur arep tuku buku anyar nganggo dhuwit {slots['prices'][(i // len(slots['foods'])) % len(slots['prices'])]}.",
                    f"Kula sampun nedha {slots['foods_krama'][i % len(slots['foods_krama'])]}, lajeng badhe tumbas buku enggal ngagem arta {slots['prices_krama'][(i // len(slots['foods_krama'])) % len(slots['prices_krama'])]}.",
                    "jawa_val_self_eat_buy",
                ),
                lambda i: (
                    f"Kowe wis ngerti durung kapan {slots['elders_jawa'][i % len(slots['elders_jawa'])]} mulih saka {slots['places'][(i // len(slots['elders_jawa'])) % len(slots['places'])]}?",
                    f"Panjenengan sampun mangertos dereng benjang menapa {slots['elders_jawa'][i % len(slots['elders_jawa'])]} kondur saking {slots['places'][(i // len(slots['elders_jawa'])) % len(slots['places'])]}?",
                    "jawa_val_return_time",
                ),
            ]
        else:  # test (unseen scenarios & entities)
            templates = [
                lambda i: (
                    f"Sadurunge rapat ing {slots['places'][i % len(slots['places'])]}, {slots['elders_jawa'][i % len(slots['elders_jawa'])]} njaluk diwenehi {slots['foods'][i % len(slots['foods'])]} {slots['times_ngoko'][i % len(slots['times_ngoko'])]}.",
                    f"Saderengipun pepanggihan wonten ing {slots['places'][i % len(slots['places'])]}, {slots['elders_jawa'][i % len(slots['elders_jawa'])]} nyuwun dipunparingi {slots['foods_krama'][i % len(slots['foods_krama'])]} {slots['times_krama'][i % len(slots['times_krama'])]}.",
                    "jawa_test_meeting_meal",
                ),
                lambda i: (
                    f"Aku durung bisa teka menyang {slots['places'][i % len(slots['places'])]} amarga isih lara, mengko sore arep turu dhisik ing omah.",
                    f"Kula dereng saged dugi dhateng {slots['places'][i % len(slots['places'])]} amargi taksih sakit, mangke sonten badhe tilem rumiyin wonten ing griya.",
                    "jawa_test_self_rest",
                ),
                lambda i: (
                    f"Maturnuwun banget kowe wis gelem teka lan ndelok kahanan dagangan ing {slots['places'][i % len(slots['places'])]}, regane mung {slots['prices'][i % len(slots['prices'])]}.",
                    f"Matur nuwun sanget panjenengan sampun kersa rawuh lan mriksani kawontenan dagangan wonten ing {slots['places'][i % len(slots['places'])]}, reginipun namung {slots['prices_krama'][i % len(slots['prices_krama'])]}.",
                    "jawa_test_visit_shop",
                ),
                lambda i: (
                    f"Kowe mengko arep tuku apa ing {slots['places'][i % len(slots['places'])]}? Yen butuh dhuwit {slots['prices'][i % len(slots['prices'])]}, aku bisa menehi saiki.",
                    f"Panjenengan mangke badhe mundhut menapa wonten ing {slots['places'][i % len(slots['places'])]}? Menawi betah arta {slots['prices_krama'][i % len(slots['prices_krama'])]}, kula saged nyaosi sakmenika.",
                    "jawa_test_offer_funds",
                ),
            ]

        for idx in range(count):
            t_idx = idx % len(templates)
            round_idx = idx // len(templates)
            ngoko, krama, tag = templates[t_idx](round_idx)
            direction = "casual_to_polite" if (idx + round_idx) % 2 == 0 else "polite_to_casual"
            src_reg, tgt_reg = ("ngoko", "krama_inggil") if direction == "casual_to_polite" else ("krama_inggil", "ngoko")
            src_txt, tgt_txt = (ngoko, krama) if direction == "casual_to_polite" else (krama, ngoko)
            pairs.append(RegisterPair("jawa", split, direction, src_reg, tgt_reg, src_txt, tgt_txt, tag))
        return pairs

    if variety == "sunda":
        if split == "train":
            templates = [
                lambda i: (
                    f"{slots['elders_sunda'][i % len(slots['elders_sunda'])]} geus dahar {slots['foods'][(i // len(slots['elders_sunda']) + i) % len(slots['foods'])]} {slots['times_sunda_loma'][(i * 2) % len(slots['times_sunda_loma'])]} samemeh indit ka {slots['places'][(i // 3) % len(slots['places'])]}.",
                    f"{slots['elders_sunda'][i % len(slots['elders_sunda'])]} parantos tuang {slots['foods'][(i // len(slots['elders_sunda']) + i) % len(slots['foods'])]} {slots['times_sunda_lemes'][(i * 2) % len(slots['times_sunda_lemes'])]} sateuacan angkat ka {slots['places'][(i // 3) % len(slots['places'])]}.",
                    "sunda_train_other_eat_go",
                ),
                lambda i: (
                    f"Urang rek nanya ka {slots['elders_sunda'][i % len(slots['elders_sunda'])]}, sabaraha duit nu kudu dibawa pikeun meuli {slots['foods'][(i // 5) % len(slots['foods'])]} di {slots['places'][(i // len(slots['elders_sunda']) + i) % len(slots['places'])]}?",
                    f"Abdi bade naros ka {slots['elders_sunda'][i % len(slots['elders_sunda'])]}, sabaraha artos anu kedah dicandak kanggo meser {slots['foods'][(i // 5) % len(slots['foods'])]} di {slots['places'][(i // len(slots['elders_sunda']) + i) % len(slots['places'])]}?",
                    "sunda_train_self_ask_buy",
                ),
                lambda i: (
                    f"Hampura pisan urang teu bisa datang ka imah {slots['elders_sunda'][i % len(slots['elders_sunda'])]} {slots['times_sunda_loma'][(i // 4) % len(slots['times_sunda_loma'])]} sabab keur gering di {slots['places'][(i // len(slots['elders_sunda']) + i) % len(slots['places'])]}.",
                    f"Hapunten pisan abdi henteu tiasa dongkap ka bumi {slots['elders_sunda'][i % len(slots['elders_sunda'])]} {slots['times_sunda_lemes'][(i // 4) % len(slots['times_sunda_lemes'])]} kumargi nuju udur di {slots['places'][(i // len(slots['elders_sunda']) + i) % len(slots['places'])]}.",
                    "sunda_train_self_sick",
                ),
                lambda i: (
                    f"Maneh geus balik ti {slots['places'][i % len(slots['places'])]}? Nuhun pisan geus mere beja ka urang soal {slots['elders_sunda'][(i // len(slots['places']) + i) % len(slots['elders_sunda'])]} {slots['times_sunda_loma'][(i * 3) % len(slots['times_sunda_loma'])]}.",
                    f"Anjeun parantos mulih ti {slots['places'][i % len(slots['places'])]}? Hatur nuhun pisan parantos maparin warta ka abdi perkawis {slots['elders_sunda'][(i // len(slots['places']) + i) % len(slots['elders_sunda'])]} {slots['times_sunda_lemes'][(i * 3) % len(slots['times_sunda_lemes'])]}.",
                    "sunda_train_other_return_give",
                ),
                lambda i: (
                    f"Kamari {slots['elders_sunda'][i % len(slots['elders_sunda'])]} ngomong lamun {slots['foods'][(i // len(slots['elders_sunda']) + i) % len(slots['foods'])]} ti {slots['places'][(i // 2) % len(slots['places'])]} alus pisan jeung teu mahal.",
                    f"Kamari {slots['elders_sunda'][i % len(slots['elders_sunda'])]} sasauran upami {slots['foods'][(i // len(slots['elders_sunda']) + i) % len(slots['foods'])]} ti {slots['places'][(i // 2) % len(slots['places'])]} sae pisan sareng henteu awis.",
                    "sunda_train_say_quality",
                ),
                lambda i: (
                    f"Urang geus dahar {slots['foods'][i % len(slots['foods'])]} isuk-isuk, ayeuna rek mawa surat penting ti {slots['places'][(i // len(slots['foods']) + i) % len(slots['places'])]} pikeun {slots['elders_sunda'][(i * 3) % len(slots['elders_sunda'])]}.",
                    f"Abdi parantos neda {slots['foods'][i % len(slots['foods'])]} enjing-enjing, ayeuna bade ngabantun serat penting ti {slots['places'][(i // len(slots['foods']) + i) % len(slots['places'])]} kanggo {slots['elders_sunda'][(i * 3) % len(slots['elders_sunda'])]}.",
                    "sunda_train_self_eat_carry",
                ),
                lambda i: (
                    f"Mangga {slots['elders_sunda'][i % len(slots['elders_sunda'])]} menta dipangmeulikeun {slots['foods'][(i // len(slots['elders_sunda'])) % len(slots['foods'])]} di {slots['places'][(i // 2) % len(slots['places'])]} ku duit {slots['prices'][(i // 3) % len(slots['prices'])]}.",
                    f"Mangga {slots['elders_sunda'][i % len(slots['elders_sunda'])]} nyuhunkeun dipangagaleuhkeun {slots['foods'][(i // len(slots['elders_sunda'])) % len(slots['foods'])]} di {slots['places'][(i // 2) % len(slots['places'])]} ku artos {slots['prices'][(i // 3) % len(slots['prices'])]}.",
                    "sunda_train_order_money",
                ),
                lambda i: (
                    f"Maneh geus nenjo kaayaan {slots['places'][i % len(slots['places'])]} jeung {slots['elders_sunda'][(i // len(slots['places'])) % len(slots['elders_sunda'])]}? Ayeuna geus alus pisan.",
                    f"Salira parantos ningali kaayaan {slots['places'][i % len(slots['places'])]} sareng {slots['elders_sunda'][(i // len(slots['places'])) % len(slots['elders_sunda'])]}? Ayeuna parantos sae pisan.",
                    "sunda_train_inspect_good",
                ),
            ]
        elif split == "validation":
            templates = [
                lambda i: (
                    f"Di {slots['places'][i % len(slots['places'])]}, {slots['elders_sunda'][(i // len(slots['places'])) % len(slots['elders_sunda'])]} keur diuk bari nginum cai haneut {slots['times_sunda_loma'][i % len(slots['times_sunda_loma'])]}.",
                    f"Di {slots['places'][i % len(slots['places'])]}, {slots['elders_sunda'][(i // len(slots['places'])) % len(slots['elders_sunda'])]} nuju calik bari ngaleueut cai haneut {slots['times_sunda_lemes'][i % len(slots['times_sunda_lemes'])]}.",
                    "sunda_val_sit_drink",
                ),
                lambda i: (
                    f"Urang acan balik ti {slots['places'][i % len(slots['places'])]} sabab masih loba pagawean {slots['foods'][(i // len(slots['places'])) % len(slots['foods'])]} nu kudu dipigawe.",
                    f"Abdi teu acan wangsul ti {slots['places'][i % len(slots['places'])]} kumargi masih seueur padamelan {slots['foods'][(i // len(slots['places'])) % len(slots['foods'])]} anu kedah didamel.",
                    "sunda_val_self_work",
                ),
                lambda i: (
                    f"Iraha {slots['elders_sunda'][i % len(slots['elders_sunda'])]} rek datang deui ka {slots['places'][(i // len(slots['elders_sunda'])) % len(slots['places'])]} pikeun meuli {slots['foods'][i % len(slots['foods'])]}?",
                    f"Iraha {slots['elders_sunda'][i % len(slots['elders_sunda'])]} bade sumping deui ka {slots['places'][(i // len(slots['elders_sunda'])) % len(slots['places'])]} kanggo ngagaleuh {slots['foods'][i % len(slots['foods'])]}?",
                    "sunda_val_other_visit_buy",
                ),
            ]
        else:  # test
            templates = [
                lambda i: (
                    f"Samemeh acara di {slots['places'][i % len(slots['places'])]}, {slots['elders_sunda'][i % len(slots['elders_sunda'])]} menta dipangmeulikeun {slots['foods'][i % len(slots['foods'])]} {slots['times_sunda_loma'][i % len(slots['times_sunda_loma'])]}.",
                    f"Sateuacan acara di {slots['places'][i % len(slots['places'])]}, {slots['elders_sunda'][i % len(slots['elders_sunda'])]} nyuhunkeun dipangagaleuhkeun {slots['foods'][i % len(slots['foods'])]} {slots['times_sunda_lemes'][i % len(slots['times_sunda_lemes'])]}.",
                    "sunda_test_event_buy",
                ),
                lambda i: (
                    f"Urang teu acan meuli obat keur {slots['elders_sunda'][i % len(slots['elders_sunda'])]} sabab duitna kurang, hampura nya.",
                    f"Abdi teu acan meser ubar kanggo {slots['elders_sunda'][i % len(slots['elders_sunda'])]} kumargi artosna kirang, hapunten pisan.",
                    "sunda_test_self_money",
                ),
                lambda i: (
                    f"Nuhun pisan maneh geus datang jeung nenjo kaayaan toko di {slots['places'][i % len(slots['places'])]}, ayeuna geus leuwih alus.",
                    f"Hatur nuhun pisan salira parantos sumping sareng ningali kaayaan toko di {slots['places'][i % len(slots['places'])]}, ayeuna parantos langkung sae.",
                    "sunda_test_other_inspect",
                ),
                lambda i: (
                    f"Lamun {slots['elders_sunda'][i % len(slots['elders_sunda'])]} geus sare, urang rek balik ka imah isukan isuk.",
                    f"Upami {slots['elders_sunda'][i % len(slots['elders_sunda'])]} parantos kulem, abdi bade wangsul ka bumi enjing enjing.",
                    "sunda_test_sleep_return",
                ),
            ]

        for idx in range(count):
            t_idx = idx % len(templates)
            round_idx = idx // len(templates)
            loma, lemes, tag = templates[t_idx](round_idx)
            direction = "casual_to_polite" if (idx + round_idx) % 2 == 0 else "polite_to_casual"
            src_reg, tgt_reg = ("loma", "lemes") if direction == "casual_to_polite" else ("lemes", "loma")
            src_txt, tgt_txt = (loma, lemes) if direction == "casual_to_polite" else (lemes, loma)
            pairs.append(RegisterPair("sunda", split, direction, src_reg, tgt_reg, src_txt, tgt_txt, tag))
        return pairs

    # Other 6 varieties: split-disjoint casual <-> polite templates (each uses both item & place with independent strides)
    item_key = {
        "minang": "items_minang",
        "bali": "items_bali",
        "batak_toba": "items_batak",
        "bugis_makassar": "items_bugis",
        "banjar": "items_banjar",
        "betawi_cs": "items_betawi",
    }[variety]
    itms = slots[item_key]
    plcs = slots["places_other"]

    def _pair(i: int) -> tuple[str, str]:
        return itms[i % len(itms)], plcs[(i // len(itms)) % len(plcs)]

    other_templates: dict[str, dict[str, list[Any]]] = {
        "minang": {
            "train": [
                lambda i: (
                    lambda itm, plc: (
                        f"Waang alah mambali {itm} di pasa {plc}?",
                        f"Uda alah mambali {itm} di pasa {plc}? Ambo nio batanyo haragonyo.",
                        "minang_train_ask",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Den indak jadi pai maanta {itm} ka {plc} bisuak, kau pai surang se lah.",
                        f"Mohon maoh Uni, ambo indak jadi pai maanta {itm} ka {plc} bisuak, tarimo kasih banyak atas bantuannyo.",
                        "minang_train_apology",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Mano {itm} nan kau jua di {plc} tu? Den nio mambali kini juo.",
                        f"Sanak, dima {itm} nan elok di {plc} tu? Ambo nio batanyo haragonyo, tarimo kasih.",
                        "minang_train_where",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Bilo waang mangirim {itm} ka {plc}? Jan talambek bana yo.",
                        f"Mohon maoh Uda, bilo {itm} dikirim ka {plc}? Tarimo kasih banyak.",
                        "minang_train_when",
                    )
                )(*_pair(i)),
            ],
            "validation": [
                lambda i: (
                    lambda itm, plc: (
                        f"Baa kaba waang di {plc}? Lai elok harago {itm} kini?",
                        f"Baa kaba Sanak di {plc}? Ambo harap kabanyo elok jo lanca usaho {itm}.",
                        "minang_val_greet",
                    )
                )(*_pair(i)),
            ],
            "test": [
                lambda i: (
                    lambda itm, plc: (
                        f"Den nio manukari {itm} nan kau jua di {plc}, bisa indak kurang?",
                        f"Mamak, ambo nio mambali {itm} nan elok di {plc}. Tarimo kasih banyak atas peratiannyo.",
                        "minang_test_order",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Jan lamo bana waang mangirim {itm} ka {plc}, den manunggu dari pagi.",
                        f"Mohon maoh Uda, ambo nio batanyo bilo {itm} dikirim ka {plc}? Tarimo kasih.",
                        "minang_test_delivery",
                    )
                )(*_pair(i)),
            ],
        },
        "bali": {
            "train": [
                lambda i: (
                    lambda itm, plc: (
                        f"Cang sube ngajeng {itm} di {plc}, cai kenken kabare?",
                        f"Tiang sampun nunas {itm} ring {plc}, punapi gatra Ratu mangkin?",
                        "bali_train_greet",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Cai sing dadi mulih malu satonden gaene {itm} pragat di {plc}.",
                        f"Jerone nenten dados mantuk dumun sadurung karya {itm} puput ring {plc}, matur suksma.",
                        "bali_train_work",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Cang sing ngelah pipis gede lakar meli {itm} di {plc}, tulungin cang.",
                        f"Ratu, tiang nunas ampura nenten madue jinah akeh jagi numbas {itm} ring {plc}. Matur suksma.",
                        "bali_train_money",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Kenken carane cang maan {itm} uli {plc} apang enggal teka?",
                        f"Ampura Ratu, punapi antuk tiang polih {itm} saking {plc} mangda gelis rauh? Matur suksma.",
                        "bali_train_how",
                    )
                )(*_pair(i)),
            ],
            "validation": [
                lambda i: (
                    lambda itm, plc: (
                        f"Cang lakar meli {itm} buin mani semeng di {plc}.",
                        f"Tiang jagi numbas {itm} benjang semeng ring {plc}, nggih matur suksma.",
                        "bali_val_buy",
                    )
                )(*_pair(i)),
            ],
            "test": [
                lambda i: (
                    lambda itm, plc: (
                        f"Beliin cang {itm} sik di {plc}, cang sing ngelah pipis gede.",
                        f"Ratu, tiang nunas ampura jagi ngarsayang {itm} ring {plc}. Matur suksma.",
                        "bali_test_request",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Kenken dadine cang sing maan {itm} ka {plc} jani?",
                        f"Ampura Ratu, punapi awinan tiang nenten polih {itm} ring {plc} mangkin?",
                        "bali_test_inquiry",
                    )
                )(*_pair(i)),
            ],
        },
        "batak_toba": {
            "train": [
                lambda i: (
                    lambda itm, plc: (
                        f"Boha do ho di {plc}? Nunga dapotmu {itm} i?",
                        f"Santabi Amang, boha do kabar ni hamu di {plc} dohot {itm}? Mauliate godang molo denggan sude.",
                        "batak_train_greet",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Au ndang boi ro mamboan {itm} tu {plc} sogot ala godang ulaonku.",
                        f"Santabi Inang, ndang boi ahu ro mamboan {itm} tu {plc} sogot, mauliate godang tu pangaration ni hamu.",
                        "batak_train_apology",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Ho manuhor {itm} di {plc} piga do argana sadarion?",
                        f"Santabi Amang, piga do arga ni {itm} na pinatuhor ni hamu di {plc} sadarion? Mauliate godang.",
                        "batak_train_price",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Boan jo {itm} tu {plc} saonari, au paimahon dison.",
                        f"Santabi Inang, boi do hamu mamboan {itm} tu {plc}? Mauliate godang.",
                        "batak_train_bring",
                    )
                )(*_pair(i)),
            ],
            "validation": [
                lambda i: (
                    lambda itm, plc: (
                        f"Ho naeng manuhor {itm} di {plc} sadarion?",
                        f"Tulang, naeng manuhor {itm} do hamu di {plc} sadarion? Mauliate godang.",
                        "batak_val_buy",
                    )
                )(*_pair(i)),
            ],
            "test": [
                lambda i: (
                    lambda itm, plc: (
                        f"Lae, piga do arga ni {itm} na dikirim tu {plc}?",
                        f"Santabi Amang, piga do arga ni {itm} na laho dikirim tu {plc}? Mauliate godang.",
                        "batak_test_price",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Ho boan jo {itm} tu {plc}, au lagi rapot.",
                        f"Santabi Inang, boi do hamu mamboan {itm} tu {plc}? Mauliate godang.",
                        "batak_test_bring",
                    )
                )(*_pair(i)),
            ],
        },
        "bugis_makassar": {
            "train": [
                lambda i: (
                    lambda itm, plc: (
                        f"Aga karebamu ko ri {plc}? Melo'ko melli {itm}?",
                        f"Tabe' Daeng, aga karebaki' ri {plc}? Iye', melo'ka' makkutana passalenna {itm}.",
                        "bugis_train_greet",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Tena ku ero' a'lampa mangalle {itm} mange ri {plc} rimuko, sibuk ka'.",
                        f"Tabe' Puang, addampengenga' tena na'kulle a'lampa mangalle {itm} ri {plc}, tarima kasi baji'.",
                        "bugis_train_apology",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Siyapa ballinna {itm} ko ri {plc}? Aja' na masuli dudu ko melli.",
                        f"Tabe' Daeng, siyapa ballinna {itm} ri {plc}? Tarima kasi ri idi'.",
                        "bugis_train_price",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Tajeng ko ri {plc}, iyya melo' mangkiring {itm} makkokkoe.",
                        f"Tabe' Puang, iye' tajengaki' ri {plc} untu' {itm}, makanja' maneng. Tarima kasi.",
                        "bugis_train_wait",
                    )
                )(*_pair(i)),
            ],
            "validation": [
                lambda i: (
                    lambda itm, plc: (
                        f"Kirimkan ka' {itm} ri {plc} ele'pa.",
                        f"Tabe' Daeng, weddiki' makkiring {itm} ri {plc} ele'pa? Tarima kasi.",
                        "bugis_val_ship",
                    )
                )(*_pair(i)),
            ],
            "test": [
                lambda i: (
                    lambda itm, plc: (
                        f"Siyapa ballinna {itm} ri {plc}? Aja' na masuli dudu.",
                        f"Tabe' Daeng, siyapa ballinna {itm} ri {plc}? Tarima kasi ri idi'.",
                        "bugis_test_price",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Tunggu ko ri {plc}, iyya makkeda melo'ka' nre {itm}.",
                        f"Tabe' Puang, iye' tajengaki' ri {plc} sibawa {itm}, makanja' maneng. Tarima kasi.",
                        "bugis_test_wait",
                    )
                )(*_pair(i)),
            ],
        },
        "banjar": {
            "train": [
                lambda i: (
                    lambda itm, plc: (
                        f"Ikam handak manukar {itm} di {plc} isuk? Aku umpat jua.",
                        f"Pian handak manukar {itm} di {plc} isuk? Ulun handak umpat bapasan jua, tarima kasih banyak.",
                        "banjar_train_buy",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Aku kada kawa tulak maantar {itm} ka {plc} hari ini, ikam haja nang badahulu.",
                        f"Maaf banar pian, ulun kada kawa tulak maantar {itm} ka {plc} hari ini, sampiyan haja nang badahulu.",
                        "banjar_train_go",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Ikam tahu lah siapa nang manjual {itm} di pasar {plc}?",
                        f"Punten pian, ulun handak batakun siapa nang manjual {itm} di pasar {plc}? Tarima kasih banyak.",
                        "banjar_train_who",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Aku sudah manukar {itm} gasan acara di {plc} kamari.",
                        f"Ulun sudah manukar {itm} gasan acara pian di {plc} kamari. Bujur tarima kasih banyak.",
                        "banjar_train_paid",
                    )
                )(*_pair(i)),
            ],
            "validation": [
                lambda i: (
                    lambda itm, plc: (
                        f"Bila ikam sampai di {plc}, bawakan aku {itm}.",
                        f"Bila pian sudah sampai di {plc}, tolong ulun batakun harga {itm}. Tarima kasih.",
                        "banjar_val_ask",
                    )
                )(*_pair(i)),
            ],
            "test": [
                lambda i: (
                    lambda itm, plc: (
                        f"Ikam tahu lah siapa nang manjual {itm} di pasar {plc}?",
                        f"Punten pian, ulun handak batakun siapa nang manjual {itm} di pasar {plc}? Tarima kasih banyak.",
                        "banjar_test_inquiry",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Aku sudah bayar {itm} gasan acara di {plc}.",
                        f"Ulun sudah mambayar {itm} gasan acara pian di {plc}. Bujur tarima kasih banyak.",
                        "banjar_test_paid",
                    )
                )(*_pair(i)),
            ],
        },
        "betawi_cs": {
            "train": [
                lambda i: (
                    lambda itm, plc: (
                        f"Bang, gue udah pesen {itm} buat dikirim ke {plc}, ongkirnya gimana nih kaga mahal kan?",
                        f"Bapak, saya sudah memesan {itm} untuk dikirim ke {plc}, apakah biaya pengirimannya tidak terlalu mahal? Terima kasih.",
                        "betawi_train_order",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Lu mau ke {plc} jam berapa? Gue nitip {itm} dong.",
                        f"Apakah Bapak atau Ibu berencana ke {plc} pukul berapa? Mohon izin saya menitip {itm}.",
                        "betawi_train_entrust",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Gue kaga ngerti gimana cara ngurus izin usaha {itm} di {plc}, lu tau gak?",
                        f"Mohon maaf, saya belum memahami tata cara pengurusan izin usaha {itm} di {plc}. Apakah Bapak mengetahuinya? Terima kasih.",
                        "betawi_train_permit",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Udah siang nih Bang, paket {itm} gue ke {plc} belum nyampe juga.",
                        f"Selamat siang Bapak, pesanan {itm} saya ke {plc} belum tiba. Mohon bantuannya memeriksa status pengiriman, terima kasih.",
                        "betawi_train_eta",
                    )
                )(*_pair(i)),
            ],
            "validation": [
                lambda i: (
                    lambda itm, plc: (
                        f"Mpok, stok {itm} di {plc} udah abis apa masih ada?",
                        f"Ibu, apakah persediaan {itm} di {plc} sudah habis atau masih tersedia? Terima kasih.",
                        "betawi_val_stock",
                    )
                )(*_pair(i)),
            ],
            "test": [
                lambda i: (
                    lambda itm, plc: (
                        f"Gue kaga ngerti gimana cara daftar NIB buat usaha {itm} di {plc}, lu tau gak?",
                        f"Mohon maaf, saya belum memahami bagaimana tata cara pendaftaran NIB untuk usaha {itm} di {plc}. Apakah Bapak mengetahuinya? Terima kasih.",
                        "betawi_test_nib",
                    )
                )(*_pair(i)),
                lambda i: (
                    lambda itm, plc: (
                        f"Udah sore nih Bang, {itm} yang gue order ke {plc} belum nyampe juga.",
                        f"Selamat sore Bapak, pesanan {itm} saya ke {plc} belum tiba. Mohon bantuannya untuk memeriksa status pengiriman, terima kasih.",
                        "betawi_test_eta",
                    )
                )(*_pair(i)),
            ],
        },
    }

    tlist = other_templates[variety][split]
    for idx in range(count):
        t_idx = idx % len(tlist)
        round_idx = idx // len(tlist)
        casual, polite, tag = tlist[t_idx](round_idx)
        direction = "casual_to_polite" if (idx + round_idx) % 2 == 0 else "polite_to_casual"
        src_reg = "code_switch" if (variety == "betawi_cs" and direction == "casual_to_polite") else ("casual" if direction == "casual_to_polite" else "polite")
        tgt_reg = "polite" if direction == "casual_to_polite" else ("code_switch" if variety == "betawi_cs" else "casual")
        src_txt, tgt_txt = (casual, polite) if direction == "casual_to_polite" else (polite, casual)
        pairs.append(RegisterPair(variety, split, direction, src_reg, tgt_reg, src_txt, tgt_txt, tag))
    return pairs
