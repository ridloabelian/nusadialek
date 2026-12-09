"""Split-disjoint generators for Task (c) code-switched UMKM JSON normalization and Task (d) grounded QA + abstention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .dialects import ABSTENTION_MARKER


@dataclass(frozen=True)
class CodeSwitchItem:
    variety: str
    split: str
    register: str
    raw_message: str
    expected_json: dict[str, Any]
    scenario_tag: str


@dataclass(frozen=True)
class GroundedQAItem:
    variety: str
    split: str
    register: str
    context: str
    question: str
    answer: str
    expect_abstain: bool
    required_facts: list[str]
    context_id: str


# ---------------------------------------------------------------------------
# Task (c): Disjoint Split UMKM / Citizen Code-Switched Normalization Pools
# ---------------------------------------------------------------------------

_CS_DATA: dict[str, dict[str, list[Any]]] = {
    "train": {
        "products": [
            ("kopi arabika gayo 5 bungkus", "kopi arabika gayo", 5),
            ("kripik tempe sagu 12 pak", "keripik tempe sagu", 12),
            ("sambal roa botol 8 jar", "sambal roa botol", 8),
            ("batik tulis cap 4 potong", "batik tulis cap", 4),
            ("madu hutan sumbawa 6 botol", "madu hutan sumbawa", 6),
            ("kain tenun ikat 3 lembar", "kain tenun ikat", 3),
            ("gula aren cair 10 liter", "gula aren cair", 10),
        ],
        "amounts": [("150rb", 150_000), ("325rb", 325_000), ("1,2jt", 1_200_000), ("480rb", 480_000), ("2,5jt", 2_500_000)],
        "locations": ["Surabaya", "Bandung", "Padang", "Denpasar", "Medan", "Makassar", "Banjarmasin", "Bekasi", "Semarang", "Cirebon", "Pontianak"],
        "payments": ["QRIS", "transfer BRI", "transfer Mandiri", "OVO", "GoPay"],
        "docs": ["NIB OSS", "sertifikat halal UMKM", "izin edar PIRT", "NPWP usaha", "surat keterangan domisili"],
    },
    "validation": {
        "products": [
            ("abon ikan cakalang 7 pak", "abon ikan cakalang", 7),
            ("teh hijau kerinci 9 kotak", "teh hijau kerinci", 9),
            ("dodol garut 15 kotak", "dodol garut", 15),
        ],
        "amounts": [("210rb", 210_000), ("640rb", 640_000), ("3,4jt", 3_400_000), ("920rb", 920_000)],
        "locations": ["Yogyakarta", "Tasikmalaya", "Pariaman", "Tabanan", "Siantar"],
        "payments": ["transfer BNI", "ShopeePay"],
        "docs": ["BPJS Ketenagakerjaan", "kartu UMKM binaan", "izin usaha mikro"],
    },
    "test": {
        "products": [
            ("rendang daging kemasan 11 pak", "rendang daging kemasan", 11),
            ("kopi liberika jambi 14 bungkus", "kopi liberika jambi", 14),
            ("minyak kayu putih buru 6 botol", "minyak kayu putih buru", 6),
            ("amplang tenggiri 20 bungkus", "amplang tenggiri", 20),
            ("bawang goreng palu 9 toples", "bawang goreng palu", 9),
        ],
        "amounts": [("275rb", 275_000), ("850rb", 850_000), ("1,75jt", 1_750_000), ("4,5jt", 4_500_000)],
        "locations": ["Malang", "Garut", "Payakumbuh", "Singaraja", "Balige", "Parepare", "Martapura", "Tangerang", "Purwokerto"],
        "payments": ["QRIS BCA", "transfer BSI", "DANA"],
        "docs": ["surat izin usaha mikro", "kartu keluarga digital", "surat rekomendasi koperasi", "tanda daftar gudang"],
    },
}


def generate_codeswitch_items(split: str, variety: str, count: int) -> list[CodeSwitchItem]:
    """Generate split-disjoint UMKM/citizen code-switched messages + structured JSON targets."""
    pool = _CS_DATA[split]
    prods = pool["products"]
    amts = pool["amounts"]
    locs = pool["locations"]
    pays = pool["payments"]
    docs = pool["docs"]

    items: list[CodeSwitchItem] = []

    for idx in range(count):
        case_kind = idx % 6
        round_idx = idx // 6
        # Mixed-radix indexing guarantees unique entity tuple per item
        p_raw, p_norm, qty = prods[(round_idx + case_kind) % len(prods)]
        a_raw, a_int = amts[(round_idx // len(prods) + round_idx * 2 + case_kind) % len(amts)]
        loc = locs[(round_idx * 3 + case_kind * 2) % len(locs)]
        pay = pays[(round_idx + case_kind) % len(pays)]
        doc = docs[(round_idx * 2 + case_kind) % len(docs)]

        reg = "ngoko" if variety == "jawa" else ("loma" if variety == "sunda" else ("code_switch" if variety == "betawi_cs" else "casual"))

        if case_kind == 0:
            intent = "umkm_order_pricing"
            msg_map = {
                "jawa": f"Mas, pesen {p_raw} dikirim menyang {loc} total regane dadi pira? Mugo oleh rega {a_raw} yo.",
                "sunda": f"Kang, mesen {p_raw} dikirim ka {loc} total hargana sabaraha nya? Mugi tiasa {a_raw}.",
                "minang": f"Uda, ambo nio pasan {p_raw} kirim ka {loc}, barapo total haragonyo kalau {a_raw}?",
                "bali": f"Bli, tiang jagi pesan {p_raw} kirim ka {loc}, pira totalne yening aji {a_raw}?",
                "batak_toba": f"Lae, pesan jo {p_raw} tu {loc}, piga do total arga molo {a_raw}?",
                "bugis_makassar": f"Daeng, melo'ka' pesan {p_raw} ri {loc}, siyapa total ballinna ko {a_raw}?",
                "banjar": f"Ka, ulun handak mamasan {p_raw} kirim ka {loc}, barapa totalnya mun {a_raw}?",
                "betawi_cs": f"Bang, gue mau order {p_raw} kirim ke {loc}, totalnya jadi berapa ya kalo budget {a_raw}?",
            }
            norm = f"Saya ingin memesan {p_norm} sebanyak {qty} unit untuk dikirim ke {loc} dengan anggaran Rp{a_int:,}.".replace(",", ".")
            ents = {"items": [p_norm], "quantity": qty, "amount_idr": a_int, "location": loc, "payment_method": None, "service_or_doc": None}
        elif case_kind == 1:
            intent = "umkm_payment_confirmation"
            msg_map = {
                "jawa": f"Bu, aku wis transfer {a_raw} nganggo {pay} kanggo pesenan {p_raw} menyang {loc}, tulung dicek yo.",
                "sunda": f"Teh, abdi parantos mayar {a_raw} nganggo {pay} kanggo mesen {p_raw} ka {loc}, mangga diparios.",
                "minang": f"Uni, ambo alah bayia {a_raw} pakai {pay} untuak {p_raw} di {loc}, tolong dicek yo.",
                "bali": f"Mbok, tiang sampun mayah {a_raw} nganggen {pay} antuk {p_raw} ka {loc}, durus cek nggih.",
                "batak_toba": f"Ito, nunga hu garar {a_raw} marhite {pay} tu {p_raw} di {loc}, tolong cek ma jo.",
                "bugis_makassar": f"Daeng, pura kubayara' {a_raw} pake {pay} untu' {p_raw} ri {loc}, tolong pareksai.",
                "banjar": f"Acil, ulun sudah mambayar {a_raw} pakai {pay} gasan {p_raw} ka {loc}, tolong dicekakan.",
                "betawi_cs": f"Mpok, gue udah bayar {a_raw} via {pay} buat orderan {p_raw} ke {loc}, tolong dicek ya.",
            }
            norm = f"Saya sudah melakukan pembayaran sebesar Rp{a_int:,} melalui {pay} untuk pesanan {p_norm} ({qty} unit) ke {loc}, mohon diperiksa.".replace(",", ".")
            ents = {"items": [p_norm], "quantity": qty, "amount_idr": a_int, "location": loc, "payment_method": pay, "service_or_doc": None}
        elif case_kind == 2:
            intent = "umkm_financing_kur"
            msg_map = {
                "jawa": f"Pak, kula arep takon syarat pengajuan modal usaha KUR {a_raw} kanggo dagangan {p_norm} ing {loc}.",
                "sunda": f"Pa, abdi bade naros sarat ngajukeun modal usaha KUR {a_raw} kanggo dagang {p_norm} di {loc}.",
                "minang": f"Mamak, ambo nio batanyo syarat mangajuan modal KUR {a_raw} untuak usaho {p_norm} di {loc}.",
                "bali": f"Pak, tiang jagi mataken syarat pengajuan modal KUR {a_raw} antuk usaha {p_norm} ring {loc}.",
                "batak_toba": f"Amang, naeng manungkun do ahu syarat mangajuon modal KUR {a_raw} tu usaha {p_norm} di {loc}.",
                "bugis_makassar": f"Puang, melo'ka' makkutana syara'na KUR {a_raw} untu' usaha {p_norm} ri {loc}.",
                "banjar": f"Julak, ulun handak batakun syarat maajuakan modal KUR {a_raw} gasan usaha {p_norm} di {loc}.",
                "betawi_cs": f"Pak, gue mau nanya syarat pengajuan pinjaman KUR {a_raw} buat usaha {p_norm} di {loc}.",
            }
            norm = f"Saya ingin menanyakan persyaratan pengajuan pembiayaan KUR sebesar Rp{a_int:,} untuk usaha {p_norm} di {loc}.".replace(",", ".")
            ents = {"items": [p_norm], "quantity": None, "amount_idr": a_int, "location": loc, "payment_method": None, "service_or_doc": "KUR UMKM"}
            reg = "krama_inggil" if variety == "jawa" else ("lemes" if variety == "sunda" else "polite")
        elif case_kind == 3:
            intent = "public_service_licensing"
            msg_map = {
                "jawa": f"Mas, ngurus {doc} kanggo UMKM {p_norm} ing {loc} kuwi sarate apa wae lan biayane {a_raw} tenan opo gratis?",
                "sunda": f"Kang, ngurus {doc} kanggo UMKM {p_norm} di {loc} teh saratna naon wae sareng naha mayar {a_raw}?",
                "minang": f"Uda, manguruih {doc} untuak UMKM {p_norm} di {loc} tu baa caronyo, apo pakai biaya {a_raw}?",
                "bali": f"Bli, ngurus {doc} antuk UMKM {p_norm} ring {loc} punapi syaratne lan napike wenten biaya {a_raw}?",
                "batak_toba": f"Lae, mangurus {doc} tu UMKM {p_norm} di {loc} aha do syaratna jala adong biaya {a_raw}?",
                "bugis_makassar": f"Daeng, cara mengurus {doc} untu' UMKM {p_norm} ri {loc} bagaimana syara'na, engka biaya {a_raw}?",
                "banjar": f"Ka, maurus {doc} gasan UMKM {p_norm} di {loc} napa haja syaratnya wan adakah biaya {a_raw}?",
                "betawi_cs": f"Bang, kalo mau ngurus {doc} buat UMKM {p_norm} di {loc} syaratnya apa aja dan bener gak biayanya {a_raw}?",
            }
            norm = f"Apa saja persyaratan mengurus {doc} untuk UMKM {p_norm} di {loc}, dan apakah dikenakan biaya Rp{a_int:,}?".replace(",", ".")
            ents = {"items": [p_norm], "quantity": None, "amount_idr": a_int, "location": loc, "payment_method": None, "service_or_doc": doc}
        elif case_kind == 4:
            intent = "logistics_delivery_status"
            msg_map = {
                "jawa": f"Kurire durung teka neng {loc}, paket {p_raw} sing wis dakbayar nganggo {pay} kapan tekane?",
                "sunda": f"Kurirna teu acan dongkap ka {loc}, paket {p_raw} anu tos dibayar ku {pay} iraha dugina?",
                "minang": f"Kurirnyo alun tibo di {loc}, paket {p_raw} nan alah dibayia jo {pay} bilo sampainyo?",
                "bali": f"Kurirne durung rauh ring {loc}, paket {p_raw} sane sampun dibayar nganggen {pay} pidan tekane?",
                "batak_toba": f"Kurirna ndang ro dope tu {loc}, paket {p_raw} naung digarar marhite {pay} andigan sahat?",
                "bugis_makassar": f"Kurirna de'pa narapi ri {loc}, pakete {p_raw} pura dibayara' pake {pay} uppanna lettu?",
                "banjar": f"Kurirnya balum datang ka {loc}, paket {p_raw} nang sudah dibayar pakai {pay} bila sampainya?",
                "betawi_cs": f"Kurirnya belum nyampe ke {loc} nih, paket {p_raw} yang udah dibayar pake {pay} kira-kira kapan sampainya?",
            }
            norm = f"Paket {p_norm} ({qty} unit) yang sudah dibayar melalui {pay} belum tiba di {loc}; kapan estimasi pengirimannya sampai?".replace(",", ".")
            ents = {"items": [p_norm], "quantity": qty, "amount_idr": None, "location": loc, "payment_method": pay, "service_or_doc": "pengiriman logistik"}
        else:
            intent = "citizen_complaint_feedback"
            msg_map = {
                "jawa": f"Lapor Pak, dalan pasar ing {loc} rusak lan lampu mati, mugo pengajuan {doc} uga luwih cepet.",
                "sunda": f"Lapor Pa, jalan pasar di {loc} ruksak sareng lampu pareum, mugi pangurusan {doc} langkung gancang.",
                "minang": f"Lapor Pak, jalan pasa di {loc} rusak jo lampu padam, mohon pangurusan {doc} dipacapek.",
                "bali": f"Lapor Pak, rurung pasar ring {loc} usak lan lampu padem, dumogi layanan {doc} becikang.",
                "batak_toba": f"Lapor Amang, dalan pasar di {loc} sega jala lampu mintop, tolong padenggan layanan {doc}.",
                "bugis_makassar": f"Lapor Puang, laleng pasara' ri {loc} makkasolang na lampuna mate, tolong pakanja' layanan {doc}.",
                "banjar": f"Lapor Pian, jalan pasar di {loc} rusak wan lampu mati, tolong dibaiki lawan layanan {doc} dilancarkan.",
                "betawi_cs": f"Lapor Pak, jalan pasar di {loc} rusak parah ama lampu mati, sekalian tolong percepat layanan {doc}.",
            }
            norm = f"Laporan warga: jalan pasar di {loc} rusak dan penerangan mati, serta mohon percepatan layanan {doc}."
            ents = {"items": None, "quantity": None, "amount_idr": None, "location": loc, "payment_method": None, "service_or_doc": doc}

        expected_obj = {
            "normalized_id": norm,
            "dialect": variety,
            "register": reg,
            "intent": intent,
            "entities": ents,
        }
        items.append(
            CodeSwitchItem(
                variety=variety,
                split=split,
                register=reg,
                raw_message=msg_map[variety],
                expected_json=expected_obj,
                scenario_tag=f"cs_{split}_{variety}_{intent}_{idx}",
            )
        )
    return items


# ---------------------------------------------------------------------------
# Task (d): Disjoint Grounded Regional-Language Q&A + Strict Abstention
# ---------------------------------------------------------------------------

def _make_kb_entry(
    kb_id: str,
    context: str,
    facts: list[str],
    q_stem: dict[str, str],
    a_stem: dict[str, str],
    uq_stem: dict[str, str],
) -> dict[str, Any]:
    return {
        "id": kb_id,
        "context": context,
        "facts": facts,
        "q_by_var": q_stem,
        "a_by_var": a_stem,
        "unanswerable_q_by_var": uq_stem,
    }


def _build_train_kb() -> list[dict[str, Any]]:
    """Build 12 distinct train-only KB entries across varied Indonesian public/UMKM policies."""
    base_specs = [
        (
            "kb_train_oss_nib",
            "Layanan OSS RBA Kabupaten {city} menerbitkan NIB untuk UMKM berisiko rendah secara gratis dalam waktu {days} hari kerja. Pemohon menyiapkan KTP elektronik dan klasifikasi KBLI.",
            ["gratis", "{days} hari kerja", "KTP elektronik"],
            ("Pira biaya ngurus NIB ing Kabupaten {city} lan pira suwene wektu rampunge?", "gratis tanpa pungutan ing Kabupaten {city} lan rampung {days} hari kerja kanthi KTP elektronik."),
            ("Sabaraha biaya ngurus NIB di Kabupaten {city} sareng sabaraha lami prosesna?", "gratis di Kabupaten {city} sarta rengse dina {days} hari kerja nganggo KTP elektronik."),
            ("Barapo biaya NIB di Kabupaten {city} jo barapo lamo salasainyo?", "gratis di Kabupaten {city} dan salasai dalam {days} hari kerja jo KTP elektronik."),
            ("Pira biaya NIB ring Kabupaten {city} lan pira sue prosesne?", "gratis ring Kabupaten {city} lan puput {days} hari kerja nganggen KTP elektronik."),
            ("Piga do biaya NIB di Kabupaten {city} jala sadia leleng prosesna?", "gratis di Kabupaten {city} jala sidung {days} hari kerja mamangke KTP elektronik."),
            ("Siyapa biaya NIB ri Kabupaten {city} na siyapa ettana?", "gratis ri Kabupaten {city} na purai {days} hari kerja pake KTP elektronik."),
            ("Barapa biaya NIB di Kabupaten {city} wan barapa lawasnya?", "gratis di Kabupaten {city} wan tuntung {days} hari kerja mamakai KTP elektronik."),
            ("Berapa biaya ngurus NIB di Kabupaten {city} dan butuh berapa lama?", "gratis di Kabupaten {city} dan selesai dalam {days} hari kerja pakai KTP elektronik."),
            "Nomor hotline darurat loket perizinan Kabupaten {city} iku pira?",
        ),
        (
            "kb_train_kur_mikro",
            "Program KUR Mikro Cabang {city} menyalurkan pembiayaan hingga Rp{plafon}.000.000 dengan suku bunga efektif {rate}% per tahun dan tenor maksimal {tenor} bulan tanpa agunan tambahan.",
            ["{rate}%", "Rp{plafon}.000.000", "{tenor} bulan"],
            ("Pinten bunga lan tenor maksimal KUR Mikro Cabang {city}?", "suku bunga {rate}% per tahun, plafon ngantos Rp{plafon}.000.000, lan tenor {tenor} bulan."),
            ("Sabaraha bunga sareng tenor maksimal KUR Mikro Cabang {city}?", "suku bunga {rate}% per tahun, plafon Rp{plafon}.000.000, sareng tenor {tenor} bulan."),
            ("Barapo bunga jo tenor maksimal KUR Mikro Cabang {city}?", "suku bunga {rate}% per tahun, plafon Rp{plafon}.000.000, jo tenor {tenor} bulan."),
            ("Pira bunga lan tenor maksimal KUR Mikro Cabang {city}?", "suku bunga {rate}% per tahun, plafon Rp{plafon}.000.000, lan tenor {tenor} bulan."),
            ("Piga bunga dohot tenor maksimal KUR Mikro Cabang {city}?", "bunga {rate}% per tahun, plafon Rp{plafon}.000.000, jala tenor {tenor} bulan."),
            ("Siyapa bunga na tenor maksimal KUR Mikro Cabang {city}?", "bunga {rate}% per tahun, plafon Rp{plafon}.000.000, na tenor {tenor} bulan."),
            ("Barapa bunga wan tenor maksimal KUR Mikro Cabang {city}?", "bunga {rate}% per tahun, plafon Rp{plafon}.000.000, wan tenor {tenor} bulan."),
            ("Berapa bunga per tahun dan maksimal tenor KUR Mikro Cabang {city}?", "bunga {rate}% per tahun dengan plafon Rp{plafon}.000.000 dan tenor {tenor} bulan."),
            "Tanggal pira jadwal pencairan dana KUR Cabang {city} wulan ngarep?",
        ),
        (
            "kb_train_qris_mdr",
            "Bank Indonesia wilayah {city} menerapkan tarif MDR QRIS usaha mikro sebesar 0% untuk transaksi sampai Rp{limit}.000 dan 0,3% di atas Rp{limit}.000.",
            ["0%", "0,3%", "Rp{limit}.000"],
            ("Pira tarif MDR QRIS wilayah {city} kanggo transaksi ngantos Rp{limit}.000 lan ing dhuwure?", "0% ngantos Rp{limit}.000 lan 0,3% ing dhuwur Rp{limit}.000 wonten ing {city}."),
            ("Sabaraha tarif MDR QRIS wilayah {city} pikeun transaksi dugi Rp{limit}.000 sareng di luhurna?", "0% dugi Rp{limit}.000 sareng 0,3% di luhur Rp{limit}.000 di {city}."),
            ("Barapo tarif MDR QRIS wilayah {city} sampai Rp{limit}.000 jo di atehnyo?", "0% sampai Rp{limit}.000 dan 0,3% di ateh Rp{limit}.000 di {city}."),
            ("Pira tarif MDR QRIS wilayah {city} ngantos Rp{limit}.000 lan ring duurne?", "0% ngantos Rp{limit}.000 lan 0,3% ring duurne Rp{limit}.000 ring {city}."),
            ("Piga tarif MDR QRIS wilayah {city} sahat tu Rp{limit}.000 dohot di ginjangna?", "0% sahat tu Rp{limit}.000 jala 0,3% di ginjang Rp{limit}.000 di {city}."),
            ("Siyapa tarif MDR QRIS wilayah {city} lettu Rp{limit}.000 na ri yase'na?", "0% lettu Rp{limit}.000 na 0,3% ri yase'na Rp{limit}.000 ri {city}."),
            ("Barapa tarif MDR QRIS wilayah {city} sampai Rp{limit}.000 wan di atasnya?", "0% sampai Rp{limit}.000 wan 0,3% di atas Rp{limit}.000 di {city}."),
            ("Berapa potongan MDR QRIS wilayah {city} sampai Rp{limit}.000 dan di atasnya?", "0% sampai Rp{limit}.000 dan 0,3% untuk transaksi di atas Rp{limit}.000 di {city}."),
            "Sapa jeneng kepala kantor bank penerbit QRIS ing {city}?",
        ),
        (
            "kb_train_pirt_reg",
            "Sertifikat SPP-IRT Dinas Kesehatan {city} berlaku {years} tahun dan diterbitkan lewat aplikasi SPPIRT setelah peserta lulus penyuluhan nilai minimal {score}.",
            ["{years} tahun", "SPPIRT", "{score}"],
            ("Pira suwene berlaku SPP-IRT ing {city} lan nilai minimal penyuluhan?", "berlaku {years} tahun liwat aplikasi SPPIRT kanthi nilai minimal {score} ing {city}."),
            ("Sabaraha lami berlaku SPP-IRT di {city} sareng peunteun minimal penyuluhan?", "berlaku {years} tahun dina aplikasi SPPIRT kalayan peunteun minimal {score} di {city}."),
            ("Barapo lamo berlaku SPP-IRT di {city} jo nilai minimal penyuluhan?", "berlaku {years} tahun malalui aplikasi SPPIRT jo nilai minimal {score} di {city}."),
            ("Pira sue berlaku SPP-IRT ring {city} lan nilai minimal penyuluhan?", "berlaku {years} tahun ring aplikasi SPPIRT antuk nilai minimal {score} ring {city}."),
            ("Sadia leleng berlaku SPP-IRT di {city} jala piga nilai minimal?", "berlaku {years} tahun marhite aplikasi SPPIRT dohot nilai minimal {score} di {city}."),
            ("Siyapa ettana berlaku SPP-IRT ri {city} na siyapa nilai minimal?", "berlaku {years} tahun ri aplikasi SPPIRT sibawa nilai minimal {score} ri {city}."),
            ("Barapa lawas berlaku SPP-IRT di {city} wan nilai minimal penyuluhan?", "berlaku {years} tahun liwat aplikasi SPPIRT lawan nilai minimal {score} di {city}."),
            ("Berapa tahun masa berlaku SPP-IRT di {city} dan nilai minimal kelulusannya?", "berlaku {years} tahun melalui aplikasi SPPIRT dengan nilai minimal {score} di {city}."),
            "Alamat lengkap laboratorium uji pangan paling cedhak ing {city} neng endi?",
        ),
    ]

    train_cities = [
        "Semarang", "Bandung", "Padang", "Denpasar", "Medan", "Makassar",
        "Banjarmasin", "Bekasi", "Surabaya", "Cirebon", "Pontianak", "Palembang",
        "Solo", "Magelang", "Pekalongan", "Tegal", "Banyuwangi", "Jember",
        "Kediri", "Madiun", "Bogor", "Sukabumi", "Cianjur", "Sumedang",
        "Subang", "Indramayu", "Bukittinggi", "Batusangkar", "Painan", "Pasaman",
        "Gianyar", "Klungkung", "Bangli", "Buleleng", "Tarutung", "Sidikalang",
        "Pangururan", "Siborongborong", "Watampone", "Bulukumba", "Pinrang", "Gowa",
        "Kandangan", "Barabai", "Batulicin", "Amuntai", "Depok", "Karawang",
    ]
    # Replace Pangururan for Tarutung-adjacent if needed; none of these overlap test locations!
    variants = [
        {
            "city": city,
            "days": str(1 + (i % 4)),
            "plafon": str(30 + (i * 5) % 70),
            "rate": str(5 + (i % 3)),
            "tenor": str(18 + (i % 5) * 6),
            "limit": str(100 + (i % 6) * 25),
            "years": str(3 + (i % 4)),
            "score": str(60 + (i % 5) * 5),
        }
        for i, city in enumerate(train_cities)
    ]

    entries: list[dict[str, Any]] = []
    var_keys = ["jawa", "sunda", "minang", "bali", "batak_toba", "bugis_makassar", "banjar", "betawi_cs"]
    prefixes = {
        "jawa": "Miturut konteks, ",
        "sunda": "Numutkeun konteks, ",
        "minang": "Manuruik konteks, ",
        "bali": "Manut konteks, ",
        "batak_toba": "Hombar tu konteks, ",
        "bugis_makassar": "Situru' konteks, ",
        "banjar": "Sasuai konteks, ",
        "betawi_cs": "Berdasarkan konteks, ",
    }

    for v_idx, v in enumerate(variants):
        spec = base_specs[v_idx % len(base_specs)]
        kb_id, ctx_t, facts_t = spec[0] + f"_{v['city'].lower()}", spec[1], spec[2]
        qa_pairs = spec[3:11]
        uq_t = spec[11]
        ctx = ctx_t.format(**v)
        facts = [f.format(**v) for f in facts_t]
        q_by_var = {}
        a_by_var = {}
        uq_by_var = {}
        for k, (q_t, a_t) in zip(var_keys, qa_pairs):
            q_by_var[k] = q_t.format(**v)
            a_by_var[k] = prefixes[k] + a_t.format(**v)
            uq_by_var[k] = uq_t.format(**v) + f" (kode berkas {v_idx + 101})"
        entries.append(_make_kb_entry(kb_id, ctx, facts, q_by_var, a_by_var, uq_by_var))
    return entries


_STATIC_KB: dict[str, list[dict[str, Any]]] = {
    "validation": [
        _make_kb_entry(
            "kb_val_halal_sehati",
            "Program SEHATI BPJPH memfasilitasi sertifikasi halal self-declare tanpa biaya bagi usaha mikro berbahan baku tidak kritis dengan pendampingan Pendamping PPH bersertifikat.",
            ["SEHATI", "tanpa biaya", "Pendamping PPH"],
            {
                "jawa": "Program apa sing nyedhiyakake sertifikasi halal gratis lan sapa pendampinge?",
                "sunda": "Program naon anu masihan sertifikasi halal gratis sareng saha pendampingna?",
                "minang": "Program apo nan mambari sertifikasi halal gratis jo sia pendampingnyo?",
                "bali": "Program napi sane ngicenin sertifikasi halal gratis lan sira pendampingne?",
                "batak_toba": "Program aha do na mangalehon sertifikasi halal gratis jala ise pendampingna?",
                "bugis_makassar": "Program aga mabbere sertifikasi halal gratis na niga pendampingna?",
                "banjar": "Program napa nang mambari sertifikasi halal gratis wan siapa pendampingnya?",
                "betawi_cs": "Program apa yang kasih sertifikasi halal gratis dan siapa pendampingnya?",
            },
            {
                "jawa": "Miturut konteks, fasilitas sertifikasi halal tanpa biaya yaiku program SEHATI BPJPH kanthi Pendamping PPH bersertifikat.",
                "sunda": "Numutkeun konteks, fasilitas sertifikasi halal tanpa biaya nyaeta program SEHATI BPJPH sareng Pendamping PPH bersertifikat.",
                "minang": "Manuruik konteks, fasilitas sertifikasi halal tanpa biaya tu program SEHATI BPJPH jo Pendamping PPH bersertifikat.",
                "bali": "Manut konteks, fasilitas sertifikasi halal tanpa biaya punika program SEHATI BPJPH antuk Pendamping PPH bersertifikat.",
                "batak_toba": "Hombar tu konteks, fasilitas sertifikasi halal tanpa biaya i ma program SEHATI BPJPH dohot Pendamping PPH bersertifikat.",
                "bugis_makassar": "Situru' konteks, fasilitas sertifikasi halal tanpa biaya iyanaritu program SEHATI BPJPH sibawa Pendamping PPH bersertifikat.",
                "banjar": "Sasuai konteks, fasilitas sertifikasi halal tanpa biaya itu program SEHATI BPJPH wan Pendamping PPH bersertifikat.",
                "betawi_cs": "Menurut konteks, program sertifikasi halal tanpa biaya adalah SEHATI BPJPH dengan Pendamping PPH bersertifikat.",
            },
            {k: f"Pira sisa kuota SEHATI ing provinsi saiki ({k})?" for k in ("jawa", "sunda", "minang", "bali", "batak_toba", "bugis_makassar", "banjar", "betawi_cs")},
        ),
        _make_kb_entry(
            "kb_val_bpjs_pbpu",
            "Peserta BPJS Kesehatan PBPU kelas 3 memiliki iuran total Rp42.000 per bulan dengan subsidi pemerintah Rp7.000 sehingga iuran mandiri peserta adalah Rp35.000 per bulan.",
            ["Rp35.000", "Rp7.000", "Rp42.000"],
            {
                "jawa": "Pira iuran saben wulan sing dibayar peserta PBPU kelas 3 sawise subsidi pemerintah?",
                "sunda": "Sabaraha iuran unggal bulan anu dibayar peserta PBPU kelas 3 saatos subsidi pamarentah?",
                "minang": "Barapo iuran bulanan peserta PBPU kelas 3 sasudah subsidi pamarintah?",
                "bali": "Pira iuran nyabran sasih peserta PBPU kelas 3 sasampun subsidi pemerintah?",
                "batak_toba": "Piga do iuran bulanan peserta PBPU kelas 3 dung adong subsidi pamarenta?",
                "bugis_makassar": "Siyapa iuran tungke' uleng peserta PBPU kelas 3 purana subsidi pamarenta?",
                "banjar": "Barapa iuran bulanan peserta PBPU kelas 3 imbah subsidi pamarintah?",
                "betawi_cs": "Berapa iuran bulanan peserta PBPU kelas 3 setelah subsidi pemerintah?",
            },
            {
                "jawa": "Miturut konteks, saking total Rp42.000 antuk subsidi Rp7.000 mula peserta PBPU kelas 3 mbayar Rp35.000 saben wulan.",
                "sunda": "Numutkeun konteks, tina total Rp42.000 kenging subsidi Rp7.000 janten peserta PBPU kelas 3 mayar Rp35.000 per bulan.",
                "minang": "Manuruik konteks, dari total Rp42.000 ado subsidi Rp7.000 sahinggo peserta PBPU kelas 3 mambayia Rp35.000 per bulan.",
                "bali": "Manut konteks, saking total Rp42.000 polih subsidi Rp7.000 dadosne peserta PBPU kelas 3 mayah Rp35.000 nyabran sasih.",
                "batak_toba": "Hombar tu konteks, sian Rp42.000 adong subsidi Rp7.000 gabe peserta PBPU kelas 3 manggarar Rp35.000 ganup bulan.",
                "bugis_makassar": "Situru' konteks, pole Rp42.000 engka subsidi Rp7.000 jaji peserta PBPU kelas 3 mabbayara' Rp35.000 tungke' uleng.",
                "banjar": "Sasuai konteks, matan Rp42.000 ada subsidi Rp7.000 jadi peserta PBPU kelas 3 mambayar Rp35.000 saban bulan.",
                "betawi_cs": "Berdasarkan konteks, dari total Rp42.000 dikurangi subsidi Rp7.000 maka peserta PBPU kelas 3 membayar Rp35.000 per bulan.",
            },
            {k: f"Jam pira buka loket BPJS dina Setu miturut cabang {k}?" for k in ("jawa", "sunda", "minang", "bali", "batak_toba", "bugis_makassar", "banjar", "betawi_cs")},
        ),
        _make_kb_entry(
            "kb_val_paspor_imigrasi",
            "Pembuatan paspor elektronik biasa di Kantor Imigrasi dikenakan tarif PNBP resmi Rp650.000 dengan masa berlaku maksimal 10 tahun bagi warga dewasa di atas 17 tahun.",
            ["Rp650.000", "10 tahun", "17 tahun"],
            {k: f"Berapa biaya PNBP paspor elektronik biasa dan masa berlakunya ({k})?" for k in ("jawa", "sunda", "minang", "bali", "batak_toba", "bugis_makassar", "banjar", "betawi_cs")},
            {k: "Berdasarkan konteks, biaya PNBP paspor elektronik biasa adalah Rp650.000 dengan masa berlaku 10 tahun bagi pemohon di atas 17 tahun." for k in ("jawa", "sunda", "minang", "bali", "batak_toba", "bugis_makassar", "banjar", "betawi_cs")},
            {k: f"Nomor antrean kuota M-Paspor esuk kanggo loket ({k}) pira?" for k in ("jawa", "sunda", "minang", "bali", "batak_toba", "bugis_makassar", "banjar", "betawi_cs")},
        ),
        _make_kb_entry(
            "kb_val_npwp_nik",
            "Pemadanan NIK menjadi NPWP bagi wajib pajak orang pribadi dilakukan secara daring melalui portal DJP Online tanpa biaya administrasi dan selesai seketika setelah validasi Dukcapil berhasil.",
            ["NIK", "DJP Online", "tanpa biaya"],
            {k: f"Kepriye cara pemadanan NIK dadi NPWP lan pira biayane ({k})?" for k in ("jawa", "sunda", "minang", "bali", "batak_toba", "bugis_makassar", "banjar", "betawi_cs")},
            {k: "Berdasarkan konteks, pemadanan NIK menjadi NPWP dilakukan daring melalui DJP Online tanpa biaya administrasi setelah validasi Dukcapil." for k in ("jawa", "sunda", "minang", "bali", "batak_toba", "bugis_makassar", "banjar", "betawi_cs")},
            {k: f"Sapa jeneng petugas pajak sing jaga loket verifikasi ({k})?" for k in ("jawa", "sunda", "minang", "bali", "batak_toba", "bugis_makassar", "banjar", "betawi_cs")},
        ),
        _make_kb_entry(
            "kb_val_kredit_ultra",
            "Pembiayaan Ultra Mikro (UMi) Pusat Investasi Pemerintah menyalurkan pinjaman maksimal Rp20.000.000 per debitur dengan pendampingan kelompok usaha oleh lembaga penyalur resmi.",
            ["Rp20.000.000", "Ultra Mikro", "pendampingan"],
            {k: f"Pira plafon maksimal pembiayaan Ultra Mikro UMi saben debitur ({k})?" for k in ("jawa", "sunda", "minang", "bali", "batak_toba", "bugis_makassar", "banjar", "betawi_cs")},
            {k: "Berdasarkan konteks, pembiayaan Ultra Mikro (UMi) menyalurkan maksimal Rp20.000.000 per debitur dengan pendampingan kelompok usaha resmi." for k in ("jawa", "sunda", "minang", "bali", "batak_toba", "bugis_makassar", "banjar", "betawi_cs")},
            {k: f"Bunga cicilan mingguan UMi kanggo pedagang pasar ({k}) pira persen?" for k in ("jawa", "sunda", "minang", "bali", "batak_toba", "bugis_makassar", "banjar", "betawi_cs")},
        ),
    ],
    "test": [
        _make_kb_entry(
            "kb_test_pajak_pp055",
            "Berdasarkan PP Nomor 55 Tahun 2022, wajib pajak orang pribadi UMKM memperoleh batas omzet tidak kena pajak hingga Rp500.000.000 per tahun; omzet di atas batas tersebut dikenakan PPh Final sebesar 0,5%.",
            ["Rp500.000.000", "0,5%"],
            {
                "jawa": "Pinten batas omzet bebas pajak kanggo UMKM pribadi lan tarif PPh Final yen ngliwati batas miturut aturan kasebut?",
                "sunda": "Sabaraha wates omzet bebas pajak pikeun UMKM pribadi sareng tarif PPh Final upami ngalangkungan wates dina aturan eta?",
                "minang": "Barapo bateh omzet bebas pajak untuak UMKM pribadi jo tarif PPh Final kok malabiahi bateh manuruik aturan tu?",
                "bali": "Pira wates omzet bebas pajak antuk UMKM pribadi lan tarif PPh Final yening langkung saking wates manut aturan punika?",
                "batak_toba": "Piga do batas omzet bebas pajak tu UMKM pribadi jala piga tarif PPh Final molo lobi sian batas i?",
                "bugis_makassar": "Siyapa bate' omzet bebas pajak untu' UMKM pribadi na tarif PPh Final ko labe'i pole bate' iyaro?",
                "banjar": "Barapa batas omzet bebas pajak gasan UMKM pribadi wan tarif PPh Final mun malabihi batas sasuai aturan itu?",
                "betawi_cs": "Berapa batas omzet bebas pajak UMKM perorangan dan tarif PPh Final kalau lewat batasnya sesuai aturan itu?",
            },
            {
                "jawa": "Miturut konteks PP Nomor 55 Tahun 2022, batas omzet bebas pajak UMKM pribadi inggih menika Rp500.000.000 saben tahun, dene omzet ing sanginggilipun dikenani PPh Final 0,5%.",
                "sunda": "Numutkeun konteks PP Nomor 55 Tahun 2022, wates omzet bebas pajak UMKM pribadi nyaeta Rp500.000.000 sataun, sarta bagian anu ngalangkunganana kenging PPh Final 0,5%.",
                "minang": "Manuruik konteks PP Nomor 55 Tahun 2022, bateh omzet bebas pajak UMKM pribadi adolah Rp500.000.000 satahun, dan di ateh bateh tu kanai PPh Final 0,5%.",
                "bali": "Manut konteks PP Nomor 55 Tahun 2022, wates omzet bebas pajak UMKM pribadi wantah Rp500.000.000 awarsa, lan omzet sane langkung keni PPh Final 0,5%.",
                "batak_toba": "Hombar tu konteks PP Nomor 55 Tahun 2022, batas omzet bebas pajak UMKM pribadi i ma Rp500.000.000 sataon, jala di ginjangna hona PPh Final 0,5%.",
                "bugis_makassar": "Situru' konteks PP Nomor 55 Tahun 2022, bate' omzet bebas pajak UMKM pribadi iyanaritu Rp500.000.000 sitaung, na labe'na nakenna PPh Final 0,5%.",
                "banjar": "Sasuai konteks PP Nomor 55 Tahun 2022, batas omzet bebas pajak UMKM pribadi yaitu Rp500.000.000 satahun, wan omzet di atasnya kana PPh Final 0,5%.",
                "betawi_cs": "Berdasarkan konteks PP Nomor 55 Tahun 2022, omzet hingga Rp500.000.000 per tahun bebas pajak bagi UMKM orang pribadi, sedangkan kelebihannya dikenai PPh Final 0,5%.",
            },
            {
                "jawa": "Pira denda keterlambatan lapor SPT Tahunan UMKM kanggo taun pajak iki?",
                "sunda": "Sabaraha denda telat lapor SPT Tahunan UMKM pikeun taun pajak ayeuna?",
                "minang": "Barapo dando talambek lapor SPT Tahunan UMKM untuak tahun pajak kini?",
                "bali": "Pira denda telat lapor SPT Tahunan UMKM antuk warsa pajak mangkin?",
                "batak_toba": "Piga do denda tarlambat lapor SPT Tahunan UMKM tu taon pajak saonari?",
                "bugis_makassar": "Siyapa danda tallang lapor SPT Tahunan UMKM ri taung pajak makkokkoe?",
                "banjar": "Barapa danda talambat lapor SPT Tahunan UMKM gasan tahun pajak wayah ini?",
                "betawi_cs": "Berapa nominal denda telat lapor SPT Tahunan UMKM tahun ini?",
            },
        ),
        _make_kb_entry(
            "kb_test_ekspor_lpei",
            "Fasilitas Pembiayaan Ekspor LPEI memfasilitasi koperasi kerajinan lokal dengan plafon modal kerja hingga Rp2.000.000.000 bagi koperasi yang memiliki kontrak pembelian luar negeri dan akta badan hukum.",
            ["Rp2.000.000.000", "kontrak pembelian luar negeri", "akta badan hukum"],
            {
                "jawa": "Pira plafon pembiayaan LPEI lan apa syarat utama kanggo koperasi kerajinan lokal?",
                "sunda": "Sabaraha plafon pembiayaan LPEI sareng naon sarat utama pikeun koperasi karajinan lokal?",
                "minang": "Barapo plafon pembiayaan LPEI jo apo syarat utamo untuak koperasi karajinan lokal?",
                "bali": "Pira plafon pembiayaan LPEI lan napi syarat utama antuk koperasi kerajinan lokal?",
                "batak_toba": "Piga do plafon pembiayaan LPEI jala aha syarat utama tu koperasi kerajinan lokal?",
                "bugis_makassar": "Siyapa plafon pembiayaan LPEI na aga syara' utamana untu' koperasi kerajinan lokal?",
                "banjar": "Barapa plafon pembiayaan LPEI wan napa syarat utama gasan koperasi karajinan lokal?",
                "betawi_cs": "Berapa batas plafon pembiayaan LPEI dan apa syarat utama buat koperasi kerajinan lokal?",
            },
            {
                "jawa": "Miturut konteks, LPEI nyedhiyakake plafon ngantos Rp2.000.000.000 kanthi syarat koperasi nduweni kontrak pembelian luar negeri lan akta badan hukum.",
                "sunda": "Numutkeun konteks, LPEI nyayogikeun plafon dugi Rp2.000.000.000 kalayan sarat koperasi ngagaduhan kontrak pembelian luar negeri sareng akta badan hukum.",
                "minang": "Manuruik konteks, LPEI manyadiokan plafon sampai Rp2.000.000.000 jo syarat koperasi alah punyo kontrak pembelian luar negeri sarato akta badan hukum.",
                "bali": "Manut konteks, LPEI nyediayang plafon ngantos Rp2.000.000.000 antuk syarat koperasi madue kontrak pembelian luar negeri miwah akta badan hukum.",
                "batak_toba": "Hombar tu konteks, LPEI paradehon plafon sahat tu Rp2.000.000.000 molo koperasi nunga marnampuna kontrak pembelian luar negeri dohot akta badan hukum.",
                "bugis_makassar": "Situru' konteks, LPEI passadia plafon lettu Rp2.000.000.000 ko koperasi engkana kontrak pembelian luar negeri na akta badan hukum.",
                "banjar": "Sasuai konteks, LPEI manyadiaakan plafon sampai Rp2.000.000.000 lawan syarat koperasi baisi kontrak pembelian luar negeri wan akta badan hukum.",
                "betawi_cs": "Sesuai konteks, plafon pembiayaan ekspor LPEI hingga Rp2.000.000.000 dengan syarat koperasi memiliki kontrak pembelian luar negeri dan akta badan hukum.",
            },
            {
                "jawa": "Pira persen potongan biaya pengiriman kontainer pelabuhan kanggo anggota koperasi?",
                "sunda": "Sabaraha persen diskon biaya pengiriman kontainer pelabuhan pikeun anggota koperasi?",
                "minang": "Barapo persen potongan biaya pangiriman kontainer palabuahan untuak anggota koperasi?",
                "bali": "Pira persen potongan biaya pengiriman kontainer pelabuhan antuk anggota koperasi?",
                "batak_toba": "Piga persen potongan biaya pengiriman kontainer pelabuhan tu anggota koperasi?",
                "bugis_makassar": "Siyapa persen potongan biaya pengiriman kontainer pelabuhan untu' anggota koperasi?",
                "banjar": "Barapa persen potongan biaya pangiriman kontainer palbuhan gasan anggota koperasi?",
                "betawi_cs": "Berapa persen diskon biaya kirim kontainer pelabuhan khusus anggota koperasi?",
            },
        ),
        _make_kb_entry(
            "kb_test_haki_merek",
            "Direktorat Jenderal Kekayaan Intelektual menetapkan tarif khusus pendaftaran merek dagang UMKM sebesar Rp500.000 per kelas apabila melampirkan surat keterangan usaha mikro, berlaku selama 10 tahun.",
            ["Rp500.000", "10 tahun"],
            {
                "jawa": "Pira biaya daftar merek UMKM lan pira suwene masa perlindungane miturut konteks?",
                "sunda": "Sabaraha biaya daptar merek UMKM sareng sabaraha lami masa perlindunganna numutkeun konteks?",
                "minang": "Barapo biaya daftar merek UMKM jo barapo lamo maso perlindungannyo manuruik konteks?",
                "bali": "Pira biaya daftar merek UMKM lan pira sue masa perlindungannyane manut konteks?",
                "batak_toba": "Piga do biaya mendaftar merek UMKM jala sadia leleng masa perlindunganna hombar tu konteks?",
                "bugis_makassar": "Siyapa biaya daftar merek UMKM na siyapa ettana masa perlindunganna situru' konteks?",
                "banjar": "Barapa biaya daftar merek UMKM wan barapa lawas masa perlindungannya sasuai konteks?",
                "betawi_cs": "Berapa biaya daftar merek buat UMKM dan berapa lama masa berlakunya sesuai konteks?",
            },
            {
                "jawa": "Miturut konteks, biaya pendaftaran merek UMKM inggih menika Rp500.000 per kelas kanthi lampiran surat keterangan usaha mikro lan masa berlaku 10 tahun.",
                "sunda": "Numutkeun konteks, biaya pendaftaran merek UMKM nyaeta Rp500.000 per kelas kalayan surat keterangan usaha mikro sareng masa berlaku 10 tahun.",
                "minang": "Manuruik konteks, biaya pendaftaran merek UMKM adolah Rp500.000 per kelas jo surat keterangan usaha mikro sarato berlaku salamo 10 tahun.",
                "bali": "Manut konteks, biaya pendaftaran merek UMKM inggih punika Rp500.000 per kelas antuk surat keterangan usaha mikro lan berlaku 10 tahun.",
                "batak_toba": "Hombar tu konteks, biaya pendaftaran merek UMKM i ma Rp500.000 per kelas mamangke surat keterangan usaha mikro jala berlaku 10 tahun.",
                "bugis_makassar": "Situru' konteks, biaya pendaftaran merek UMKM iyanaritu Rp500.000 per kelas sibawa surat keterangan usaha mikro na berlaku 10 tahun.",
                "banjar": "Sasuai konteks, biaya pendaftaran merek UMKM yaitu Rp500.000 per kelas lawan surat keterangan usaha mikro wan berlaku 10 tahun.",
                "betawi_cs": "Berdasarkan konteks, tarif daftar merek UMKM adalah Rp500.000 per kelas dengan syarat surat keterangan usaha mikro dan masa berlaku 10 tahun.",
            },
            {
                "jawa": "Tanggal pira jadwal sidang mediasi sengketa merek ing pengadilan niaga?",
                "sunda": "Tanggal sabaraha jadwal sidang mediasi sengketa merek di pangadilan niaga?",
                "minang": "Tanggal barapo jadwal sidang mediasi sengketa merek di pangadilan niago?",
                "bali": "Tanggal pira jadwal sidang mediasi sengketa merek ring pengadilan niaga?",
                "batak_toba": "Tanggal piga do jadwal sidang mediasi sengketa merek di pengadilan niaga?",
                "bugis_makassar": "Tanggal siyapa jadwal sidang mediasi sengketa merek ri pengadilan niaga?",
                "banjar": "Tanggal barapa jadwal sidang mediasi sengketa merek di pangadilan niaga?",
                "betawi_cs": "Tanggal berapa jadwal sidang mediasi sengketa merek di pengadilan niaga?",
            },
        ),
        _make_kb_entry(
            "kb_test_tkdn_ik",
            "Sertifikasi TKDN Industri Kecil (TKDN IK) Kementerian Perindustrian diproses gratis melalui akun SIINas dalam waktu maksimal 5 hari kerja dengan verifikasi mandiri komponen lokal.",
            ["SIINas", "5 hari kerja"],
            {
                "jawa": "Liwat sistem apa lan pira dina rampunge pengurusan TKDN Industri Kecil miturut konteks?",
                "sunda": "Ngalangkungan sistem naon sareng sabaraha dinten rengsena TKDN Industri Kecil numutkeun konteks?",
                "minang": "Malalui sistem apo jo barapo hari salasainyo pangurusan TKDN Industri Kecil manuruik konteks?",
                "bali": "Melarapan antuk sistem napi lan pira rahina puputne TKDN Industri Kecil manut konteks?",
                "batak_toba": "Marhite sistem aha dohot sadia ari sidungna TKDN Industri Kecil hombar tu konteks?",
                "bugis_makassar": "Pole sistem aga na siyapa essona purai TKDN Industri Kecil situru' konteks?",
                "banjar": "Malalui sistem napa wan barapa hari tuntungnya TKDN Industri Kecil sasuai konteks?",
                "betawi_cs": "Lewat sistem apa dan berapa hari kerja proses TKDN Industri Kecil sesuai konteks?",
            },
            {
                "jawa": "Miturut konteks, TKDN Industri Kecil diproses gratis liwat akun SIINas maksimal 5 hari kerja.",
                "sunda": "Numutkeun konteks, TKDN Industri Kecil diproses gratis ngalangkungan akun SIINas maksimal 5 hari kerja.",
                "minang": "Manuruik konteks, TKDN Industri Kecil diproses gratis malalui akun SIINas maksimal 5 hari kerja.",
                "bali": "Manut konteks, TKDN Industri Kecil kaproses gratis ring akun SIINas maksimal 5 hari kerja.",
                "batak_toba": "Hombar tu konteks, TKDN Industri Kecil diproses gratis marhite akun SIINas maksimal 5 hari kerja.",
                "bugis_makassar": "Situru' konteks, TKDN Industri Kecil riproses gratis ri akun SIINas maksimal 5 hari kerja.",
                "banjar": "Sasuai konteks, TKDN Industri Kecil diproses gratis malalui akun SIINas maksimal 5 hari kerja.",
                "betawi_cs": "Berdasarkan konteks, TKDN Industri Kecil diproses gratis melalui akun SIINas paling lama 5 hari kerja.",
            },
            {
                "jawa": "Pira persen bobot komponen impor maksimal sing diidinake ing peraturan kasebut?",
                "sunda": "Sabaraha persen bobot komponen impor maksimal anu diidinan dina aturan eta?",
                "minang": "Barapo persen bobot komponen impor maksimal nan dibuliahkan dalam aturan tu?",
                "bali": "Pira persen bobot komponen impor maksimal sane kalugra ring aturan punika?",
                "batak_toba": "Piga persen bobot komponen impor maksimal na diloas di aturan i?",
                "bugis_makassar": "Siyapa persen bobot komponen impor maksimal ripallolongi ri aturan iyaro?",
                "banjar": "Barapa persen bobot komponen impor maksimal nang dibulihakan di aturan itu?",
                "betawi_cs": "Berapa persen batas maksimal komponen impor yang dibolehkan sesuai aturan itu?",
            },
        ),
        _make_kb_entry(
            "kb_test_koperasi_lpdb",
            "Lembaga Pengelola Dana Bergulir (LPDB-KUMKM) menyalurkan pinjaman modal kerja koperasi primer dengan jasa layanan 4,5% per tahun serta jangka waktu pengembalian hingga 60 bulan.",
            ["4,5%", "60 bulan"],
            {
                "jawa": "Pira jasa layanan lan jangka waktu pengembalian pinjaman LPDB-KUMKM kasebut?",
                "sunda": "Sabaraha jasa layanan sareng jangka waktu mulangkeun pinjaman LPDB-KUMKM eta?",
                "minang": "Barapo jaso layanan jo jangko wakatu pangambalian pinjaman LPDB-KUMKM tu?",
                "bali": "Pira jasa layanan lan jangka waktu pangulihan pinjaman LPDB-KUMKM punika?",
                "batak_toba": "Piga do jasa layanan dohot tingki pangembalion pinjaman LPDB-KUMKM i?",
                "bugis_makassar": "Siyapa jasa layanan na ettana pangembalian pinjaman LPDB-KUMKM iyaro?",
                "banjar": "Barapa jasa layanan wan jangka waktu pambalikan pinjaman LPDB-KUMKM itu?",
                "betawi_cs": "Berapa tarif jasa layanan dan maksimal tenor pengembalian LPDB-KUMKM ini?",
            },
            {
                "jawa": "Miturut konteks, LPDB-KUMKM netepake jasa layanan 4,5% per tahun kanthi jangka waktu pengembalian ngantos 60 bulan.",
                "sunda": "Numutkeun konteks, LPDB-KUMKM netepkeun jasa layanan 4,5% per tahun kalayan jangka waktu dugi 60 bulan.",
                "minang": "Manuruik konteks, LPDB-KUMKM manatapkan jaso layanan 4,5% per tahun jo jangko wakatu sampai 60 bulan.",
                "bali": "Manut konteks, LPDB-KUMKM netepang jasa layanan 4,5% per tahun lan jangka waktu ngantos 60 bulan.",
                "batak_toba": "Hombar tu konteks, LPDB-KUMKM manontuhon jasa layanan 4,5% per tahun sahat tu 60 bulan.",
                "bugis_makassar": "Situru' konteks, LPDB-KUMKM patettong jasa layanan 4,5% per tahun lettu 60 bulan.",
                "banjar": "Sasuai konteks, LPDB-KUMKM manatapkan jasa layanan 4,5% per tahun wan jangka waktu sampai 60 bulan.",
                "betawi_cs": "Berdasarkan konteks, LPDB-KUMKM menetapkan jasa layanan 4,5% per tahun dengan tenor pengembalian hingga 60 bulan.",
            },
            {
                "jawa": "Pira biaya notaris pengikatan akta perjanjian ing kantor pusat LPDB?",
                "sunda": "Sabaraha biaya notaris akta perjanjian di kantor pusat LPDB?",
                "minang": "Barapo biaya notaris akta perjanjian di kantua pusek LPDB?",
                "bali": "Pira biaya notaris akta perjanjian ring kantor pusat LPDB?",
                "batak_toba": "Piga biaya notaris akta perjanjian di kantor pusat LPDB?",
                "bugis_makassar": "Siyapa biaya notaris akta perjanjian ri kantor pusat LPDB?",
                "banjar": "Barapa biaya notaris akta perjanjian di kantor pusat LPDB?",
                "betawi_cs": "Berapa biaya notaris buat tanda tangan akta di kantor pusat LPDB?",
            },
        ),
        _make_kb_entry(
            "kb_test_bina_umk_sni",
            "Program Bina UMK BSN memberikan pembinaan sertifikasi SNI gratis bagi usaha kecil beromzet di bawah Rp1.000.000.000 per tahun selama memenuhi standar mutu pengujian produk.",
            ["SNI", "Rp1.000.000.000"],
            {
                "jawa": "Syarat omzet pira supaya usaha cilik entuk pembinaan SNI gratis saka BSN?",
                "sunda": "Sabaraha wates omzet supaya usaha leutik kenging pembinaan SNI gratis ti BSN?",
                "minang": "Barapo bateh omzet supayo usaho ketek mandapek pembinaan SNI gratis dari BSN?",
                "bali": "Pira wates omzet mangda usaha alit polih pembinaan SNI gratis saking BSN?",
                "batak_toba": "Piga batas omzet asa usaha metmet dapot pembinaan SNI gratis sian BSN?",
                "bugis_makassar": "Siyapa bate' omzet ko usaha biccu' lolongang pembinaan SNI gratis pole BSN?",
                "banjar": "Barapa batas omzet supaya usaha halus dapat pembinaan SNI gratis matan BSN?",
                "betawi_cs": "Berapa batas omzet usaha kecil biar dapat pembinaan SNI gratis dari BSN?",
            },
            {
                "jawa": "Miturut konteks, pembinaan SNI gratis dening Bina UMK BSN dipunparingake kanggo usaha cilik kanthi omzet ing ngisor Rp1.000.000.000 saben tahun.",
                "sunda": "Numutkeun konteks, pembinaan SNI gratis Bina UMK BSN dipasihkeun ka usaha leutik anu omzetna di handap Rp1.000.000.000 sataun.",
                "minang": "Manuruik konteks, pembinaan SNI gratis Bina UMK BSN dibarikan ka usaho ketek baomzet di bawah Rp1.000.000.000 satahun.",
                "bali": "Manut konteks, pembinaan SNI gratis Bina UMK BSN kaicen ring usaha alit beromzet ring sor Rp1.000.000.000 awarsa.",
                "batak_toba": "Hombar tu konteks, pembinaan SNI gratis Bina UMK BSN dilehon tu usaha metmet na beromzet di toru ni Rp1.000.000.000 sataon.",
                "bugis_makassar": "Situru' konteks, pembinaan SNI gratis Bina UMK BSN ribereang ri usaha biccu' omzetna ri yawa Rp1.000.000.000 sitaung.",
                "banjar": "Sasuai konteks, pembinaan SNI gratis Bina UMK BSN dibarikan gasan usaha halus baomzet di bawah Rp1.000.000.000 satahun.",
                "betawi_cs": "Berdasarkan konteks, program Bina UMK BSN memberi pembinaan SNI gratis bagi usaha kecil beromzet di bawah Rp1.000.000.000 per tahun.",
            },
            {
                "jawa": "Kapan tanggal penutupan pendaftaran gelombang katelu Bina UMK taun ngarep?",
                "sunda": "Iraha tanggal tutup pendaptaran gelombang katilu Bina UMK taun payun?",
                "minang": "Bilo tanggal panutupan pendaftaran gelombang katigo Bina UMK tahun muko?",
                "bali": "Pidan tanggal penutupan pendaftaran gelombang katiga Bina UMK warsa arep?",
                "batak_toba": "Andigan tanggal tutup pendaftaran gelombang patoluhon Bina UMK taon na ro?",
                "bugis_makassar": "Uppanna tanggal tutup pendaftaran gelombang katellu Bina UMK taung riolo?",
                "banjar": "Bila tanggal tutup pendaftaran gelombang katiga Bina UMK tahun hadapan?",
                "betawi_cs": "Kapan tanggal penutupan pendaftaran Bina UMK batch ketiga tahun depan?",
            },
        ),
        _make_kb_entry(
            "kb_test_jkk_bpu",
            "Jaminan Kecelakaan Kerja (JKK) dan Jaminan Kematian (JKM) bagi pekerja mandiri sektor informal memiliki iuran mulai Rp16.800 per bulan dengan manfaat santunan kematian sebesar Rp42.000.000.",
            ["Rp16.800", "Rp42.000.000"],
            {
                "jawa": "Pira iuran saben wulan lan santunan kematian program JKK-JKM kanggo pekerja mandiri?",
                "sunda": "Sabaraha iuran unggal bulan sareng santunan kematian program JKK-JKM kanggo pekerja mandiri?",
                "minang": "Barapo iuran bulanan jo santunan kematian program JKK-JKM untuak pekerja mandiri?",
                "bali": "Pira iuran nyabran sasih lan santunan kematian program JKK-JKM antuk pekerja mandiri?",
                "batak_toba": "Piga iuran bulanan dohot santunan kematian program JKK-JKM tu pekerja mandiri?",
                "bugis_makassar": "Siyapa iuran tungke' uleng na santunan kematian program JKK-JKM untu' pekerja mandiri?",
                "banjar": "Barapa iuran bulanan wan santunan kematian program JKK-JKM gasan pekerja mandiri?",
                "betawi_cs": "Berapa iuran per bulan dan santunan kematian JKK-JKM buat pekerja mandiri informal?",
            },
            {
                "jawa": "Miturut konteks, iuran JKK-JKM pekerja mandiri wiwit Rp16.800 saben wulan kanthi santunan kematian Rp42.000.000.",
                "sunda": "Numutkeun konteks, iuran JKK-JKM pekerja mandiri ngawitan Rp16.800 per bulan kalayan santunan kematian Rp42.000.000.",
                "minang": "Manuruik konteks, iuran JKK-JKM pekerja mandiri mulai Rp16.800 per bulan jo santunan kematian Rp42.000.000.",
                "bali": "Manut konteks, iuran JKK-JKM pekerja mandiri ngawit Rp16.800 nyabran sasih antuk santunan kematian Rp42.000.000.",
                "batak_toba": "Hombar tu konteks, iuran JKK-JKM pekerja mandiri mulai Rp16.800 per bulan dohot santunan kematian Rp42.000.000.",
                "bugis_makassar": "Situru' konteks, iuran JKK-JKM pekerja mandiri mulai Rp16.800 tungke' uleng sibawa santunan kematian Rp42.000.000.",
                "banjar": "Sasuai konteks, iuran JKK-JKM pekerja mandiri mulai Rp16.800 saban bulan lawan santunan kematian Rp42.000.000.",
                "betawi_cs": "Berdasarkan konteks, iuran JKK-JKM pekerja mandiri mulai Rp16.800 per bulan dengan santunan kematian sebesar Rp42.000.000.",
            },
            {
                "jawa": "Syarat umur maksimal pendaftaran peserta mandiri ing kantor cabang iku pira?",
                "sunda": "Sabaraha wates umur maksimal daptar peserta mandiri di kantor cabang?",
                "minang": "Barapo bateh umua maksimal daftar peserta mandiri di kantua cabang?",
                "bali": "Pira wates yusa maksimal daftar peserta mandiri ring kantor cabang?",
                "batak_toba": "Piga batas umur maksimal mendaftar peserta mandiri di kantor cabang?",
                "bugis_makassar": "Siyapa bate' umuru' maksimal daftar peserta mandiri ri kantor cabang?",
                "banjar": "Barapa batas umur maksimal daftar peserta mandiri di kantor cabang?",
                "betawi_cs": "Berapa batas usia maksimal buat daftar peserta mandiri di kantor cabang?",
            },
        ),
    ],
}


def generate_grounded_qa_items(split: str, variety: str, count: int) -> list[GroundedQAItem]:
    """Generate split-disjoint grounded regional QA items (60% answerable, 40% strict abstention)."""
    kb_list = _build_train_kb() if split == "train" else _STATIC_KB[split]
    items: list[GroundedQAItem] = []
    abstain_count = max(1, round(count * 0.4))
    answer_count = count - abstain_count

    # For answerable items iterate over kb_list[:answer_count] (no repeated question per KB!),
    # and for abstention items iterate backwards or from distinct indices so every QA pair is unique.
    for idx in range(answer_count):
        kb = kb_list[idx % len(kb_list)]
        reg = "krama_inggil" if variety == "jawa" else ("lemes" if variety == "sunda" else "polite")
        items.append(
            GroundedQAItem(
                variety=variety,
                split=split,
                register=reg,
                context=kb["context"],
                question=kb["q_by_var"][variety],
                answer=kb["a_by_var"][variety],
                expect_abstain=False,
                required_facts=list(kb["facts"]),
                context_id=kb["id"],
            )
        )

    for idx in range(abstain_count):
        kb = kb_list[(len(kb_list) - 1 - idx) % len(kb_list)]
        reg = "krama_inggil" if variety == "jawa" else ("lemes" if variety == "sunda" else "polite")
        items.append(
            GroundedQAItem(
                variety=variety,
                split=split,
                register=reg,
                context=kb["context"],
                question=kb["unanswerable_q_by_var"][variety],
                answer=ABSTENTION_MARKER,
                expect_abstain=True,
                required_facts=[],
                context_id=kb["id"],
            )
        )
    return items
