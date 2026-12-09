/* NusaDialek-4B v1.0 Interactive Playground (Register Converter, Code-Switch JSON + NusaStack RAG & Eval Explorer) */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const VARIETY_NAMES = {
    jawa: "Jawa (Ngoko & Krama Inggil)",
    sunda: "Sunda (Loma & Lemes)",
    minang: "Minangkabau",
    bali: "Bali",
    batak_toba: "Batak Toba",
    bugis_makassar: "Bugis/Makassar",
    banjar: "Banjar",
    betawi_cs: "Betawi & Urban CS",
  };

  const REG_PRESETS = {
    jawa_ngoko_krama_honor: "Bapak wis mangan sega pecel esuk iki sadurunge lunga menyang balai desa.",
    jawa_ngoko_krama_self: "Aku durung bisa teka menyang kantor amarga isih lara.",
    jawa_krama_ngoko: "Panjenengan sampun dhahar sekul pecel enjang menika saderengipun tindak dhateng balai desa.",
    sunda_loma_lemes_other: "Pa RW geus dahar sate hayam isuk ieu samemeh indit ka balai desa.",
    sunda_loma_lemes_self: "Urang teu acan meuli obat sabab duitna kurang, hampura pisan.",
    sunda_lemes_loma: "Anjeun parantos mulih ti pasar? Hatur nuhun pisan parantos maparin warta ka abdi.",
  };

  const CS_PRESETS = {
    jawa: "Mas, kula arep takon syarat pengajuan modal usaha KUR 15jt kanggo dagangan kopi arabika gayo ing Malang.",
    sunda: "Teh, abdi parantos mayar 275rb nganggo QRIS BCA kanggo mesen rendang daging kemasan 11 pak ka Garut, mangga diparios.",
    minang: "Mamak, ambo nio batanyo syarat mangajuan modal KUR 1,75jt untuak usaho kopi liberika jambi di Payakumbuh.",
    bali: "Bli, tiang jagi pesan minyak kayu putih buru 6 botol kirim ka Singaraja, pira totalne yening aji 275rb?",
    batak_toba: "Lae, pesan jo amplang tenggiri 20 bungkus tu Balige, piga do total arga molo 850rb?",
    bugis_makassar: "Daeng, kurirna de'pa narapi ri Parepare, pakete rendang daging kemasan 11 pak pura dibayara' pake transfer BSI uppanna lettu?",
    banjar: "Ka, maurus surat izin usaha mikro gasan UMKM amplang tenggiri di Martapura napa haja syaratnya wan adakah biaya 275rb?",
    betawi_cs: "Bang, gue mau order kopi liberika jambi 14 bungkus kirim ke Tangerang, totalnya jadi berapa ya kalo budget 850rb via QRIS BCA?",
  };

  const JAWA_HONOR = {
    kowe: "panjenengan", sampeyan: "panjenengan", mangan: "dhahar", turu: "sare",
    lunga: "tindak", teka: "rawuh", mulih: "kondur", ngomong: "ngendika",
    ndelok: "mriksani", tuku: "mundhut", weneh: "paring", nggawa: "ngasta",
    duwe: "kagungan", lara: "gerah", lungguh: "pinarak", omah: "dalem",
  };
  const JAWA_SELF = {
    aku: "kula", mangan: "nedha", turu: "tilem", lunga: "kesah",
    teka: "dugi", mulih: "wangsul", ngomong: "matur", takon: "nyuwun pirsa",
    ndelok: "ningali", tuku: "tumbas", weneh: "caos", nggawa: "bekta",
    duwe: "gadhah", lara: "sakit",
  };
  const JAWA_GENERAL = {
    ora: "mboten", wis: "sampun", durung: "dereng", arep: "badhe", isih: "taksih",
    karo: "kaliyan", menyang: "dhateng", ing: "wonten ing", neng: "wonten ing",
    saka: "saking", kanggo: "kangge", iki: "menika", kuwi: "menika",
    piye: "kados pundi", pira: "pinten", dhuwit: "arta", sega: "sekul",
    banyu: "toya", esuk: "enjang", awan: "siang", sore: "sonten",
    sadurunge: "saderengipun", amarga: "amargi", bisa: "saged", sepurane: "nyuwun pangapunten",
  };

  const SUNDA_OTHER = {
    maneh: "anjeun", sia: "salira", dahar: "tuang", sare: "kulem",
    indit: "angkat", datang: "sumping", balik: "mulih", ngomong: "sasauran",
    meuli: "ngagaleuh", mere: "maparin", mawa: "nyandak", gering: "teu damang",
    imah: "bumi",
  };
  const SUNDA_SELF = {
    urang: "abdi", kuring: "simkuring", dahar: "neda", sare: "mondok",
    indit: "mios", datang: "dongkap", balik: "wangsul", ngomong: "nyarios",
    meuli: "meser", mere: "masihan", mawa: "ngabantun", gering: "udur",
    nanya: "naros",
  };
  const SUNDA_GENERAL = {
    teu: "henteu", geus: "parantos", rek: "bade", keur: "nuju",
    jeung: "sareng", pikeun: "kanggo", loba: "seueur", alus: "sae",
    duit: "artos", isuk: "enjing", beurang: "siang", sore: "sonten",
    samemeh: "sateuacan", sabab: "kumargi", hampura: "hapunten",
    nuhun: "hatur nuhun", heueuh: "sumuhun",
  };

  function preserveCase(src, repl) {
    if (!src) return repl;
    if (src[0] === src[0].toUpperCase() && src[0] !== src[0].toLowerCase()) {
      return repl[0].toUpperCase() + repl.slice(1);
    }
    return repl;
  }

  function convertRegister(text, mode) {
    const tokens = text.match(/[A-Za-z0-9'-]+|[^\w\s]|\s+/g) || [];
    const hits = [];
    const out = tokens.map((tok) => {
      const low = tok.toLowerCase();
      let mapped = null;
      if (mode === "jawa_ngoko_krama_honor") {
        mapped = JAWA_HONOR[low] || (low === "aku" ? "kula" : null) || JAWA_GENERAL[low];
      } else if (mode === "jawa_ngoko_krama_self") {
        mapped = JAWA_SELF[low] || JAWA_GENERAL[low];
      } else if (mode === "jawa_krama_ngoko") {
        for (const dict of [JAWA_HONOR, JAWA_SELF, JAWA_GENERAL]) {
          for (const [k, v] of Object.entries(dict)) {
            if (v === low) { mapped = k; break; }
          }
          if (mapped) break;
        }
      } else if (mode === "sunda_loma_lemes_other") {
        mapped = SUNDA_OTHER[low] || (low === "urang" ? "abdi" : null) || SUNDA_GENERAL[low];
      } else if (mode === "sunda_loma_lemes_self") {
        mapped = SUNDA_SELF[low] || SUNDA_GENERAL[low];
      } else if (mode === "sunda_lemes_loma") {
        for (const dict of [SUNDA_OTHER, SUNDA_SELF, SUNDA_GENERAL]) {
          for (const [k, v] of Object.entries(dict)) {
            if (v === low) { mapped = k; break; }
          }
          if (mapped) break;
        }
      }
      if (mapped) {
        const res = preserveCase(tok, mapped);
        hits.push(`${tok} → ${res}`);
        return res;
      }
      return tok;
    });
    return { text: out.join(""), hits };
  }

  function parseIdr(raw) {
    const m = raw.match(/(?:rp\.?\s*)?(\d+(?:[.,]\d+)*)\s*(juta|jt|ribu|rb|k)?\b/i);
    if (!m) return null;
    const unit = (m[2] || "").toLowerCase();
    const num = m[1];
    if (unit === "juta" || unit === "jt") return Math.round(parseFloat(num.replace(",", ".")) * 1_000_000);
    if (unit === "ribu" || unit === "rb" || unit === "k") return Math.round(parseFloat(num.replace(",", ".")) * 1_000);
    return parseInt(num.replace(/\./g, ""), 10) || null;
  }

  function normalizeToNusaStackJson(raw, hintDialect) {
    const low = raw.toLowerCase();
    let dialect = hintDialect;
    if (/\b(gue|lu|kaga|udah|gimana)\b/.test(low)) dialect = "betawi_cs";
    else if (/\b(kula|panjenengan|ngoko|arep|karo|menyang)\b/.test(low)) dialect = "jawa";
    else if (/\b(abdi|parantos|bade|sareng|kumargi|teh,)\b/.test(low)) dialect = "sunda";
    else if (/\b(ambo|nio|untuak|baa|harago)\b/.test(low)) dialect = "minang";
    else if (/\b(tiang|jagi|pira|ring|antuk)\b/.test(low)) dialect = "bali";
    else if (/\b(lae|amang|piga|do|marhite)\b/.test(low)) dialect = "batak_toba";
    else if (/\b(daeng|puang|tabe|melo'ka|siyapa)\b/.test(low)) dialect = "bugis_makassar";
    else if (/\b(ulun|pian|handak|gasan|barapa)\b/.test(low)) dialect = "banjar";

    let intent = "umkm_order_pricing";
    if (/\b(kur|modal|pinjaman)\b/.test(low)) intent = "umkm_financing_kur";
    else if (/\b(transfer|bayar|mayar|garar|kubayara)\b/.test(low)) intent = "umkm_payment_confirmation";
    else if (/\b(nib|izin|halal|pirt|domisili)\b/.test(low)) intent = "public_service_licensing";
    else if (/\b(kurir|nyampe|kapan|sampai|uppanna|bilo)\b/.test(low)) intent = "logistics_delivery_status";
    else if (/\b(rusak|lapor|mati)\b/.test(low)) intent = "citizen_complaint_feedback";

    const amount = parseIdr(raw);
    const payMatch = raw.match(/\b(QRIS(?:\s+BCA)?|transfer\s+\w+|OVO|GoPay|DANA)\b/i);
    const locMatch = raw.match(/\b(Malang|Garut|Payakumbuh|Singaraja|Balige|Parepare|Martapura|Tangerang|Surabaya|Bandung|Padang|Makassar)\b/i);
    const docMatch = raw.match(/\b(KUR|NIB(?:\s+OSS)?|sertifikat halal|surat izin usaha mikro|PIRT)\b/i);

    const payload = {
      normalized_id: `Permintaan warga (${VARIETY_NAMES[dialect] || dialect}) terkait ${intent.replace(/_/g, " ")}${locMatch ? " di " + locMatch[1] : ""}${amount ? " senilai Rp" + amount.toLocaleString("id-ID") : ""}.`,
      dialect,
      register: dialect === "betawi_cs" ? "code_switch" : (/\b(kula|abdi|tiang|ulun)\b/.test(low) ? "polite" : "casual"),
      intent,
      entities: {
        amount_idr: amount,
        location: locMatch ? locMatch[1] : null,
        payment_method: payMatch ? payMatch[1] : null,
        service_or_doc: docMatch ? docMatch[1] : null,
      },
    };
    return {
      payload,
      nusastack_rag_request: {
        query: payload.normalized_id,
        intent_filter: payload.intent,
        top_k: 3,
        metadata: { dialect: payload.dialect, entities: payload.entities },
      },
    };
  }

  function pct(v) {
    return v === null || v === undefined ? "—" : `${(Number(v) * 100).toFixed(2)}%`;
  }

  function deltaPp(b, f) {
    if (b === null || b === undefined || f === null || f === undefined) return "<td>—</td>";
    const d = (Number(f) - Number(b)) * 100;
    return `<td class="${d >= 0 ? "delta-pos" : "delta-neg"}">${d >= 0 ? "+" : ""}${d.toFixed(2)} pp</td>`;
  }

  function renderMetrics(m) {
    const hw = m.hardware || {};
    const tr = m.training || {};
    $("hw-summary").textContent =
      `Dievaluasi pada ${hw.gpu || "NVIDIA L4"} (${hw.quantization || "native_bf16_lora"}, LoRA r=${tr.lora_r || 32}, alpha=${tr.lora_alpha || 64}, ${tr.train_samples || 2800} train / ${tr.test_samples || 400} unseen test, val_loss=${tr.val_loss ?? "—"}).`;

    const b = m.base;
    const f = m.finetuned;
    const rows = [
      ["Translation chrF++ (n=136)", b.translation.chrf_pp.toFixed(2), f.translation.chrf_pp.toFixed(2), `<td class="${f.translation.chrf_pp >= b.translation.chrf_pp ? "delta-pos" : "delta-neg"}">${f.translation.chrf_pp >= b.translation.chrf_pp ? "+" : ""}${(f.translation.chrf_pp - b.translation.chrf_pp).toFixed(2)}</td>`],
      ["Translation Token-F1 (n=136)", pct(b.translation.token_f1), pct(f.translation.token_f1), deltaPp(b.translation.token_f1, f.translation.token_f1)],
      ["Polite Register Overall Acc (n=80)", pct(b.register_conversion.overall_register_acc), pct(f.register_conversion.overall_register_acc), deltaPp(b.register_conversion.overall_register_acc, f.register_conversion.overall_register_acc)],
      ["Jawa Krama Inggil & Sunda Lemes Acc (n=32)", pct(b.register_conversion.krama_inggil_lemes_acc), pct(f.register_conversion.krama_inggil_lemes_acc), deltaPp(b.register_conversion.krama_inggil_lemes_acc, f.register_conversion.krama_inggil_lemes_acc)],
      ["Code-Switch JSON Strict Pass (n=92)", pct(b.codeswitch_json.strict_pass_rate), pct(f.codeswitch_json.strict_pass_rate), deltaPp(b.codeswitch_json.strict_pass_rate, f.codeswitch_json.strict_pass_rate)],
      ["Code-Switch Intent Accuracy (n=92)", pct(b.codeswitch_json.intent_acc), pct(f.codeswitch_json.intent_acc), deltaPp(b.codeswitch_json.intent_acc, f.codeswitch_json.intent_acc)],
      ["Grounded Regional QA Overall Acc (n=92)", pct(b.grounded_qa.overall_qa_acc), pct(f.grounded_qa.overall_qa_acc), deltaPp(b.grounded_qa.overall_qa_acc, f.grounded_qa.overall_qa_acc)],
      ["Strict Abstention Accuracy (n=38)", pct(b.grounded_qa.abstention_acc), pct(f.grounded_qa.abstention_acc), deltaPp(b.grounded_qa.abstention_acc, f.grounded_qa.abstention_acc)],
    ];
    $("metrics-table").querySelector("tbody").innerHTML = rows
      .map(([k, bv, fv, dc]) => `<tr><td>${k}</td><td>${bv}</td><td><strong>${fv}</strong></td>${dc}</tr>`)
      .join("");

    const vBody = $("variety-table").querySelector("tbody");
    vBody.innerHTML = Object.keys(VARIETY_NAMES)
      .map((v) => {
        const bv = b.by_variety[v] || {};
        const fv = f.by_variety[v] || {};
        return `<tr>
          <td>${VARIETY_NAMES[v]}</td>
          <td>${(bv.translation_chrf_pp ?? 0).toFixed(1)} → <strong>${(fv.translation_chrf_pp ?? 0).toFixed(1)}</strong></td>
          <td>${pct(bv.register_acc)} → <strong>${pct(fv.register_acc)}</strong></td>
          <td>${pct(bv.codeswitch_pass)} → <strong>${pct(fv.codeswitch_pass)}</strong></td>
          <td>${pct(bv.qa_pass)} → <strong>${pct(fv.qa_pass)}</strong></td>
        </tr>`;
      })
      .join("");
  }

  let showcaseData = [];
  function renderShowcaseList() {
    const filter = $("showcase-task-filter").value;
    const filtered = showcaseData.filter((x) => filter === "all" || x.task === filter);
    const sel = $("showcase-select");
    sel.innerHTML = filtered
      .map((x, idx) => `<option value="${idx}">${x.variety} | ${x.task} (${x.id})</option>`)
      .join("");
    if (filtered.length) showSample(filtered[0]);
    sel.onchange = () => {
      const it = filtered[Number(sel.value)];
      if (it) showSample(it);
    };
  }

  function badgeText(scores, task) {
    if (!scores) return "—";
    if (task === "translation") return `chrF++ ${(scores.chrf_pp ?? 0).toFixed(1)}`;
    if (task === "register_conversion") return scores.register_acc === 1 ? "PASS" : "FAIL";
    if (task === "codeswitch_json") return scores.codeswitch_pass === 1 ? "JSON PASS" : "FAIL";
    return scores.qa_pass === 1 ? "QA PASS" : "FAIL";
  }

  function showSample(item) {
    $("sc-meta").textContent = `${VARIETY_NAMES[item.variety] || item.variety} · ${item.task} · ${item.corpus_source}`;
    $("sc-prompt").textContent = item.prompt;
    $("sc-gold").textContent = item.gold_output;
    $("sc-base").textContent = item.base_output || "(Kosong)";
    $("sc-ft").textContent = item.finetuned_output || "(Kosong)";
    const bTxt = badgeText(item.base_scores, item.task);
    const fTxt = badgeText(item.finetuned_scores, item.task);
    $("sc-base-badge").textContent = bTxt;
    $("sc-base-badge").className = `tag ${bTxt.includes("FAIL") ? "bad" : ""}`;
    $("sc-ft-badge").textContent = fTxt;
    $("sc-ft-badge").className = `tag ${fTxt.includes("FAIL") ? "bad" : "ok"}`;
  }

  // Wire interactive converters
  function runRegisterUi() {
    const mode = $("reg-mode").value;
    const res = convertRegister($("reg-input").value, mode);
    $("reg-output").textContent = res.text || "—";
    $("reg-markers").innerHTML = res.hits.length
      ? res.hits.map((h) => `<span class="tag ok">${h}</span>`).join("")
      : '<span class="tag">Tidak ada transformasi leksikal yang terpicu</span>';
  }
  $("reg-preset-btn").onclick = () => {
    $("reg-input").value = REG_PRESETS[$("reg-mode").value] || "";
    runRegisterUi();
  };
  $("reg-mode").onchange = () => {
    $("reg-input").value = REG_PRESETS[$("reg-mode").value] || "";
    runRegisterUi();
  };
  $("reg-run-btn").onclick = runRegisterUi;
  $("reg-input").value = REG_PRESETS.jawa_ngoko_krama_honor;
  runRegisterUi();

  function runCsUi() {
    const preset = $("cs-preset").value;
    const out = normalizeToNusaStackJson($("cs-input").value, preset);
    $("cs-output").textContent = JSON.stringify(out, null, 2);
  }
  $("cs-preset").onchange = () => {
    $("cs-input").value = CS_PRESETS[$("cs-preset").value] || "";
    runCsUi();
  };
  $("cs-run-btn").onclick = runCsUi;
  $("cs-input").value = CS_PRESETS.jawa;
  runCsUi();

  $("showcase-task-filter").onchange = renderShowcaseList;

  Promise.all([
    fetch("data/eval_metrics.json").then((r) => r.json()),
    fetch("data/showcase_samples.json").then((r) => r.json()),
  ])
    .then(([metrics, samples]) => {
      renderMetrics(metrics);
      showcaseData = samples;
      renderShowcaseList();
    })
    .catch((err) => {
      $("hw-summary").textContent = `Gagal memuat data evaluasi: ${err}`;
    });
})();
