const state = {
  lastWatermarkedDataUrl: null,
  suspectBlob: null,
  suspectFilename: "suspect_capture.png",
  imgObj: null,
  corners: [],
  dragIndex: -1,
};

const qs = (id) => document.getElementById(id);

// Tab navigation
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    qs(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "custody") loadLogsAndCustody();
  });
});

async function initApp() {
  const healthRes = await fetch("/api/health");
  const health = await healthRes.json();
  qs("engineStatusPill").textContent = `Aktif Otomatik Motor: ${health.active_auto_engine.toUpperCase()} | ONNX: ${health.onnx_available ? "Hazır" : "Yok (DWT-DCT Aktif)"}`;

  const docsRes = await fetch("/api/demo-documents");
  const docs = (await docsRes.json()).documents || [];
  const optsHtml = docs.map((d) => `<option value="${d.document_id}">${d.document_id} — ${d.title}</option>`).join("");
  qs("demoDocSelect").innerHTML = optsHtml;
  qs("captureDocSelect").innerHTML = optsHtml;
}

// TAB 1: Create viewing session
qs("btnCreateSession").addEventListener("click", async () => {
  const btn = qs("btnCreateSession");
  btn.disabled = true;
  btn.textContent = "Filigranlanıyor...";
  try {
    const fd = new FormData();
    fd.append("user_id", qs("viewUserId").value.trim() || "demo.kullanici");
    fd.append("document_id", qs("demoDocSelect").value);
    fd.append("engine", qs("viewEngineSelect").value);
    const fileInput = qs("viewCustomFile");
    if (fileInput.files.length > 0) fd.append("file", fileInput.files[0]);

    const res = await fetch("/api/sessions/view", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Oturum hatası");

    const dataUrl = `data:image/png;base64,${data.watermarked_image_b64}`;
    state.lastWatermarkedDataUrl = dataUrl;

    const img = qs("watermarkedPreviewImg");
    img.src = dataUrl;
    img.style.display = "block";
    qs("viewerPlaceholder").style.display = "none";

    qs("viewEngineBadge").textContent = `Motor: ${data.engine_used}`;
    qs("embedMetricsBox").style.display = "grid";
    qs("mSessionId").textContent = `#${data.session_id}`;
    qs("mElapsed").textContent = `${data.embed_metrics.elapsed_ms} ms`;
    qs("mPsnr").textContent = `${data.embed_metrics.psnr_db} dB`;
    qs("mSsim").textContent = `${data.embed_metrics.ssim}`;

    qs("btnSendToAnalyzer").disabled = false;
    qs("btnSimulateExamAndSend").disabled = false;
    const dl = qs("btnDownloadWatermarked");
    dl.href = dataUrl;
    dl.download = `session_${data.session_id}_${data.document_id}.png`;
    dl.classList.remove("disabled");
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Filigranlı Oturum Oluştur";
  }
});

// Send Tab 1 watermarked image directly to Tab 2
qs("btnSendToAnalyzer").addEventListener("click", async () => {
  if (!state.lastWatermarkedDataUrl) return;
  const blob = await (await fetch(state.lastWatermarkedDataUrl)).blob();
  loadSuspectImageBlob(blob, "filigranli_oturum_test.png");
  document.querySelector('.tab-btn[data-tab="analyze"]').click();
});

// Simulate post-watermark exam handwriting / highlighter / redaction & send to Tab 2
qs("btnSimulateExamAndSend").addEventListener("click", async () => {
  if (!state.lastWatermarkedDataUrl) return;
  const btn = qs("btnSimulateExamAndSend");
  btn.disabled = true;
  try {
    const srcBlob = await (await fetch(state.lastWatermarkedDataUrl)).blob();
    const fd = new FormData();
    fd.append("file", srcBlob, "watermarked_page.png");
    fd.append("include_redaction", "true");
    const res = await fetch("/api/demo/simulate-exam-marks", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Simülasyon hatası");
    const markedBlob = await (await fetch(`data:image/png;base64,${data.annotated_image_b64}`)).blob();
    loadSuspectImageBlob(markedBlob, "sinav_kalemli_karalamali.png");
    document.querySelector('.tab-btn[data-tab="analyze"]').click();
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
  }
});

// TAB 2: Suspect upload & 4-corner canvas
qs("suspectFileInput").addEventListener("change", (ev) => {
  const file = ev.target.files[0];
  if (file) loadSuspectImageBlob(file, file.name);
});

function loadSuspectImageBlob(blob, filename) {
  state.suspectBlob = blob;
  state.suspectFilename = filename;
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = async () => {
    state.imgObj = img;
    state.corners = [
      [0, 0],
      [img.width - 1, 0],
      [img.width - 1, img.height - 1],
      [0, img.height - 1],
    ];
    qs("canvasPlaceholder").style.display = "none";
    qs("cornerCanvas").style.display = "block";
    qs("btnAutoCorners").disabled = false;
    qs("btnResetCorners").disabled = false;
    qs("btnRunForensic").disabled = false;
    drawCornerCanvas();
    URL.revokeObjectURL(url);
  };
  img.src = url;
}

qs("btnResetCorners").addEventListener("click", () => {
  if (!state.imgObj) return;
  state.corners = [
    [0, 0],
    [state.imgObj.width - 1, 0],
    [state.imgObj.width - 1, state.imgObj.height - 1],
    [0, state.imgObj.height - 1],
  ];
  drawCornerCanvas();
});

qs("btnAutoCorners").addEventListener("click", async () => {
  if (!state.suspectBlob) return;
  const fd = new FormData();
  fd.append("file", state.suspectBlob, state.suspectFilename);
  const res = await fetch("/api/analyze/detect-corners", { method: "POST", body: fd });
  const data = await res.json();
  if (res.ok && data.corners) {
    state.corners = data.corners;
    drawCornerCanvas();
  }
});

function drawCornerCanvas(pointerImgPt = null) {
  const canvas = qs("cornerCanvas");
  const img = state.imgObj;
  if (!img) return;
  canvas.width = img.width;
  canvas.height = img.height;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0);

  if (state.corners.length === 4) {
    ctx.strokeStyle = "#0284c7";
    ctx.lineWidth = Math.max(2, img.width / 350);
    ctx.beginPath();
    state.corners.forEach(([x, y], idx) => (idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    ctx.closePath();
    ctx.stroke();

    const r = Math.max(10, img.width / 75);
    const labels = ["1:SÜ", "2:SaÜ", "3:SaA", "4:SA"];
    state.corners.forEach(([x, y], idx) => {
      ctx.fillStyle = idx === state.dragIndex ? "#dc2626" : "#0284c7";
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = "#ffffff";
      ctx.font = `bold ${Math.max(11, Math.round(r * 0.9))}px sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(idx + 1), x, y);
    });
  }

  const loupe = qs("loupeCanvas");
  if (pointerImgPt && state.dragIndex >= 0) {
    loupe.style.display = "block";
    const lctx = loupe.getContext("2d");
    const zoomSize = 60;
    const sx = Math.max(0, Math.min(img.width - zoomSize, pointerImgPt[0] - zoomSize / 2));
    const sy = Math.max(0, Math.min(img.height - zoomSize, pointerImgPt[1] - zoomSize / 2));
    lctx.clearRect(0, 0, loupe.width, loupe.height);
    lctx.drawImage(img, sx, sy, zoomSize, zoomSize, 0, 0, loupe.width, loupe.height);
    lctx.strokeStyle = "#dc2626";
    lctx.lineWidth = 1.5;
    lctx.beginPath();
    lctx.moveTo(loupe.width / 2, 0); lctx.lineTo(loupe.width / 2, loupe.height);
    lctx.moveTo(0, loupe.height / 2); lctx.lineTo(loupe.width, loupe.height / 2);
    lctx.stroke();
  } else {
    loupe.style.display = "none";
  }
}

function getCanvasCoords(ev) {
  const canvas = qs("cornerCanvas");
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  return [(ev.clientX - rect.left) * scaleX, (ev.clientY - rect.top) * scaleY];
}

qs("cornerCanvas").addEventListener("mousedown", (ev) => {
  if (!state.imgObj) return;
  const [mx, my] = getCanvasCoords(ev);
  const hitR = Math.max(22, state.imgObj.width / 32);
  let bestIdx = -1;
  let bestDist = hitR;
  state.corners.forEach(([x, y], idx) => {
    const d = Math.hypot(x - mx, y - my);
    if (d < bestDist) { bestDist = d; bestIdx = idx; }
  });
  state.dragIndex = bestIdx;
  if (bestIdx >= 0) drawCornerCanvas([mx, my]);
});

window.addEventListener("mousemove", (ev) => {
  if (state.dragIndex < 0 || !state.imgObj) return;
  const [mx, my] = getCanvasCoords(ev);
  const clampedX = Math.max(0, Math.min(state.imgObj.width - 1, mx));
  const clampedY = Math.max(0, Math.min(state.imgObj.height - 1, my));
  state.corners[state.dragIndex] = [clampedX, clampedY];
  drawCornerCanvas([clampedX, clampedY]);
});

window.addEventListener("mouseup", () => {
  if (state.dragIndex >= 0) {
    state.dragIndex = -1;
    drawCornerCanvas(null);
  }
});

// Run forensic analysis
qs("btnRunForensic").addEventListener("click", async () => {
  if (!state.suspectBlob) return;
  const btn = qs("btnRunForensic");
  btn.disabled = true;
  btn.textContent = "Analiz ediliyor...";
  try {
    const fd = new FormData();
    fd.append("file", state.suspectBlob, state.suspectFilename);
    fd.append("analyst_id", qs("analystId").value.trim() || "adli.uzman");
    fd.append("corners_json", JSON.stringify(state.corners));
    fd.append("engine", qs("analyzeEngineSelect").value);
    fd.append("enable_phase_search", qs("phaseSearchChk").checked ? "true" : "false");
    fd.append("enable_deep_scan", qs("deepScanChk").checked ? "true" : "false");

    const res = await fetch("/api/analyze/forensic", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Analiz hatası");
    renderForensicResults(data);
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Perspektif Düzelt ve Analiz Et";
  }
});

function renderForensicResults(data) {
  const c = data.custody;
  const d = data.decode_result;
  qs("forensicEmpty").style.display = "none";
  qs("forensicResultPanel").style.display = "block";

  const badge = qs("verdictBadge");
  badge.textContent = c.verdict;
  badge.className = "badge " + (
    c.verdict === "HIGH_CONFIDENCE_MATCH" ? "ok" :
    c.verdict === "MODERATE_CONFIDENCE_MATCH" ? "warn" : "bad"
  );

  qs("resSha256").textContent = c.evidence_sha256;
  qs("resConfidence").textContent = `${c.confidence_score} / 100`;
  const bar = qs("resConfidenceBar");
  bar.style.width = `${Math.min(100, c.confidence_score)}%`;
  bar.style.background = c.confidence_score >= 80 ? "#16a34a" : c.confidence_score >= 45 ? "#d97706" : "#dc2626";

  qs("resSessionId").textContent = c.recovered_session_id !== null ? `#${c.recovered_session_id}` : "Bulunamadı";
  qs("resCrcBch").textContent = c.crc_valid ? `Geçerli (BCH Hata: ${c.bch_errors_corrected})` : "Geçersiz";
  qs("resTiles").textContent = `${c.tiles_valid_consensus} / ${c.tiles_total} blok`;
  qs("resPfa").textContent = Number(c.theoretical_pfa).toExponential(2);
  qs("resElapsed").textContent = `Analiz: ${c.processing_time_ms} ms`;
  qs("resLegalNotice").textContent = data.legal_notice;

  const logBox = qs("resMatchedLog");
  if (data.matched_access_log) {
    const l = data.matched_access_log;
    logBox.innerHTML = `<strong>Eşleşen Erişim Günlüğü Kaydı:</strong><br/>Kullanıcı: <b>${l.user_id}</b> | Belge: <b>${l.document_title}</b> (${l.document_id})<br/>Görüntüleme Zamanı (UTC): <code>${l.created_at_utc}</code>`;
  } else {
    logBox.innerHTML = c.crc_valid
      ? "<strong>Eşleşen Erişim Günlüğü:</strong> Oturum kodu kurtarıldı ancak bu sunucudaki erişim günlüklerinde eşleşen kayıt bulunamadı."
      : "<strong>Eşleşen Erişim Günlüğü:</strong> Geçerli filigran tespit edilemedi.";
  }

  qs("btnOpenReportHtml").href = `/api/custody/${c.case_id}/report?format=html`;
  qs("btnOpenReportJson").href = `/api/custody/${c.case_id}/report?format=json`;

  const mod = data.modification_report;
  const modBox = qs("resModSummary");
  if (mod) {
    modBox.style.display = "block";
    const cnt = mod.counts || {};
    modBox.innerHTML = `<strong>Belge Müdahale Sınıflandırması:</strong> <span class="badge">${mod.document_condition}</span><br/>Kalem/İşaret: <b>${cnt.colored_annotation || 0}</b> | Fosforlu: <b>${cnt.highlighter_mark || 0}</b> | Karalama/Sansür: <b>${cnt.redaction_occlusion || 0}</b> | Hasarlı Blok: <b>${cnt.watermark_damaged_tile || 0}</b>`;
  } else {
    modBox.style.display = "none";
  }

  const qual = data.capture_quality;
  const qualBox = qs("resQualitySummary");
  if (qual) {
    qualBox.style.display = "block";
    const warnText = (qual.warnings && qual.warnings.length > 0) ? `<br/>Uyarılar: <i>${qual.warnings.join(" · ")}</i>` : "";
    qualBox.innerHTML = `<strong>Çekim Kalitesi &amp; Tarama Geçişi:</strong> <span class="badge">${qual.overall_scan_grade}</span> | Geçiş: <code>${data.scan_pass_used || "primary_raw"}</code><br/>Netlik: <b>${qual.sharpness_score}</b> | Parlama: <b>${(qual.glare_ratio * 100).toFixed(1)}%</b> | Renk Sapması: <b>${qual.color_cast_delta}</b>${warnText}`;
  } else {
    qualBox.style.display = "none";
  }

  // Draw rectified image + primary-grid tile consensus overlay + detected modification bounding boxes
  const rImg = new Image();
  rImg.onload = () => {
    const oc = qs("rectifiedOverlayCanvas");
    oc.width = rImg.width;
    oc.height = rImg.height;
    const octx = oc.getContext("2d");
    octx.drawImage(rImg, 0, 0);

    (d.tile_diagnostics || []).filter((t) => t.offset_label === "(0,0)").forEach((t) => {
      const matched = t.valid && t.session_id === c.recovered_session_id;
      octx.fillStyle = matched ? "rgba(22, 163, 74, 0.18)" : "rgba(220, 38, 38, 0.14)";
      octx.fillRect(t.x, t.y, 256, 256);
      octx.strokeStyle = matched ? "#16a34a" : "#94a3b8";
      octx.lineWidth = 2;
      octx.strokeRect(t.x, t.y, 256, 256);
      octx.fillStyle = "#0f172a";
      octx.font = "bold 18px sans-serif";
      octx.fillText(matched ? `OK (err:${t.errors_corrected})` : "—", t.x + 12, t.y + 28);
    });

    if (mod && Array.isArray(mod.regions)) {
      const colorMap = {
        colored_annotation: { stroke: "#2563eb", label: "Kalem/İşaret" },
        highlighter_mark: { stroke: "#d97706", label: "Fosforlu" },
        redaction_occlusion: { stroke: "#dc2626", label: "Karalama/Sansür" },
      };
      mod.regions.forEach((reg) => {
        const style = colorMap[reg.label];
        if (!style || !reg.bbox) return;
        const [bx, by, bw, bh] = reg.bbox;
        octx.strokeStyle = style.stroke;
        octx.lineWidth = 3;
        octx.strokeRect(bx, by, bw, bh);
        octx.fillStyle = style.stroke;
        octx.font = "bold 14px sans-serif";
        octx.fillText(style.label, bx + 4, Math.max(16, by - 5));
      });
    }
  };
  rImg.src = `data:image/png;base64,${data.rectified_image_b64}`;
}

// TAB 3: Logs & Custody
async function loadLogsAndCustody() {
  const [custRes, logsRes] = await Promise.all([fetch("/api/custody"), fetch("/api/logs")]);
  const custody = (await custRes.json()).records || [];
  const logs = (await logsRes.json()).logs || [];

  qs("custodyTableBody").innerHTML = custody.map((r) => `
    <tr>
      <td><strong>${r.case_id}</strong></td>
      <td>${r.analyzed_at_utc.slice(0, 19)}</td>
      <td><code class="short">${r.evidence_sha256.slice(0, 16)}...</code></td>
      <td>${r.verdict}</td>
      <td>${r.recovered_session_id ?? "—"}</td>
      <td>${r.confidence_score}</td>
      <td>${Number(r.theoretical_pfa).toExponential(1)}</td>
      <td><a href="/api/custody/${r.case_id}/report?format=html" target="_blank">HTML</a></td>
    </tr>
  `).join("") || '<tr><td colspan="8">Henüz analiz kaydı yok.</td></tr>';

  qs("accessLogsTableBody").innerHTML = logs.map((l) => `
    <tr>
      <td><strong>#${l.session_id}</strong></td>
      <td>${l.user_id}</td>
      <td>${l.document_title}</td>
      <td>${l.engine_used}</td>
      <td>${l.created_at_utc.slice(0, 19)}</td>
      <td>${l.retention_until_utc.slice(0, 10)}</td>
    </tr>
  `).join("") || '<tr><td colspan="6">Henüz oturum kaydı yok.</td></tr>';
}
qs("btnRefreshLogs").addEventListener("click", loadLogsAndCustody);

// TAB 4: H3 Capture Helper
qs("btnGenerateCapturePage").addEventListener("click", async () => {
  const fd = new FormData();
  fd.append("document_id", qs("captureDocSelect").value);
  const sidVal = qs("captureSessionInput").value.trim();
  if (sidVal) fd.append("session_id", sidVal);
  const res = await fetch("/api/capture-helper/page", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) return alert(data.detail || "Hata");

  const img = qs("captureHelperImg");
  img.src = `data:image/png;base64,${data.image_b64}`;
  img.style.display = "block";
  qs("capturePlaceholder").style.display = "none";
  qs("captureManifestBox").style.display = "block";
  qs("captureManifestRow").textContent = data.manifest_template_row;
});

initApp();
