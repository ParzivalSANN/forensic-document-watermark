const CORNER_LABELS = ['Sol-Üst', 'Sağ-Üst', 'Sağ-Alt', 'Sol-Alt'];

const state = {
  lastEmbedResult: null,
  lastViewerLayer: 'watermarked', // 'watermarked' | 'residual'
  lastAnalyzeLayer: 'overlay',    // 'overlay' | 'heatmap'
  lastAnalyzeResult: null,
  custodyCache: { custody: [], access: [] },
  suspectImage: null,
  suspectBlob: null,
  suspectFilename: 'suspect.png',
  corners: [],
  dragIndex: -1,
  academicLoaded: false,
  h3Loaded: false,
};

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(text) {
  const s = String(text ?? '');
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/* ---------------------------------------------------------
 * TAB NAVIGATION
 * --------------------------------------------------------- */
document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    const target = btn.dataset.tab;
    $(`tab-${target}`).classList.add('active');
    if (target === 'custody') refreshLogs();
    if (target === 'capture') refreshH3Manifest();
    if (target === 'academic' && !state.academicLoaded) refreshAcademicSummary();
  });
});

/* ---------------------------------------------------------
 * INITIALIZATION & HEALTH CHECK
 * --------------------------------------------------------- */
async function init() {
  try {
    const [healthRes, docsRes] = await Promise.all([
      fetch('/api/health'),
      fetch('/api/demo-documents'),
    ]);
    const health = await healthRes.json();
    const docsPayload = await docsRes.json();

    const pill = $('engineStatusPill');
    const onnxOk = Boolean(health.onnx_available);
    const activeEngine = health.active_auto_engine || health.default_engine || '—';
    pill.innerHTML = `
      <span class="status-dot ${onnxOk ? '' : 'warn'}"></span>
      <span>ONNX: <strong>${onnxOk ? 'Aktif' : 'Beklemede'}</strong> | Aktif Motor: <strong>${escapeHtml(activeEngine)}</strong></span>
    `;

    const docs = docsPayload.documents || [];
    for (const selId of ['demoDocSelect', 'captureDocSelect']) {
      const sel = $(selId);
      sel.innerHTML = '';
      docs.forEach((doc) => {
        const opt = document.createElement('option');
        opt.value = doc.document_id;
        opt.textContent = `${doc.document_id} — ${doc.title}`;
        sel.appendChild(opt);
      });
    }
  } catch (err) {
    $('engineStatusPill').innerHTML = `<span class="status-dot warn"></span><span>Bağlantı Hatası: ${escapeHtml(err.message)}</span>`;
  }
  refreshLogs();
}

/* ---------------------------------------------------------
 * TAB 1: VIEWER, EMBEDDING, RESIDUAL LAYER & ATTACK SIMULATOR
 * --------------------------------------------------------- */
function renderViewerImage() {
  if (!state.lastEmbedResult) return;
  const img = $('watermarkedPreviewImg');
  const layer = state.lastViewerLayer;
  if (layer === 'residual' && state.lastEmbedResult.residual_heatmap_b64) {
    img.src = `data:image/png;base64,${state.lastEmbedResult.residual_heatmap_b64}`;
  } else {
    img.src = `data:image/png;base64,${state.lastEmbedResult.watermarked_image_b64}`;
  }
  $('btnLayerWatermarked').classList.toggle('active', layer === 'watermarked');
  $('btnLayerResidual').classList.toggle('active', layer === 'residual');
}

$('btnLayerWatermarked').addEventListener('click', () => {
  state.lastViewerLayer = 'watermarked';
  renderViewerImage();
});

$('btnLayerResidual').addEventListener('click', () => {
  state.lastViewerLayer = 'residual';
  renderViewerImage();
});

$('btnCreateSession').addEventListener('click', async () => {
  const btn = $('btnCreateSession');
  btn.disabled = true;
  btn.textContent = 'Gömülüyor...';

  try {
    const fd = new FormData();
    fd.append('user_id', $('viewUserId').value || 'anonim@kurum.local');
    fd.append('document_id', $('demoDocSelect').value || '');
    fd.append('engine', $('viewEngineSelect').value || 'auto');
    const customFile = $('viewCustomFile').files[0];
    if (customFile) fd.append('file', customFile);

    const res = await fetch('/api/sessions/view', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Oturum oluşturulamadı');

    state.lastEmbedResult = data;
    state.lastViewerLayer = 'watermarked';
    $('viewEngineBadge').textContent = `Motor: ${data.engine_used}`;
    $('mSessionId').textContent = `#${data.session_id}`;
    $('mElapsed').textContent = `${data.embed_metrics.elapsed_ms} ms`;
    $('mPsnr').textContent = `${data.embed_metrics.psnr_db} dB`;
    $('mSsim').textContent = `${data.embed_metrics.ssim}`;
    $('embedMetricsBox').classList.remove('hidden');

    $('viewerPlaceholder').classList.add('hidden');
    $('watermarkedPreviewImg').classList.remove('hidden');
    $('btnLayerResidual').disabled = !data.residual_heatmap_b64;
    renderViewerImage();

    $('btnSendToAnalyzer').disabled = false;
    $('btnSimulateExamAndSend').disabled = false;
    $('btnSimulateAttackAndSend').disabled = false;
    $('btnDownloadWatermarked').disabled = false;
  } catch (err) {
    alert(`Hata: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Filigranlı Oturum Oluştur';
  }
});

$('btnDownloadWatermarked').addEventListener('click', () => {
  if (!state.lastEmbedResult) return;
  const a = document.createElement('a');
  a.href = `data:image/png;base64,${state.lastEmbedResult.watermarked_image_b64}`;
  a.download = `watermarked_session_${state.lastEmbedResult.session_id}.png`;
  a.click();
});

async function transferWatermarkedToAnalyzer(b64, filename) {
  const blob = await (await fetch(`data:image/png;base64,${b64}`)).blob();
  loadSuspectBlob(blob, filename);
  document.querySelector('.tab-btn[data-tab="analyze"]').click();
}

$('btnSendToAnalyzer').addEventListener('click', async () => {
  if (!state.lastEmbedResult) return;
  await transferWatermarkedToAnalyzer(
    state.lastEmbedResult.watermarked_image_b64,
    `session_${state.lastEmbedResult.session_id}_clean.png`
  );
});

async function runAttackAndSend(attackType, triggerBtn, busyLabel, readyLabel) {
  if (!state.lastEmbedResult) return;
  triggerBtn.disabled = true;
  triggerBtn.textContent = busyLabel;
  try {
    const cleanBlob = await (
      await fetch(`data:image/png;base64,${state.lastEmbedResult.watermarked_image_b64}`)
    ).blob();
    const fd = new FormData();
    fd.append('file', cleanBlob, 'watermarked.png');
    fd.append('attack_type', attackType);
    fd.append('engine', $('viewEngineSelect').value || 'auto');
    fd.append('seed', String(Math.floor(Math.random() * 9000) + 1));

    const res = await fetch('/api/demo/simulate-attack', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Saldırı benzetimi başarısız');

    await transferWatermarkedToAnalyzer(
      data.attacked_image_b64,
      `session_${state.lastEmbedResult.session_id}_${data.attack_type}.png`
    );
  } catch (err) {
    alert(`Hata: ${err.message}`);
  } finally {
    triggerBtn.disabled = false;
    triggerBtn.textContent = readyLabel;
  }
}

$('btnSimulateAttackAndSend').addEventListener('click', () => {
  const atk = $('attackTypeSelect').value || 'exam_marks';
  runAttackAndSend(atk, $('btnSimulateAttackAndSend'), 'Saldırı Uygulanıyor...', 'Saldırıyı Uygula ve Analize Gönder');
});

$('btnSimulateExamAndSend').addEventListener('click', () => {
  runAttackAndSend('exam_marks', $('btnSimulateExamAndSend'), 'İşaretleniyor...', 'Hızlı Sınav İşareti');
});

/* ---------------------------------------------------------
 * TAB 2: FORENSIC ANALYZER, CORNER PICKER & XAI HEATMAP
 * --------------------------------------------------------- */
function loadSuspectBlob(blob, filename) {
  state.suspectBlob = blob;
  state.suspectFilename = filename || 'suspect.png';
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = async () => {
    state.suspectImage = img;
    $('canvasPlaceholder').classList.add('hidden');
    $('cornerCanvas').classList.remove('hidden');
    $('btnAutoCorners').disabled = false;
    $('btnResetCorners').disabled = false;
    $('btnRunForensic').disabled = false;

    resetCornersToFullFrame();
    try {
      const fd = new FormData();
      fd.append('file', blob, state.suspectFilename);
      const res = await fetch('/api/analyze/detect-corners', { method: 'POST', body: fd });
      if (res.ok) {
        const data = await res.json();
        if (Array.isArray(data.corners) && data.corners.length === 4) {
          state.corners = data.corners;
          $('cornerStatusPill').textContent = 'Otomatik 4-köşe hazır';
        }
      }
    } catch (_) {
      $('cornerStatusPill').textContent = 'Tam kare (manuel sürüklenebilir)';
    }
    drawCornerCanvas();
  };
  img.src = url;
}

$('suspectFileInput').addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (file) loadSuspectBlob(file, file.name);
});

function resetCornersToFullFrame() {
  if (!state.suspectImage) return;
  const w = state.suspectImage.naturalWidth;
  const h = state.suspectImage.naturalHeight;
  state.corners = [
    [0, 0],
    [w - 1, 0],
    [w - 1, h - 1],
    [0, h - 1],
  ];
  $('cornerStatusPill').textContent = `${w}×${h} px (Tam kare)`;
  drawCornerCanvas();
}

$('btnResetCorners').addEventListener('click', resetCornersToFullFrame);

$('btnAutoCorners').addEventListener('click', async () => {
  if (!state.suspectBlob) return;
  const fd = new FormData();
  fd.append('file', state.suspectBlob, state.suspectFilename);
  const res = await fetch('/api/analyze/detect-corners', { method: 'POST', body: fd });
  if (res.ok) {
    const data = await res.json();
    state.corners = data.corners;
    $('cornerStatusPill').textContent = 'Otomatik köşeler güncellendi';
    drawCornerCanvas();
  }
});

function drawCornerCanvas(hoverPt = null) {
  const img = state.suspectImage;
  const canvas = $('cornerCanvas');
  if (!img || !canvas) return;
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0);

  if (state.corners.length !== 4) return;
  const lw = Math.max(2, Math.round(canvas.width / 350));

  ctx.save();
  ctx.strokeStyle = '#1b4d7a';
  ctx.fillStyle = 'rgba(27, 77, 122, 0.14)';
  ctx.lineWidth = lw;
  ctx.beginPath();
  ctx.moveTo(state.corners[0][0], state.corners[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(state.corners[i][0], state.corners[i][1]);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  const r = Math.max(10, Math.round(canvas.width / 80));
  const colors = ['#b91c1c', '#1b4d7a', '#0f766e', '#b45309'];
  state.corners.forEach(([x, y], idx) => {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = colors[idx];
    ctx.fill();
    ctx.lineWidth = Math.max(2, lw);
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();

    ctx.fillStyle = '#ffffff';
    ctx.font = `600 ${Math.max(12, r)}px Inter, sans-serif`;
    ctx.fillText(`${idx + 1}·${CORNER_LABELS[idx]}`, x + r + 4, y + 4);
  });
  ctx.restore();

  if (hoverPt) updateLoupe(hoverPt[0], hoverPt[1]);
}

function updateLoupe(ix, iy) {
  const img = state.suspectImage;
  const loupe = $('loupeCanvas');
  if (!img || !loupe) return;
  const ctx = loupe.getContext('2d');
  const patch = 44;
  ctx.clearRect(0, 0, loupe.width, loupe.height);
  ctx.drawImage(
    img,
    Math.max(0, ix - patch / 2),
    Math.max(0, iy - patch / 2),
    patch,
    patch,
    0,
    0,
    loupe.width,
    loupe.height
  );
  ctx.strokeStyle = '#b91c1c';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(loupe.width / 2, 0);
  ctx.lineTo(loupe.width / 2, loupe.height);
  ctx.moveTo(0, loupe.height / 2);
  ctx.lineTo(loupe.width, loupe.height / 2);
  ctx.stroke();
}

function clientToImageCoords(canvas, clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  return [
    Math.max(0, Math.min(canvas.width - 1, ((clientX - rect.left) / rect.width) * canvas.width)),
    Math.max(0, Math.min(canvas.height - 1, ((clientY - rect.top) / rect.height) * canvas.height)),
  ];
}

const cornerCanvas = $('cornerCanvas');
cornerCanvas.addEventListener('mousedown', (e) => {
  if (!state.suspectImage) return;
  const [ix, iy] = clientToImageCoords(cornerCanvas, e.clientX, e.clientY);
  const thresh = Math.max(24, cornerCanvas.width / 22);
  let bestIdx = -1;
  let bestDist = Infinity;
  state.corners.forEach(([cx, cy], idx) => {
    const d = Math.hypot(cx - ix, cy - iy);
    if (d < bestDist && d <= thresh) {
      bestDist = d;
      bestIdx = idx;
    }
  });
  state.dragIndex = bestIdx;
});

window.addEventListener('mousemove', (e) => {
  if (state.dragIndex < 0 || !state.suspectImage) return;
  const [ix, iy] = clientToImageCoords(cornerCanvas, e.clientX, e.clientY);
  state.corners[state.dragIndex] = [Math.round(ix), Math.round(iy)];
  drawCornerCanvas([ix, iy]);
});

window.addEventListener('mouseup', () => {
  state.dragIndex = -1;
});

function renderAnalyzeLayer() {
  const data = state.lastAnalyzeResult;
  if (!data) return;
  const overlayCanvas = $('rectifiedOverlayCanvas');
  const xaiImg = $('xaiHeatmapImg');
  const showHeat = state.lastAnalyzeLayer === 'heatmap' && Boolean(data.tile_heatmap_b64);

  overlayCanvas.classList.toggle('hidden', showHeat);
  xaiImg.classList.toggle('hidden', !showHeat);
  $('btnShowTileOverlay').classList.toggle('active', !showHeat);
  $('btnShowXaiHeatmap').classList.toggle('active', showHeat);

  if (showHeat) {
    xaiImg.src = `data:image/png;base64,${data.tile_heatmap_b64}`;
  }
}

$('btnShowTileOverlay').addEventListener('click', () => {
  state.lastAnalyzeLayer = 'overlay';
  renderAnalyzeLayer();
});

$('btnShowXaiHeatmap').addEventListener('click', () => {
  state.lastAnalyzeLayer = 'heatmap';
  renderAnalyzeLayer();
});

$('btnRunForensic').addEventListener('click', async () => {
  if (!state.suspectBlob) return;
  const btn = $('btnRunForensic');
  btn.disabled = true;
  btn.textContent = 'Adli çözümleme çalışıyor...';

  try {
    const fd = new FormData();
    fd.append('file', state.suspectBlob, state.suspectFilename);
    fd.append('analyst_id', $('analystId').value || 'adli.uzman');
    fd.append('engine', $('analyzeEngineSelect').value || 'auto');
    fd.append('corners_json', JSON.stringify(state.corners));
    fd.append('enable_phase_search', $('phaseSearchChk').checked ? 'true' : 'false');
    fd.append('enable_deep_scan', $('deepScanChk').checked ? 'true' : 'false');

    const res = await fetch('/api/analyze/forensic', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Adli analiz başarısız');

    renderForensicResults(data);
    refreshLogs();
  } catch (err) {
    alert(`Analiz hatası: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Adli Çözümlemeyi Çalıştır';
  }
});

function renderForensicResults(data) {
  state.lastAnalyzeResult = data;
  state.lastAnalyzeLayer = 'overlay';
  const dec = data.decode_result;
  const cust = data.custody;

  $('forensicEmpty').classList.add('hidden');
  $('forensicResultPanel').classList.remove('hidden');

  const badge = $('verdictBadge');
  badge.textContent = dec.verdict;
  badge.className = 'badge';
  if (dec.verdict === 'DEFINITE_MATCH') badge.classList.add('ok');
  else if (dec.verdict === 'PROBABLE_MATCH') badge.classList.add('warn');
  else badge.classList.add('danger');

  $('resSha256').textContent = cust.evidence_sha256;
  $('resConfidence').textContent = `${dec.confidence_score} / 100`;
  const bar = $('resConfidenceBar');
  bar.style.width = `${Math.min(100, Math.max(0, dec.confidence_score))}%`;
  bar.style.backgroundColor =
    dec.verdict === 'DEFINITE_MATCH' ? '#0f766e' : dec.verdict === 'PROBABLE_MATCH' ? '#b45309' : '#b91c1c';

  $('resSessionId').textContent = dec.session_id !== null ? `#${dec.session_id}` : 'Kurtarılamadı';
  $('resCrcBch').textContent = `CRC: ${dec.crc_valid ? 'GEÇERLİ' : 'GEÇERSİZ'} · BCH Düzeltilen: ${dec.bch_errors_corrected} bit`;
  $('resTiles').textContent = `${dec.tiles_valid_consensus} / ${dec.tiles_total} geçerli blok`;
  $('resPfa').textContent = Number(dec.theoretical_pfa).toExponential(2);
  $('resElapsed').textContent = `${dec.elapsed_ms} ms`;

  const cq = data.capture_quality;
  $('resQualitySummary').textContent = cq ? cq.overall_scan_grade : '—';

  const mod = data.modification_report;
  $('resModSummary').textContent = mod ? mod.document_condition : '—';

  const matched = data.matched_access_log;
  $('resMatchedLog').innerHTML = matched
    ? `<strong>${escapeHtml(matched.user_id)}</strong><br><span style="color:#64748b;">${escapeHtml(matched.document_title)} (${escapeHtml(matched.created_at_utc)})</span>`
    : '<span style="color:#64748b;">Eşleşen kayıt yok</span>';

  // ENFSI Likelihood Ratio
  const lr = data.enfsi_lr || {};
  $('resEnfsiScore').textContent = `log10(LR) = ${lr.log10_lr ?? 0} (${lr.lr_scientific ?? '1.00e+00'})`;
  $('resEnfsiDesc').innerHTML = `<strong>${escapeHtml(lr.verbal_scale_tr || '—')}</strong><br>${escapeHtml(lr.explanation_tr || '')}`;

  // Collusion Anomaly
  const col = data.collusion_anomaly || {};
  const colBox = $('resCollusionBox');
  const colBadge = $('resCollusionBadge');
  colBox.className = 'callout';
  colBadge.className = 'badge';
  if (col.status === 'MULTI_SESSION_CONFLICT') {
    colBox.classList.add('danger');
    colBadge.classList.add('danger');
    colBadge.textContent = 'Çoklu Oturum Çakışması';
  } else if (col.status === 'POSSIBLE_COLLUSION_OR_HEAVY_TAMPER') {
    colBox.classList.add('warn');
    colBadge.classList.add('warn');
    colBadge.textContent = 'Şüpheli İşbirliği / Ağır Müdahale';
  } else {
    colBox.classList.add('ok');
    colBadge.classList.add('ok');
    colBadge.textContent = col.status === 'NONE' ? 'Anomali Yok' : (col.status || 'Anomali Yok');
  }
  $('resCollusionDesc').textContent = col.note_tr || 'Çift-kullanıcı gizli işbirliği anomalisi saptanmadı.';

  $('btnOpenReportHtml').href = `/api/custody/${encodeURIComponent(cust.case_id)}/report`;
  $('btnOpenReportJson').href = `/api/custody/${encodeURIComponent(cust.case_id)}/report?format=json`;
  $('resLegalNotice').textContent = data.legal_notice;

  // Draw rectified overlay
  const rImg = new Image();
  rImg.onload = () => {
    const cv = $('rectifiedOverlayCanvas');
    cv.width = rImg.naturalWidth;
    cv.height = rImg.naturalHeight;
    const ctx = cv.getContext('2d');
    ctx.drawImage(rImg, 0, 0);
    (dec.tile_diagnostics || []).forEach((td) => {
      if (td.offset_label && td.offset_label !== '(0,0)') return;
      const tw = td.w || 256;
      const th = td.h || 256;
      const isOk = Boolean(td.valid || td.crc_ok);
      ctx.strokeStyle = isOk ? 'rgba(15, 118, 110, 0.85)' : 'rgba(185, 28, 28, 0.55)';
      ctx.lineWidth = 2;
      ctx.strokeRect(td.x, td.y, tw, th);
      if (isOk && td.session_id !== null) {
        ctx.fillStyle = 'rgba(15, 118, 110, 0.88)';
        ctx.fillRect(td.x + 4, td.y + 4, 96, 22);
        ctx.fillStyle = '#ffffff';
        ctx.font = '600 11px JetBrains Mono, monospace';
        ctx.fillText(`#${td.session_id}`, td.x + 9, td.y + 19);
      }
    });
    renderAnalyzeLayer();
  };
  rImg.src = `data:image/png;base64,${data.rectified_image_b64}`;
}

/* ---------------------------------------------------------
 * TAB 3: CHAIN OF CUSTODY & ACCESS LOGS
 * --------------------------------------------------------- */
function renderCustodyTables() {
  const q = ($('custodySearchInput').value || '').trim().toLowerCase();
  const cases = state.custodyCache.custody.filter((c) => {
    if (!q) return true;
    return `${c.case_id} ${c.evidence_filename} ${c.recovered_session_id} ${c.verdict} ${c.analyst_id}`.toLowerCase().includes(q);
  });

  const tbodyC = $('custodyTableBody');
  tbodyC.innerHTML = '';
  if (!cases.length) {
    tbodyC.innerHTML = '<tr><td colspan="7" style="color:#64748b;">Eşleşen adli vaka kaydı bulunamadı.</td></tr>';
  } else {
    cases.forEach((c) => {
      const cls = c.verdict === 'DEFINITE_MATCH' ? 'ok' : c.verdict === 'PROBABLE_MATCH' ? 'warn' : 'danger';
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td class="mono">${escapeHtml(c.case_id)}</td>
        <td class="mono" style="font-size:11px;">${escapeHtml(c.analyzed_at_utc.slice(0, 19))}Z</td>
        <td>${escapeHtml(c.evidence_filename)}<br><span class="mono" style="color:#64748b;font-size:10.5px;">${escapeHtml(c.evidence_sha256.slice(0, 18))}…</span></td>
        <td class="mono">${c.recovered_session_id ?? '—'}</td>
        <td><span class="badge ${cls}">${escapeHtml(c.verdict)}</span></td>
        <td class="mono">${c.confidence_score}/100</td>
        <td><a href="/api/custody/${encodeURIComponent(c.case_id)}/report" target="_blank" rel="noopener">HTML</a></td>
      `;
      tbodyC.appendChild(tr);
    });
  }

  const logs = state.custodyCache.access;
  const tbodyA = $('accessLogsTableBody');
  tbodyA.innerHTML = '';
  if (!logs.length) {
    tbodyA.innerHTML = '<tr><td colspan="6" style="color:#64748b;">Henüz görüntüleme oturumu oluşturulmadı.</td></tr>';
  } else {
    logs.forEach((l) => {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td class="mono">#${l.session_id}</td>
        <td>${escapeHtml(l.user_id)}</td>
        <td>${escapeHtml(l.document_title)}</td>
        <td class="mono" style="font-size:11px;">${escapeHtml(l.created_at_utc.slice(0, 19))}Z</td>
        <td><span class="badge">${escapeHtml(l.engine_used)}</span></td>
        <td class="mono">${l.embed_psnr_db} dB / ${l.embed_ssim}</td>
      `;
      tbodyA.appendChild(tr);
    });
  }
}

async function refreshLogs() {
  try {
    const [cRes, aRes] = await Promise.all([
      fetch('/api/custody'),
      fetch('/api/logs'),
    ]);
    const cData = await cRes.json();
    const aData = await aRes.json();
    const cases = cData.records || [];
    const logs = aData.logs || [];
    state.custodyCache = { custody: cases, access: logs };

    $('kpiCustodyCount').textContent = String(cases.length);
    $('kpiMatchCount').textContent = String(
      cases.filter((c) => c.verdict === 'DEFINITE_MATCH' || c.verdict === 'PROBABLE_MATCH').length
    );
    $('kpiAccessCount').textContent = String(logs.length);
    renderCustodyTables();
  } catch (err) {
    console.error(err);
  }
}

$('btnRefreshLogs').addEventListener('click', refreshLogs);
$('custodySearchInput').addEventListener('input', renderCustodyTables);

/* ---------------------------------------------------------
 * TAB 4: H3 FIELD CAPTURE HELPER & LIVE MANIFEST SAVER
 * --------------------------------------------------------- */
$('btnGenerateCapturePage').addEventListener('click', async () => {
  const fd = new FormData();
  fd.append('document_id', $('captureDocSelect').value || '');
  const sid = $('captureSessionInput').value.trim();
  if (sid) fd.append('session_id', sid);
  fd.append('engine', 'auto');

  const res = await fetch('/api/capture-helper/page', { method: 'POST', body: fd });
  const data = await res.json();
  if (!res.ok) {
    alert(data.detail || 'Sayfa oluşturulamadı');
    return;
  }

  $('capturePlaceholder').classList.add('hidden');
  $('captureHelperImg').classList.remove('hidden');
  $('captureHelperImg').src = `data:image/png;base64,${data.image_b64}`;
  $('captureManifestBox').classList.remove('hidden');
  $('captureManifestRow').textContent = data.manifest_template_row;
  if (!$('h3SessionId').value) $('h3SessionId').value = String(data.session_id);
});

function renderH3Manifest(data) {
  const total = data.total_captures || 0;
  const target = data.target_captures || 300;
  const pct = Math.min(100, Math.round((total / Math.max(1, target)) * 100));
  $('h3ProgressText').textContent = `${total} / ${target} çekim (${pct}%)`;
  $('h3ProgressBar').style.width = `${pct}%`;

  const devBadge = $('h3DeviceStatus');
  if (data.device_disjoint_ok) {
    devBadge.className = 'badge ok';
    devBadge.textContent = 'Cihaz Ayrık (Sızıntısız)';
  } else {
    devBadge.className = 'badge danger';
    devBadge.textContent = 'Cihaz Çakışması!';
  }

  const trDevs = (data.train_devices || []).join(', ') || '—';
  const teDevs = (data.test_devices || []).join(', ') || '—';
  $('h3SplitSummary').innerHTML =
    `Eğitim: <strong>${data.train_count || 0}</strong> (${escapeHtml(trDevs)}) · Test: <strong>${data.test_count || 0}</strong> (${escapeHtml(teDevs)})` +
    (data.leakage_warning ? `<br><span style="color:#b91c1c;">Uyarı: ${escapeHtml(data.leakage_warning)}</span>` : '');

  const tbody = $('h3RecentTableBody');
  tbody.innerHTML = '';
  const rows = data.recent_rows || [];
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="6" style="color:#64748b;">Henüz H3 fotoğrafı kaydedilmedi.</td></tr>';
    return;
  }
  rows.forEach((r) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td class="mono">${escapeHtml(r.image_path)}</td>
      <td class="mono">#${r.session_id}</td>
      <td class="mono">${escapeHtml(r.device_id)}</td>
      <td class="mono">${r.distance_cm} cm / ${r.angle_deg}°</td>
      <td>${escapeHtml(r.messaging_app)}</td>
      <td><span class="badge ${r.split === 'test' ? 'warn' : 'ok'}">${escapeHtml(r.split)}</span></td>
    `;
    tbody.appendChild(tr);
  });
}

async function refreshH3Manifest() {
  try {
    const res = await fetch('/api/h3/manifest');
    if (res.ok) {
      const data = await res.json();
      state.h3Loaded = true;
      renderH3Manifest(data);
    }
  } catch (err) {
    console.error(err);
  }
}

$('btnRefreshH3').addEventListener('click', refreshH3Manifest);

$('btnSaveH3Capture').addEventListener('click', async () => {
  const file = $('h3PhotoInput').files[0];
  const sid = $('h3SessionId').value.trim();
  if (!file || !sid) {
    alert('Lütfen fotoğraf seçin ve Oturum Kimliğini girin.');
    return;
  }

  const btn = $('btnSaveH3Capture');
  btn.disabled = true;
  btn.textContent = 'Kaydediliyor...';
  const fb = $('h3SaveFeedback');
  fb.classList.add('hidden');

  try {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('session_id', sid);
    fd.append('device_id', $('h3DeviceId').value || 'phone_A');
    fd.append('screen_id', $('h3ScreenId').value || 'screen_1');
    fd.append('distance_cm', $('h3DistanceCm').value || '50');
    fd.append('angle_deg', $('h3AngleDeg').value || '15');
    fd.append('messaging_app', $('h3MessagingApp').value || 'none');
    fd.append('split', $('h3Split').value || 'train');

    const res = await fetch('/api/h3/save-capture', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Kayıt başarısız');

    renderH3Manifest(data);
    fb.className = data.device_disjoint_ok ? 'callout ok' : 'callout warn';
    fb.textContent = data.device_disjoint_ok
      ? `Kayıt başarılı (#${sid}, toplam ${data.total_captures} çekim).`
      : `Kaydedildi ancak cihaz çakışması uyarısı: ${data.leakage_warning}`;
    fb.classList.remove('hidden');
  } catch (err) {
    fb.className = 'callout danger';
    fb.textContent = `Hata: ${err.message}`;
    fb.classList.remove('hidden');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Fotoğrafı H3 Veri Setine Kaydet';
  }
});

/* ---------------------------------------------------------
 * TAB 5: ACADEMIC BENCHMARK & AUDIT SUMMARY
 * --------------------------------------------------------- */
async function refreshAcademicSummary() {
  try {
    const res = await fetch('/api/academic/summary');
    const data = await res.json();
    state.academicLoaded = true;

    const adv = data.adversarial_suite || {};
    const sig = adv.statistical_significance || {};
    const mc = sig.mcnemar_page_recovery_onnx_vs_dwt || {};
    const wx = sig.wilcoxon_bit_acc_onnx_vs_dwt || {};

    $('acMcNemar').textContent =
      mc.p_value !== undefined
        ? `p = ${Number(mc.p_value).toExponential(2)} (+${mc.a_only_correct_n10 ?? 0} vs ${mc.b_only_correct_n01 ?? 0})`
        : 'Veri yok';
    $('acWilcoxon').textContent =
      wx.p_value !== undefined
        ? `p = ${Number(wx.p_value).toExponential(2)} (Δ=${Number(wx.mean_diff).toFixed(3)})`
        : 'Veri yok';

    const audit = data.leakage_ood_audit || {};
    const ext = audit.section_b_external_datasets || {};
    const negPage = (ext.deep_scan_fullpage_fpr && ext.deep_scan_fullpage_fpr.onnx) || {};
    const negTile = (ext.external_unwatermarked_fpr && ext.external_unwatermarked_fpr.onnx) || {};
    $('acOodFpr').textContent =
      negPage.false_positives !== undefined
        ? `${negPage.false_positives}/${negPage.external_clean_pages_tested} sayfa · ${negTile.false_positives ?? 0}/${negTile.external_clean_tiles_tested ?? 0} blok`
        : 'Veri yok';

    const meta = data.meta_verifier || {};
    $('acBestMeta').textContent = meta.best_model ? `${meta.best_model} (F1=${Number(meta.best_f1).toFixed(4)})` : 'Veri yok';

    // Adversarial Table
    const advBody = $('acAdversarialBody');
    advBody.innerHTML = '';
    const onnxAtk = (adv.attacks_by_engine && adv.attacks_by_engine.onnx) || {};
    const dwtAtk = (adv.attacks_by_engine && adv.attacks_by_engine.dwt_dct) || {};
    const atkNames = Object.keys(onnxAtk);
    if (!atkNames.length) {
      advBody.innerHTML = '<tr><td colspan="5" style="color:#64748b;">Adversarial değerlendirme dosyası bulunamadı.</td></tr>';
    } else {
      atkNames.forEach((name) => {
        const o = onnxAtk[name] || {};
        const d = dwtAtk[name] || {};
        const oRec = o.recovery_rate !== undefined ? `${(o.recovery_rate * 100).toFixed(0)}%` : `${((o.either_colluder_recovered_rate || 0) * 100).toFixed(0)}%`;
        const oBit = o.raw_bit_accuracy !== undefined ? `${(o.raw_bit_accuracy * 100).toFixed(1)}%` : `${((o.bit_acc_vs_user_a || 0) * 100).toFixed(1)}%`;
        const dRec = d.recovery_rate !== undefined ? `${(d.recovery_rate * 100).toFixed(0)}%` : `${((d.either_colluder_recovered_rate || 0) * 100).toFixed(0)}%`;
        const dBit = d.raw_bit_accuracy !== undefined ? `${(d.raw_bit_accuracy * 100).toFixed(1)}%` : `${((d.bit_acc_vs_user_a || 0) * 100).toFixed(1)}%`;
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td class="mono">${escapeHtml(name)}</td>
          <td class="num"><strong>${oRec}</strong></td>
          <td class="num">${oBit}</td>
          <td class="num">${dRec}</td>
          <td class="num">${dBit}</td>
        `;
        advBody.appendChild(tr);
      });
    }

    // Steganalysis Table
    const stegBody = $('acStegBody');
    stegBody.innerHTML = '';
    const steg = adv.steganalysis_resistance || {};
    const stegRows = [];
    Object.entries(steg).forEach(([engName, engData]) => {
      Object.entries((engData && engData.detectors) || {}).forEach(([detName, detStats]) => {
        stegRows.push({ engName, detName, acc: detStats.accuracy, auc: detStats.roc_auc });
      });
    });
    if (!stegRows.length) {
      stegBody.innerHTML = '<tr><td colspan="4" style="color:#64748b;">SRM Steganaliz verisi yok.</td></tr>';
    } else {
      stegRows.forEach((r) => {
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td class="mono">${escapeHtml(r.engName)}</td>
          <td class="mono">${escapeHtml(r.detName)}</td>
          <td class="num">${(r.acc * 100).toFixed(2)}%</td>
          <td class="num">${Number(r.auc).toFixed(4)}</td>
        `;
        stegBody.appendChild(tr);
      });
    }

    // Meta-Verifier Table
    const metaBody = $('acMetaBody');
    metaBody.innerHTML = '';
    const models = Object.entries(meta.models || {});
    if (!models.length) {
      metaBody.innerHTML = '<tr><td colspan="4" style="color:#64748b;">Meta-doğrulayıcı kıyaslaması yok.</td></tr>';
    } else {
      models.forEach(([mName, m]) => {
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td>${escapeHtml(mName)}</td>
          <td class="num"><strong>${Number(m.f1).toFixed(4)}</strong></td>
          <td class="num">${Number(m.slice_f1_min).toFixed(4)}</td>
          <td class="num">${Number(m.roc_auc).toFixed(4)}</td>
        `;
        metaBody.appendChild(tr);
      });
    }
  } catch (err) {
    console.error(err);
  }
}

$('btnRefreshAcademic').addEventListener('click', () => {
  state.academicLoaded = false;
  refreshAcademicSummary();
});

init();
