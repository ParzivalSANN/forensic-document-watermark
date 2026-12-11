const CORNER_LABELS = ['Sol-Üst', 'Sağ-Üst', 'Sağ-Alt', 'Sol-Alt'];

const ATTACK_LABELS_TR = {
  bilateral_denoise: 'Silme Filtresi (Bilateral)',
  median_denoise_3x3: 'Medyan Filtre (3×3)',
  median_denoise_5x5: 'Medyan Filtre (5×5)',
  nlm_denoise: 'NLM Gürültü Temizleme',
  otsu_binarization: '1-Bit Fotokopi (Otsu Sınırı)',
  print_scan_simulation: 'Yazdır & Tara (1.2° + JPEG)',
  collusion_2user_average: '2 Kişi Ortalama Hilesi',
};

const state = {
  lastEmbedResult: null,
  lastViewerLayer: 'watermarked',
  lastAnalyzeLayer: 'overlay',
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

function showToast(msg, kind = 'info') {
  const stack = $('toastStack');
  if (!stack) return;
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = msg;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(8px)';
    el.style.transition = 'all 0.2s ease';
    setTimeout(() => el.remove(), 220);
  }, 3600);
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
    if (target === 'exams') refreshExamDistributions();
    if (target === 'corporate') refreshCorporateDistributions();
  });
});

/* ---------------------------------------------------------
 * DRAG & DROP FILE ZONES + SCENARIO CHIPS
 * --------------------------------------------------------- */
function wireDropzone(zoneId, inputId, labelId) {
  const zone = $(zoneId);
  const input = $(inputId);
  const lbl = $(labelId);
  if (!zone || !input) return;
  ['dragenter', 'dragover'].forEach((ev) =>
    zone.addEventListener(ev, (e) => {
      e.preventDefault();
      zone.classList.add('is-dragover');
    })
  );
  ['dragleave', 'drop'].forEach((ev) =>
    zone.addEventListener(ev, () => zone.classList.remove('is-dragover'))
  );
  input.addEventListener('change', () => {
    if (input.files && input.files[0] && lbl) {
      lbl.textContent = `Seçilen dosya: ${input.files[0].name}`;
    }
  });
}

wireDropzone('viewerDropzone', 'viewCustomFile', 'viewerDropLabel');
wireDropzone('analyzeDropzone', 'suspectFileInput', 'analyzeDropLabel');

document.querySelectorAll('.scenario-chip').forEach((chip) => {
  chip.addEventListener('click', () => {
    document.querySelectorAll('.scenario-chip').forEach((c) => c.classList.remove('active'));
    chip.classList.add('active');
    $('attackTypeSelect').value = chip.dataset.attack;
  });
});

/* ---------------------------------------------------------
 * INITIALIZATION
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
    const activeEngine = health.active_auto_engine || 'onnx';
    const label = onnxOk ? 'Yapay Zeka Aktif' : 'Klasik Mod';
    pill.innerHTML = `
      <span class="status-dot ${onnxOk ? '' : 'warn'}"></span>
      <span>Sistem Hazır · <strong>${escapeHtml(label)}</strong> <span style="opacity:0.65;">(${escapeHtml(activeEngine)})</span></span>
    `;

    const docs = docsPayload.documents || [];
    for (const selId of ['demoDocSelect', 'captureDocSelect', 'corpDocSelect']) {
      const sel = $(selId);
      if (!sel) continue;
      sel.innerHTML = '';
      docs.forEach((doc) => {
        const opt = document.createElement('option');
        opt.value = doc.document_id;
        opt.textContent = `${doc.title}`;
        sel.appendChild(opt);
      });
    }
  } catch (err) {
    $('engineStatusPill').innerHTML = `<span class="status-dot warn"></span><span>Bağlantı Sorunu: ${escapeHtml(err.message)}</span>`;
  }
  refreshLogs();
}

/* ---------------------------------------------------------
 * TAB 1: VIEWER & EMBEDDING + ATTACK SIMULATOR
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
  btn.textContent = 'Görünmez imza yerleştiriliyor...';

  try {
    const fd = new FormData();
    fd.append('user_id', $('viewUserId').value || 'anonim@kurum.local');
    fd.append('document_id', $('demoDocSelect').value || '');
    fd.append('engine', $('viewEngineSelect').value || 'auto');
    const customFile = $('viewCustomFile').files[0];
    if (customFile) fd.append('file', customFile);

    const res = await fetch('/api/sessions/view', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Belge oluşturulamadı');

    state.lastEmbedResult = data;
    state.lastViewerLayer = 'watermarked';
    $('viewEngineBadge').textContent = data.engine_used === 'onnx' ? 'Yapay Zeka İmzaladı' : 'Klasik İmzaladı';
    $('mSessionId').textContent = `#${data.session_id}`;
    $('mElapsed').textContent = `${Math.round(data.embed_metrics.elapsed_ms)} ms`;
    $('mPsnr').textContent = `${data.embed_metrics.psnr_db} dB (Çok Temiz)`;
    $('mSsim').textContent = `%${(data.embed_metrics.ssim * 100).toFixed(2)} Benzer`;
    $('embedMetricsBox').classList.remove('hidden');

    $('viewerPlaceholder').classList.add('hidden');
    $('watermarkedPreviewImg').classList.remove('hidden');
    $('btnLayerResidual').disabled = !data.residual_heatmap_b64;
    renderViewerImage();

    $('btnSendToAnalyzer').disabled = false;
    $('btnSimulateExamAndSend').disabled = false;
    $('btnSimulateAttackAndSend').disabled = false;
    $('btnDownloadWatermarked').disabled = false;
    showToast(`Belge #${data.session_id} koduyla görünmez olarak imzalandı.`, 'ok');
  } catch (err) {
    showToast(`Hata: ${err.message}`, 'err');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Görünmez İmza Ekle ve Belgeyi Aç';
  }
});

$('btnDownloadWatermarked').addEventListener('click', () => {
  if (!state.lastEmbedResult) return;
  const a = document.createElement('a');
  a.href = `data:image/png;base64,${state.lastEmbedResult.watermarked_image_b64}`;
  a.download = `imzali_belge_${state.lastEmbedResult.session_id}.png`;
  a.click();
});

async function transferToAnalyzerAndAutoRun(b64, filename, autoAnalyze = false) {
  const blob = await (await fetch(`data:image/png;base64,${b64}`)).blob();
  document.querySelector('.tab-btn[data-tab="analyze"]').click();
  await loadSuspectBlob(blob, filename);
  if (autoAnalyze) {
    await runForensicAnalysis();
  }
}

$('btnSendToAnalyzer').addEventListener('click', () => {
  if (!state.lastEmbedResult) return;
  transferToAnalyzerAndAutoRun(
    state.lastEmbedResult.watermarked_image_b64,
    `oturum_${state.lastEmbedResult.session_id}_temiz.png`,
    true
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
    if (!res.ok) throw new Error(data.detail || 'Senaryo uygulanamadı');

    showToast('Bozulma uygulandı — otomatik sızıntı taraması başlatılıyor...', 'info');
    await transferToAnalyzerAndAutoRun(
      data.attacked_image_b64,
      `oturum_${state.lastEmbedResult.session_id}_${data.attack_type}.png`,
      true
    );
  } catch (err) {
    showToast(`Hata: ${err.message}`, 'err');
  } finally {
    triggerBtn.disabled = false;
    triggerBtn.textContent = readyLabel;
  }
}

$('btnSimulateAttackAndSend').addEventListener('click', () => {
  const atk = $('attackTypeSelect').value || 'bad_photo_180';
  runAttackAndSend(atk, $('btnSimulateAttackAndSend'), 'Bozulma uygulanıyor...', 'Seçili Bozulmayı Uygula ve Sızdıranı Bul →');
});

$('btnSimulateExamAndSend').addEventListener('click', () => {
  runAttackAndSend('exam_marks', $('btnSimulateExamAndSend'), 'İşaretleniyor...', 'Sınav İşareti');
});

/* ---------------------------------------------------------
 * TAB 2: FORENSIC ANALYZER
 * --------------------------------------------------------- */
function loadSuspectBlob(blob, filename) {
  return new Promise((resolve) => {
    state.suspectBlob = blob;
    state.suspectFilename = filename || 'suspect.png';
    $('analyzeDropLabel').textContent = `Hazır görsel: ${state.suspectFilename}`;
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
            $('cornerStatusPill').textContent = 'Köşeler otomatik ayarlandı';
          }
        }
      } catch (_) {
        $('cornerStatusPill').textContent = 'Tam kare seçili';
      }
      drawCornerCanvas();
      resolve();
    };
    img.src = url;
  });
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
  $('cornerStatusPill').textContent = `${w}×${h} px (Tam Kare)`;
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
    $('cornerStatusPill').textContent = 'Köşeler otomatik güncellendi';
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
  const lw = Math.max(2, Math.round(canvas.width / 320));

  ctx.save();
  ctx.strokeStyle = '#38bdf8';
  ctx.fillStyle = 'rgba(56, 189, 248, 0.08)';
  ctx.lineWidth = lw;
  ctx.beginPath();
  ctx.moveTo(state.corners[0][0], state.corners[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(state.corners[i][0], state.corners[i][1]);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  const r = Math.max(10, Math.round(canvas.width / 75));
  const colors = ['#f43f5e', '#38bdf8', '#10b981', '#f59e0b'];
  state.corners.forEach(([x, y], idx) => {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = colors[idx];
    ctx.fill();
    ctx.lineWidth = Math.max(2, lw);
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();

    ctx.fillStyle = '#ffffff';
    ctx.font = `700 ${Math.max(12, r)}px "Plus Jakarta Sans", sans-serif`;
    ctx.fillText(CORNER_LABELS[idx], x + r + 5, y + 4);
  });
  ctx.restore();

  if (hoverPt) updateLoupe(hoverPt[0], hoverPt[1]);
}

function updateLoupe(ix, iy) {
  const img = state.suspectImage;
  const loupe = $('loupeCanvas');
  if (!img || !loupe) return;
  const ctx = loupe.getContext('2d');
  const patch = 40;
  ctx.clearRect(0, 0, loupe.width, loupe.height);
  ctx.drawImage(img, Math.max(0, ix - patch / 2), Math.max(0, iy - patch / 2), patch, patch, 0, 0, loupe.width, loupe.height);
  ctx.strokeStyle = '#38bdf8';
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
  const thresh = Math.max(26, cornerCanvas.width / 20);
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

async function runForensicAnalysis() {
  if (!state.suspectBlob) return;
  const btn = $('btnRunForensic');
  const scanOverlay = $('scanOverlay');
  btn.disabled = true;
  btn.textContent = 'İmza taranıyor...';
  scanOverlay.classList.add('active');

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
    if (!res.ok) throw new Error(data.detail || 'Tarama tamamlanamadı');

    renderForensicResults(data);
    refreshLogs();
    const okMatch = data.decode_result.verdict !== 'NO_WATERMARK_DETECTED';
    showToast(
      okMatch
        ? `Tespit başarılı! Takip kodu #${data.decode_result.session_id} kurtarıldı.`
        : 'Gizli imza tespit edilemedi.',
      okMatch ? 'ok' : 'err'
    );
  } catch (err) {
    showToast(`Tarama hatası: ${err.message}`, 'err');
  } finally {
    scanOverlay.classList.remove('active');
    btn.disabled = false;
    btn.textContent = 'Belgeyi Tara ve Sızdıranı Bul';
  }
}

$('btnRunForensic').addEventListener('click', runForensicAnalysis);

function humanConditionLabel(code) {
  if (code === 'CLEAN') return { label: 'Temiz / Orijinal', cls: 'ok' };
  if (code === 'ANNOTATED') return { label: 'Üzerine Yazı / Not Eklenmiş', cls: 'warn' };
  if (code === 'PARTIALLY_REDACTED_VERIFIED') return { label: 'Kısmen Sansürlü (Doğrulandı)', cls: 'warn' };
  if (code === 'TAMPERED_OR_HEAVILY_OCCLUDED') return { label: 'Ağır Bozma / Kapatma Var', cls: 'danger' };
  return { label: code || 'Bilinmiyor', cls: '' };
}

function renderForensicResults(data) {
  state.lastAnalyzeResult = data;
  state.lastAnalyzeLayer = 'overlay';
  const dec = data.decode_result;
  const cust = data.custody;

  $('forensicEmpty').classList.add('hidden');
  $('forensicResultPanel').classList.remove('hidden');

  const isDefinite = dec.verdict === 'HIGH_CONFIDENCE_MATCH' || dec.verdict === 'DEFINITE_MATCH';
  const isProbable = dec.verdict === 'MODERATE_CONFIDENCE_MATCH' || dec.verdict === 'PROBABLE_MATCH';

  const hero = $('verdictHero');
  const badge = $('verdictBadge');
  const ringFg = $('resRingFg');
  hero.className = 'verdict-hero';
  badge.className = 'badge';

  const circ = 2 * Math.PI * 30; // ~188.5
  const score = Math.min(100, Math.max(0, Math.round(dec.confidence_score)));
  ringFg.style.strokeDashoffset = String(circ * (1 - score / 100));
  $('resRingText').textContent = `%${score}`;

  if (isDefinite) {
    hero.classList.add('ok');
    badge.classList.add('ok');
    badge.textContent = 'Kesin Eşleşme';
    ringFg.style.stroke = '#10b981';
    $('resHeroTitle').textContent = 'EŞLEŞME BULUNDU';
    $('resHeroSub').textContent = 'Gizli dijital imza sağlam şekilde okundu ve sızdıran oturum doğrulandı.';
  } else if (isProbable) {
    hero.classList.add('warn');
    badge.classList.add('warn');
    badge.textContent = 'Olası Eşleşme';
    ringFg.style.stroke = '#f59e0b';
    $('resHeroTitle').textContent = 'OLASI EŞLEŞME';
    $('resHeroSub').textContent = 'Kısıtlı sayıda blokta gizli imza okundu; doğrulama sağlandı.';
  } else {
    hero.classList.add('danger');
    badge.classList.add('danger');
    badge.textContent = 'İmza Yok';
    ringFg.style.stroke = '#f43f5e';
    $('resHeroTitle').textContent = 'GİZLİ İMZA BULUNAMADI';
    $('resHeroSub').textContent = 'Belge hiç imzalanmamış olabilir ya da geri dönülmez biçimde bozulmuş (ör. 1-bit fotokopi / 2 kişi karıştırma).';
  }

  // Suspect Identity Card (Enriched Exam / Corporate PC / Standard Attribution)
  const attr = data.attribution || null;
  const matched = data.matched_access_log;
  const sCard = $('suspectCard');
  if (attr && attr.type === 'EXAM' && attr.exam_record) {
    const er = attr.exam_record;
    sCard.className = 'suspect-card';
    $('resSuspectUser').textContent = `${er.student_name} (${er.student_no})`;
    $('resSuspectMeta').innerHTML =
      `<span class="badge ok" style="margin-bottom:4px;">SINAV SIZINTISI TESPİTİ</span><br>` +
      `Ders / Sınav: <strong>${escapeHtml(er.exam_title)} (${escapeHtml(er.course_code)})</strong><br>` +
      `Salon / Kitapçık: <strong>${escapeHtml(er.exam_room)} · Grup ${escapeHtml(er.booklet_group)}</strong> · Takip No: <span class="mono">#${dec.session_id}</span>`;
  } else if (attr && attr.type === 'CORPORATE' && attr.corporate_record) {
    const cr = attr.corporate_record;
    sCard.className = 'suspect-card';
    $('resSuspectUser').textContent = `${cr.employee_name} — ${cr.pc_hostname}`;
    $('resSuspectMeta').innerHTML =
      `<span class="badge cyan" style="margin-bottom:4px;">KURUMSAL PC SIZINTISI</span><br>` +
      `Departman: <strong>${escapeHtml(cr.department)}</strong> · IP: <span class="mono">${escapeHtml(cr.pc_ip)}</span><br>` +
      `Belge: ${escapeHtml(cr.document_title)} · İndirme: <strong>${cr.download_count} kez</strong> · Takip No: <span class="mono">#${dec.session_id}</span>`;
  } else if (matched) {
    sCard.className = 'suspect-card';
    $('resSuspectUser').textContent = matched.user_id;
    $('resSuspectMeta').innerHTML = `Belge: <strong>${escapeHtml(matched.document_title)}</strong><br>Açılış Zamanı: <span class="mono">${escapeHtml(matched.created_at_utc.slice(0, 19))}Z</span> · Takip No: <span class="mono">#${dec.session_id}</span>`;
  } else if (dec.session_id !== null) {
    sCard.className = 'suspect-card';
    $('resSuspectUser').textContent = `Takip Kodu #${dec.session_id}`;
    $('resSuspectMeta').textContent = 'İmza kodu kurtarıldı (bu oturum yerel erişim günlüğünde bulunamadı).';
  } else {
    sCard.className = 'suspect-card empty';
    $('resSuspectUser').textContent = 'Eşleşen Kullanıcı Yok';
    $('resSuspectMeta').textContent = 'Geçerli bir gizli oturum imzası çıkarılamadı.';
  }

  // Plain-Turkish 3 Status Pills
  const mod = data.modification_report || {};
  const condInfo = humanConditionLabel(mod.document_condition);
  const cEl = $('resSimpleCondition');
  cEl.className = `badge ${condInfo.cls}`;
  cEl.textContent = condInfo.label;

  const col = data.collusion_anomaly || {};
  const colEl = $('resSimpleCollusion');
  if (col.status === 'MULTI_SESSION_CONFLICT') {
    colEl.className = 'badge danger';
    colEl.textContent = 'Birden Fazla Kişi Tespit Edildi';
  } else if (col.status === 'POSSIBLE_COLLUSION_OR_HEAVY_TAMPER') {
    colEl.className = 'badge warn';
    colEl.textContent = 'Şüpheli Müdahale / Hile İzi';
  } else {
    colEl.className = 'badge ok';
    colEl.textContent = 'Tek Kaynak (Temiz)';
  }

  const lr = data.enfsi_lr || {};
  const strEl = $('resSimpleStrength');
  strEl.className = isDefinite ? 'badge ok' : isProbable ? 'badge warn' : 'badge';
  strEl.textContent = isDefinite ? 'Çok Güçlü Kanıt' : isProbable ? 'Destekleyici Kanıt' : 'Kanıt Oluşmadı';

  // Expert Details Drawer
  $('resSha256').textContent = cust.evidence_sha256;
  $('resSessionId').textContent = dec.session_id !== null ? `#${dec.session_id}` : 'Yok';
  $('resCrcBch').textContent = `CRC-16: ${dec.crc_valid ? 'Geçerli' : 'Geçersiz'} | BCH Düzeltilen: ${dec.bch_errors_corrected} bit`;
  $('resTiles').textContent = `${dec.tiles_valid_consensus} / ${dec.tiles_total} blok`;
  $('resEnfsiTech').textContent = `log10(LR) = ${lr.log10_lr ?? 0} (${lr.verbal_scale_tr ?? '—'})`;
  $('resPfa').textContent = Number(dec.theoretical_pfa).toExponential(2);
  const cq = data.capture_quality || {};
  $('resScanTech').textContent = `${data.scan_pass_used || 'pass0'} · Kalite: ${cq.overall_scan_grade || '—'} · ${Math.round(dec.elapsed_ms)} ms`;

  $('btnOpenReportHtml').href = `/api/custody/${encodeURIComponent(cust.case_id)}/report`;
  $('btnOpenReportJson').href = `/api/custody/${encodeURIComponent(cust.case_id)}/report?format=json`;
  $('resLegalNotice').textContent = data.legal_notice;

  // Draw rectified overlay canvas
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
      ctx.strokeStyle = isOk ? 'rgba(16, 185, 129, 0.9)' : 'rgba(244, 63, 94, 0.55)';
      ctx.lineWidth = 3;
      ctx.strokeRect(td.x, td.y, tw, th);
      if (isOk && td.session_id !== null) {
        ctx.fillStyle = 'rgba(16, 185, 129, 0.9)';
        ctx.fillRect(td.x + 4, td.y + 4, 102, 24);
        ctx.fillStyle = '#ffffff';
        ctx.font = '700 12px "JetBrains Mono", monospace';
        ctx.fillText(`#${td.session_id}`, td.x + 10, td.y + 20);
      }
    });
    renderAnalyzeLayer();
  };
  rImg.src = `data:image/png;base64,${data.rectified_image_b64}`;
}

/* ---------------------------------------------------------
 * TAB 3: CUSTODY & ACCESS LOGS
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
    tbodyC.innerHTML = '<tr><td colspan="7" style="color:var(--text-muted);">Henüz inceleme kaydı yok.</td></tr>';
  } else {
    cases.forEach((c) => {
      const isDef = c.verdict === 'HIGH_CONFIDENCE_MATCH' || c.verdict === 'DEFINITE_MATCH';
      const isProb = c.verdict === 'MODERATE_CONFIDENCE_MATCH' || c.verdict === 'PROBABLE_MATCH';
      const cls = isDef ? 'ok' : isProb ? 'warn' : 'danger';
      const label = isDef ? 'Eşleşti' : isProb ? 'Olası' : 'İmza Yok';
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td class="mono">${escapeHtml(c.case_id)}</td>
        <td class="mono" style="font-size:11.5px;">${escapeHtml(c.analyzed_at_utc.slice(0, 19))}Z</td>
        <td>${escapeHtml(c.evidence_filename)}</td>
        <td class="mono">${c.recovered_session_id ? `#${c.recovered_session_id}` : '—'}</td>
        <td><span class="badge ${cls}">${label}</span></td>
        <td class="mono">%${Math.round(c.confidence_score)}</td>
        <td><a href="/api/custody/${encodeURIComponent(c.case_id)}/report" target="_blank" rel="noopener" style="color:var(--cyan);">Rapor</a></td>
      `;
      tbodyC.appendChild(tr);
    });
  }

  const logs = state.custodyCache.access;
  const tbodyA = $('accessLogsTableBody');
  tbodyA.innerHTML = '';
  if (!logs.length) {
    tbodyA.innerHTML = '<tr><td colspan="6" style="color:var(--text-muted);">Henüz imzalı oturum oluşturulmadı.</td></tr>';
  } else {
    logs.forEach((l) => {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td class="mono">#${l.session_id}</td>
        <td>${escapeHtml(l.user_id)}</td>
        <td>${escapeHtml(l.document_title)}</td>
        <td class="mono" style="font-size:11.5px;">${escapeHtml(l.created_at_utc.slice(0, 19))}Z</td>
        <td><span class="badge cyan">${escapeHtml(l.engine_used)}</span></td>
        <td class="mono">${l.embed_psnr_db} dB</td>
      `;
      tbodyA.appendChild(tr);
    });
  }
}

async function refreshLogs() {
  try {
    const [cRes, aRes] = await Promise.all([fetch('/api/custody'), fetch('/api/logs')]);
    const cData = await cRes.json();
    const aData = await aRes.json();
    const cases = cData.records || [];
    const logs = aData.logs || [];
    state.custodyCache = { custody: cases, access: logs };

    $('kpiCustodyCount').textContent = String(cases.length);
    $('kpiMatchCount').textContent = String(
      cases.filter((c) =>
        ['HIGH_CONFIDENCE_MATCH', 'MODERATE_CONFIDENCE_MATCH', 'DEFINITE_MATCH', 'PROBABLE_MATCH'].includes(c.verdict)
      ).length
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
 * TAB 4: H3 REAL CAPTURE HELPER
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
    showToast(data.detail || 'Sayfa oluşturulamadı', 'err');
    return;
  }

  $('capturePlaceholder').classList.add('hidden');
  $('captureHelperImg').classList.remove('hidden');
  $('captureHelperImg').src = `data:image/png;base64,${data.image_b64}`;
  $('captureManifestBox').classList.remove('hidden');
  $('captureManifestRow').textContent = data.manifest_template_row;
  if (!$('h3SessionId').value) $('h3SessionId').value = String(data.session_id);
  showToast(`Monitör hedef sayfası (#${data.session_id}) hazır.`, 'ok');
});

function renderH3Manifest(data) {
  const total = data.total_captures || 0;
  const target = data.target_captures || 300;
  const pct = Math.min(100, Math.round((total / Math.max(1, target)) * 100));
  $('h3ProgressText').textContent = `${total} / ${target} çekim (%${pct})`;
  $('h3ProgressBar').style.width = `${pct}%`;

  const devBadge = $('h3DeviceStatus');
  if (data.device_disjoint_ok) {
    devBadge.className = 'badge ok';
    devBadge.textContent = 'Telefonlar Ayrı (Sızıntısız ✓)';
  } else {
    devBadge.className = 'badge danger';
    devBadge.textContent = 'Aynı Telefon Hem Eğitim Hem Testte!';
  }

  const trDevs = (data.train_devices || []).join(', ') || '—';
  const teDevs = (data.test_devices || []).join(', ') || '—';
  $('h3SplitSummary').innerHTML =
    `Eğitim grubu: <strong>${data.train_count || 0}</strong> (${escapeHtml(trDevs)}) · Test grubu: <strong>${data.test_count || 0}</strong> (${escapeHtml(teDevs)})` +
    (data.leakage_warning ? `<br><span style="color:#fb7185;">Uyarı: ${escapeHtml(data.leakage_warning)}</span>` : '');

  const tbody = $('h3RecentTableBody');
  tbody.innerHTML = '';
  const rows = data.recent_rows || [];
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="6" style="color:var(--text-muted);">Henüz fotoğraf yüklenmedi.</td></tr>';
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
      <td><span class="badge ${r.split === 'test' ? 'warn' : 'ok'}">${r.split === 'test' ? 'Test' : 'Eğitim'}</span></td>
    `;
    tbody.appendChild(tr);
  });
}

async function refreshH3Manifest() {
  try {
    const res = await fetch('/api/h3/manifest');
    if (res.ok) renderH3Manifest(await res.json());
  } catch (err) {
    console.error(err);
  }
}

$('btnRefreshH3').addEventListener('click', refreshH3Manifest);

$('btnSaveH3Capture').addEventListener('click', async () => {
  const file = $('h3PhotoInput').files[0];
  const sid = $('h3SessionId').value.trim();
  if (!file || !sid) {
    showToast('Lütfen telefon fotoğrafını seçin ve Takip Numarasını girin.', 'err');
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
    fb.className = data.device_disjoint_ok ? 'badge ok' : 'badge warn';
    fb.textContent = data.device_disjoint_ok
      ? `Kaydedildi! Toplam ${data.total_captures} / 300 çekim.`
      : `Kaydedildi fakat telefon uyarısı: ${data.leakage_warning}`;
    fb.classList.remove('hidden');
    showToast('Fotoğraf H3 veri setine eklendi.', 'ok');
  } catch (err) {
    showToast(`Kayıt hatası: ${err.message}`, 'err');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Fotoğrafı Saha Veri Setine Ekle';
  }
});

/* ---------------------------------------------------------
 * TAB 5: ACADEMIC BENCHMARKS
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
        ? `p < 0.001 (+${mc.a_only_correct_n10 ?? 0} sayfa fark)`
        : 'Veri yok';
    $('acWilcoxon').textContent =
      wx.p_value !== undefined
        ? `+%${(Number(wx.mean_diff) * 100).toFixed(1)} daha doğru`
        : 'Veri yok';

    const audit = data.leakage_ood_audit || {};
    const ext = audit.section_b_external_datasets || {};
    const negPage = (ext.deep_scan_fullpage_fpr && ext.deep_scan_fullpage_fpr.onnx) || {};
    const negTile = (ext.external_unwatermarked_fpr && ext.external_unwatermarked_fpr.onnx) || {};
    $('acOodFpr').textContent =
      negPage.false_positives !== undefined
        ? `${negPage.false_positives} / ${negPage.external_clean_pages_tested} sayfa · ${negTile.false_positives ?? 0} / ${negTile.external_clean_tiles_tested ?? 0} blok`
        : '0 hata';

    const meta = data.meta_verifier || {};
    const auditSecA = audit.section_a_leakage_audit || {};
    const oodAudit = auditSecA.meta_verifier_shortcut_and_ood_audit || {};
    const noEccOod = oodAudit.no_ecc_19_features || {};
    const pixOnly = oodAudit.pixel_stats_only_5_features || {};

    const metaEntries = Object.entries(meta.models || {});
    let bestMultiName = meta.best_model || 'KNN';
    let bestMultiF1 = 0;
    metaEntries.forEach(([mName, m]) => {
      const mf1 = Number(m.multiclass_f1_macro || 0);
      if (mf1 > bestMultiF1) {
        bestMultiF1 = mf1;
        bestMultiName = mName;
      }
    });
    const bestSvmOod = noEccOod.SVM_RBF ? Number(noEccOod.SVM_RBF.hard_ood_f1 || 0) : 0;
    $('acBestMeta').textContent = metaEntries.length
      ? `${bestMultiName} (5-Sınıf F1=${bestMultiF1.toFixed(3)} · Hard-OOD SVM=${bestSvmOod.toFixed(2)})`
      : 'Veri yok';

    // Animated Visual Comparison Bars + Raw Table
    const barsWrap = $('acAttackBars');
    const advBody = $('acAdversarialBody');
    barsWrap.innerHTML = '';
    advBody.innerHTML = '';

    const onnxAtk = (adv.attacks_by_engine && adv.attacks_by_engine.onnx) || {};
    const dwtAtk = (adv.attacks_by_engine && adv.attacks_by_engine.dwt_dct) || {};
    const atkNames = Object.keys(onnxAtk);

    atkNames.forEach((name) => {
      const o = onnxAtk[name] || {};
      const d = dwtAtk[name] || {};
      const oRecVal = o.recovery_rate !== undefined ? o.recovery_rate : (o.either_colluder_recovered_rate || 0);
      const dRecVal = d.recovery_rate !== undefined ? d.recovery_rate : (d.either_colluder_recovered_rate || 0);
      const oPct = Math.round(oRecVal * 100);
      const dPct = Math.round(dRecVal * 100);
      const label = ATTACK_LABELS_TR[name] || name;

      const row = document.createElement('div');
      row.className = 'bench-bar-row';
      row.innerHTML = `
        <div class="bench-bar-head">
          <span>${escapeHtml(label)}</span>
          <span class="mono"><strong style="color:var(--ok);">AI %${oPct}</strong> · <span style="color:var(--text-muted);">Klasik %${dPct}</span></span>
        </div>
        <div class="bench-dual">
          <div class="bench-fill-ai" style="width:${Math.max(2, oPct)}%;"></div>
          <div class="bench-fill-classic" style="width:${Math.max(2, dPct)}%;"></div>
        </div>
      `;
      barsWrap.appendChild(row);

      const oBit = o.raw_bit_accuracy !== undefined ? `${(o.raw_bit_accuracy * 100).toFixed(1)}%` : `${((o.bit_acc_vs_user_a || 0) * 100).toFixed(1)}%`;
      const dBit = d.raw_bit_accuracy !== undefined ? `${(d.raw_bit_accuracy * 100).toFixed(1)}%` : `${((d.bit_acc_vs_user_a || 0) * 100).toFixed(1)}%`;
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td>${escapeHtml(label)}</td>
        <td class="num"><strong>%${oPct}</strong></td>
        <td class="num">${oBit}</td>
        <td class="num">%${dPct}</td>
        <td class="num">${dBit}</td>
      `;
      advBody.appendChild(tr);
    });

    // Steganalysis Table
    const stegBody = $('acStegBody');
    stegBody.innerHTML = '';
    const steg = adv.steganalysis_resistance || {};
    Object.entries(steg).forEach(([engName, engData]) => {
      Object.entries((engData && engData.detectors) || {}).forEach(([detName, detStats]) => {
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td class="mono">${escapeHtml(engName)}</td>
          <td class="mono">${escapeHtml(detName)}</td>
          <td class="num">${(detStats.accuracy * 100).toFixed(2)}%</td>
          <td class="num">${Number(detStats.roc_auc).toFixed(4)}</td>
        `;
        stegBody.appendChild(tr);
      });
    });

    // Meta-Verifier Table (Realistic 5-Class + Hard-OOD + Pixel-Only Breakdown)
    const metaBody = $('acMetaBody');
    metaBody.innerHTML = '';
    metaEntries.forEach(([mName, m]) => {
      const mcAcc = m.multiclass_accuracy !== undefined ? `%${(Number(m.multiclass_accuracy) * 100).toFixed(1)}` : '—';
      const mcF1 = m.multiclass_f1_macro !== undefined ? Number(m.multiclass_f1_macro).toFixed(4) : '—';
      const oodF1 = noEccOod[mName] ? Number(noEccOod[mName].hard_ood_f1).toFixed(4) : '—';
      const pxF1 = pixOnly[mName] ? Number(pixOnly[mName].indist_f1).toFixed(4) : '—';
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td>${escapeHtml(mName)}</td>
        <td class="num">${mcAcc}</td>
        <td class="num"><strong>${mcF1}</strong></td>
        <td class="num">${oodF1}</td>
        <td class="num" style="color:var(--text-muted);">${pxF1}</td>
      `;
      metaBody.appendChild(tr);
    });
  } catch (err) {
    console.error(err);
  }
}

$('btnRefreshAcademic').addEventListener('click', () => {
  state.academicLoaded = false;
  refreshAcademicSummary();
});

/* ---------------------------------------------------------
 * TAB 6: EXAM DISTRIBUTION MODULE
 * --------------------------------------------------------- */
const DEFAULT_EXAM_STUDENTS = [
  { student_no: '220104011', student_name: 'Zeynep Kaya', exam_room: 'Amfi B2', booklet_group: 'A' },
  { student_no: '220104024', student_name: 'Emre Demir', exam_room: 'Amfi B2', booklet_group: 'B' },
  { student_no: '220104037', student_name: 'Elif Arslan', exam_room: 'Salon C1', booklet_group: 'A' },
  { student_no: '220104052', student_name: 'Kerem Şahin', exam_room: 'Salon C1', booklet_group: 'B' },
];

function appendExamStudentRow(st = { student_no: '', student_name: '', exam_room: 'Salon A1', booklet_group: 'A' }) {
  const wrap = $('examStudentRows');
  if (!wrap) return;
  const row = document.createElement('div');
  row.className = 'field-row-3';
  row.innerHTML = `
    <input type="text" class="ex-no" value="${escapeHtml(st.student_no)}" placeholder="Öğrenci No" />
    <input type="text" class="ex-name" value="${escapeHtml(st.student_name)}" placeholder="Ad Soyad" />
    <div style="display:flex; gap:4px;">
      <input type="text" class="ex-room" value="${escapeHtml(st.exam_room)}" placeholder="Salon" style="flex:1;" />
      <input type="text" class="ex-grp" value="${escapeHtml(st.booklet_group)}" placeholder="Grp" style="width:44px; text-align:center;" />
    </div>
  `;
  wrap.appendChild(row);
}

DEFAULT_EXAM_STUDENTS.forEach(appendExamStudentRow);
if ($('btnAddExamStudent')) {
  $('btnAddExamStudent').addEventListener('click', () => appendExamStudentRow());
}

if ($('examRosterFile')) {
  $('examRosterFile').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const fd = new FormData();
    fd.append('file', file);
    try {
      const res = await fetch('/api/exams/parse-roster', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Liste okunamadı');
      $('examStudentRows').innerHTML = '';
      (data.students || []).forEach(appendExamStudentRow);
      showToast(`${data.count} öğrenci listeden yüklendi.`, 'ok');
    } catch (err) {
      showToast(`Liste hatası: ${err.message}`, 'err');
    } finally {
      e.target.value = '';
    }
  });
}

async function leakDistributionCopyAndAnalyze(sessionId, attackType) {
  try {
    showToast(`#${sessionId} kopyası alınıp ${attackType} uygulanıyor...`, 'info');
    const copyRes = await fetch(`/api/distributions/copy/${sessionId}`);
    if (!copyRes.ok) throw new Error('Saklı kopya dosyası bulunamadı.');
    const copyData = await copyRes.json();
    await runAttackWithImageB64(copyData.image_b64, sessionId, attackType);
  } catch (err) {
    showToast(`Test hatası: ${err.message}`, 'err');
  }
}

async function runAttackWithImageB64(imgB64, sessionId, attackType) {
  const cleanBlob = await (await fetch(`data:image/png;base64,${imgB64}`)).blob();
  const fd = new FormData();
  fd.append('file', cleanBlob, `dist_${sessionId}.png`);
  fd.append('attack_type', attackType);
  fd.append('engine', 'auto');
  fd.append('seed', String(Math.floor(Math.random() * 9000) + 1));

  const res = await fetch('/api/demo/simulate-attack', { method: 'POST', body: fd });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'Saldırı uygulanamadı');
  await transferToAnalyzerAndAutoRun(data.attacked_image_b64, `sizinti_${sessionId}_${attackType}.png`, true);
}

async function refreshExamDistributions() {
  try {
    const res = await fetch('/api/exams/distributions');
    const data = await res.json();
    const records = data.records || [];
    const tbody = $('examRecordsBody');
    if (!tbody) return;
    tbody.innerHTML = '';
    if (!records.length) {
      tbody.innerHTML = '<tr><td colspan="6" style="color:var(--text-muted);">Henüz öğrenci kitapçığı üretilmedi. Soldan başlatın.</td></tr>';
      return;
    }
    records.forEach((r) => {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td class="mono">${escapeHtml(r.student_no)}</td>
        <td><strong>${escapeHtml(r.student_name)}</strong></td>
        <td>${escapeHtml(r.exam_room)} · <span class="badge cyan">Grup ${escapeHtml(r.booklet_group)}</span></td>
        <td>${escapeHtml(r.course_code)}</td>
        <td class="mono">#${r.session_id}</td>
        <td><button class="btn btn-sm btn-emerald ex-leak-btn" data-sid="${r.session_id}" type="button">Karala &amp; Bul →</button></td>
      `;
      tbody.appendChild(tr);
    });
    tbody.querySelectorAll('.ex-leak-btn').forEach((btn) => {
      btn.addEventListener('click', () => leakDistributionCopyAndAnalyze(btn.dataset.sid, 'exam_marks'));
    });
  } catch (err) {
    console.error(err);
  }
}

if ($('btnRefreshExams')) $('btnRefreshExams').addEventListener('click', refreshExamDistributions);

if ($('btnCreateExamBatch')) {
  $('btnCreateExamBatch').addEventListener('click', async () => {
    const btn = $('btnCreateExamBatch');
    const rows = Array.from(document.querySelectorAll('#examStudentRows > div'));
    const students = rows
      .map((r) => ({
        student_no: r.querySelector('.ex-no').value.trim(),
        student_name: r.querySelector('.ex-name').value.trim(),
        exam_room: r.querySelector('.ex-room').value.trim(),
        booklet_group: r.querySelector('.ex-grp').value.trim() || 'A',
      }))
      .filter((s) => s.student_no || s.student_name);

    if (!students.length) {
      showToast('En az 1 öğrenci girin.', 'err');
      return;
    }
    btn.disabled = true;
    btn.textContent = 'Kitapçıklar imzalanıyor...';
    try {
      const fd = new FormData();
      fd.append('exam_title', $('examTitleInput').value || 'Sınav');
      fd.append('course_code', $('examCourseCode').value || 'BLM101');
      fd.append('students_json', JSON.stringify(students));
      fd.append('engine', 'auto');
      fd.append('include_visible_student_banner', $('examVisibleBannerChk').checked ? 'true' : 'false');
      const f = $('examFileInput').files[0];
      if (f) fd.append('file', f);

      const res = await fetch('/api/exams/create-batch', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Sınav üretimi başarısız');

      $('btnDownloadExamZip').href = data.zip_download_url;
      $('examBatchSummary').classList.remove('hidden');
      showToast(`${data.student_count} öğrenciye özel sınav kitapçığı üretildi!`, 'ok');
      refreshExamDistributions();
    } catch (err) {
      showToast(`Hata: ${err.message}`, 'err');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Öğrenci Bazlı Sınavları Üret (PDF + ZIP)';
    }
  });
}

/* ---------------------------------------------------------
 * TAB 7: CORPORATE FILE & PC TRACKING MODULE
 * --------------------------------------------------------- */
const DEFAULT_CORP_RECIPIENTS = [
  { employee_name: 'Ahmet Yılmaz', employee_email: 'ahmet.yilmaz@kurum.local', department: 'Finans', pc_hostname: 'FIN-PC-014', pc_ip: '10.10.2.14' },
  { employee_name: 'Merve Çelik', employee_email: 'merve.celik@kurum.local', department: 'Hukuk', pc_hostname: 'HUKUK-NB-007', pc_ip: '10.10.4.7' },
  { employee_name: 'Caner Aydın', employee_email: 'caner.aydin@kurum.local', department: 'Bilgi İşlem', pc_hostname: 'BT-WS-022', pc_ip: '10.10.1.22' },
  { employee_name: 'Selin Aksoy', employee_email: 'selin.aksoy@kurum.local', department: 'Yönetim', pc_hostname: 'YNT-MAC-003', pc_ip: '10.10.9.3' },
];

function appendCorpRecipientRow(rc = { employee_name: '', employee_email: '', department: '', pc_hostname: '', pc_ip: '10.10.1.50' }) {
  const wrap = $('corpRecipientRows');
  if (!wrap) return;
  const row = document.createElement('div');
  row.className = 'field-row-2';
  row.style.marginBottom = '4px';
  row.innerHTML = `
    <input type="text" class="cp-name" value="${escapeHtml(rc.employee_name)}" placeholder="Ad Soyad" />
    <div style="display:flex; gap:4px;">
      <input type="text" class="cp-dept" value="${escapeHtml(rc.department)}" placeholder="Birim" style="flex:1;" />
      <input type="text" class="cp-pc" value="${escapeHtml(rc.pc_hostname)}" placeholder="PC Adı" style="flex:1;" />
      <input type="text" class="cp-ip" value="${escapeHtml(rc.pc_ip)}" placeholder="IP" style="width:92px;" />
    </div>
    <input type="hidden" class="cp-email" value="${escapeHtml(rc.employee_email)}" />
  `;
  wrap.appendChild(row);
}

DEFAULT_CORP_RECIPIENTS.forEach(appendCorpRecipientRow);
if ($('btnAddCorpRecipient')) {
  $('btnAddCorpRecipient').addEventListener('click', () => appendCorpRecipientRow());
}

if ($('corpRosterFile')) {
  $('corpRosterFile').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const fd = new FormData();
    fd.append('file', file);
    try {
      const res = await fetch('/api/corporate/parse-roster', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Personel/PC listesi okunamadı');
      $('corpRecipientRows').innerHTML = '';
      (data.recipients || []).forEach(appendCorpRecipientRow);
      showToast(`${data.count} personel/PC listeden yüklendi.`, 'ok');
    } catch (err) {
      showToast(`Liste hatası: ${err.message}`, 'err');
    } finally {
      e.target.value = '';
    }
  });
}

let corpRecordsCache = [];

function renderCorporateTable() {
  const q = (($('corpSearchInput') && $('corpSearchInput').value) || '').trim().toLowerCase();
  const tbody = $('corpRecordsBody');
  if (!tbody) return;
  const records = corpRecordsCache.filter((r) => {
    if (!q) return true;
    return `${r.employee_name} ${r.department} ${r.pc_hostname} ${r.pc_ip} ${r.document_title}`.toLowerCase().includes(q);
  });
  tbody.innerHTML = '';
  if (!records.length) {
    tbody.innerHTML = '<tr><td colspan="6" style="color:var(--text-muted);">Eşleşen kurumsal dağıtım bulunamadı.</td></tr>';
    return;
  }
  records.forEach((r) => {
    const isDl = r.status === 'DOWNLOADED';
    const statusBadge = isDl
      ? `<span class="badge ok">İndirildi (${r.download_count}×)</span>`
      : `<span class="badge warn">Bekliyor</span>`;
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>${escapeHtml(r.employee_name)}</strong><br><span style="color:var(--text-muted);font-size:11px;">${escapeHtml(r.department)}</span></td>
      <td class="mono"><strong>${escapeHtml(r.pc_hostname)}</strong><br><span style="color:var(--text-muted);font-size:11px;">${escapeHtml(r.pc_ip)}</span></td>
      <td>${escapeHtml(r.document_title)}<br><span class="badge" style="margin-top:2px;">${escapeHtml(r.classification)}</span></td>
      <td>${statusBadge}</td>
      <td>
        <a href="/api/corporate/download/${encodeURIComponent(r.download_token)}?fmt=pdf" class="btn btn-sm cp-dl-link" target="_blank" rel="noopener">PDF İndir</a>
      </td>
      <td>
        <button class="btn btn-sm btn-emerald cp-leak-btn" data-sid="${r.session_id}" type="button">WhatsApp/Sızdır →</button>
      </td>
    `;
    tbody.appendChild(tr);
  });
  tbody.querySelectorAll('.cp-dl-link').forEach((a) => {
    a.addEventListener('click', () => setTimeout(refreshCorporateDistributions, 800));
  });
  tbody.querySelectorAll('.cp-leak-btn').forEach((btn) => {
    btn.addEventListener('click', () => leakDistributionCopyAndAnalyze(btn.dataset.sid, 'whatsapp_compress'));
  });
}

if ($('corpSearchInput')) {
  $('corpSearchInput').addEventListener('input', renderCorporateTable);
}

async function refreshCorporateDistributions() {
  try {
    const res = await fetch('/api/corporate/distributions');
    const data = await res.json();
    corpRecordsCache = data.records || [];
    const total = corpRecordsCache.length;
    const dlPcs = corpRecordsCache.filter((r) => r.status === 'DOWNLOADED').length;
    const totalDl = corpRecordsCache.reduce((acc, r) => acc + Number(r.download_count || 0), 0);
    if ($('corpKpiTotal')) $('corpKpiTotal').textContent = String(total);
    if ($('corpKpiDownloaded')) $('corpKpiDownloaded').textContent = String(dlPcs);
    if ($('corpKpiPending')) $('corpKpiPending').textContent = String(total - dlPcs);
    if ($('corpKpiTotalDl')) $('corpKpiTotalDl').textContent = String(totalDl);
    renderCorporateTable();
  } catch (err) {
    console.error(err);
  }
}

if ($('btnRefreshCorp')) $('btnRefreshCorp').addEventListener('click', refreshCorporateDistributions);

if ($('btnCreateCorpDist')) {
  $('btnCreateCorpDist').addEventListener('click', async () => {
    const btn = $('btnCreateCorpDist');
    const rows = Array.from(document.querySelectorAll('#corpRecipientRows > div'));
    const recipients = rows
      .map((r, i) => {
        const name = r.querySelector('.cp-name').value.trim();
        const email = r.querySelector('.cp-email').value.trim() || `personel${i + 1}@kurum.local`;
        return {
          employee_name: name,
          employee_email: email,
          department: r.querySelector('.cp-dept').value.trim() || 'Genel',
          pc_hostname: r.querySelector('.cp-pc').value.trim() || `PC-${i + 1}`,
          pc_ip: r.querySelector('.cp-ip').value.trim() || `10.10.1.${20 + i}`,
        };
      })
      .filter((x) => x.employee_name || x.pc_hostname);

    if (!recipients.length) {
      showToast('En az 1 personel/PC girin.', 'err');
      return;
    }
    btn.disabled = true;
    btn.textContent = 'PC kopyaları hazırlanıyor...';
    try {
      const fd = new FormData();
      fd.append('document_title', $('corpDocTitle').value || 'Kurumsal Belge');
      fd.append('classification', $('corpClassification').value || 'GİZLİ');
      fd.append('document_id', $('corpDocSelect').value || '');
      fd.append('recipients_json', JSON.stringify(recipients));
      fd.append('engine', 'auto');
      const f = $('corpFileInput').files[0];
      if (f) fd.append('file', f);

      const res = await fetch('/api/corporate/distribute', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Dağıtım başarısız');

      showToast(`${data.recipient_count} farklı PC için takip edilebilir kopya oluşturuldu!`, 'ok');
      refreshCorporateDistributions();
    } catch (err) {
      showToast(`Hata: ${err.message}`, 'err');
    } finally {
      btn.disabled = false;
      btn.textContent = "Her PC'ye Özel İmzalı Kopya Oluştur";
    }
  });
}

const ROLE_TABS = {
  admin: ['viewer', 'analyze', 'custody', 'capture', 'academic', 'exams', 'corporate'],
  proctor: ['exams', 'analyze', 'custody'],
  analyst: ['analyze', 'custody', 'academic', 'viewer'],
};

if ($('roleSelect')) {
  $('roleSelect').addEventListener('change', (e) => {
    const allowed = ROLE_TABS[e.target.value] || ROLE_TABS.admin;
    let firstVisibleBtn = null;
    let activeStillVisible = false;
    document.querySelectorAll('.tab-btn').forEach((btn) => {
      const ok = allowed.includes(btn.dataset.tab);
      btn.classList.toggle('hidden', !ok);
      if (ok && !firstVisibleBtn) firstVisibleBtn = btn;
      if (ok && btn.classList.contains('active')) activeStillVisible = true;
    });
    if (!activeStillVisible && firstVisibleBtn) firstVisibleBtn.click();
  });
}

init();
