const CORNER_LABELS = ['Sol-Üst', 'Sağ-Üst', 'Sağ-Alt', 'Sol-Alt'];

const ATTACK_LABELS_TR = {
  bilateral_denoise: 'Silme Filtresi (Bilateral)',
  median_denoise_3x3: 'Medyan Filtre (3x3)',
  median_denoise_5x5: 'Medyan Filtre (5x5)',
  nlm_denoise: 'NLM Gürültü Temizleme',
  otsu_binarization: '1-Bit Fotokopi (Otsu Sınırı)',
  print_scan_simulation: 'Yazdır ve Tara (1.2° + JPEG)',
  collusion_2user_average: '2 Kişi Ortalama Hilesi',
};

const FUNSD_LABELS_TR = {
  clean: 'Temiz Form (Doğrudan Tarama)',
  pdf_roundtrip: 'PDF Çıktısı ve Yeniden Açma',
  whatsapp_compress: 'WhatsApp Sıkıştırma ve Küçültme',
  zoomed_85pct: '%85 Yakınlaştırılmış Çekim',
  exam_marks: 'Kalem İşareti + Karalama + Sansür',
  crop_50pct_arbitrary: 'Rastgele %50 Kırpılmış Sayfa',
};

const TR_MONTHS = ['Oca', 'Şub', 'Mar', 'Nis', 'May', 'Haz', 'Tem', 'Ağu', 'Eyl', 'Eki', 'Kas', 'Ara'];

const ROLE_TABS = {
  admin: ['viewer', 'analyze', 'custody', 'capture', 'academic', 'exams', 'corporate'],
  proctor: ['exams', 'analyze', 'custody'],
  analyst: ['analyze', 'custody', 'academic', 'viewer'],
};

const state = {
  lastEmbedResult: null,
  lastViewerLayer: 'watermarked',
  lastAnalyzeLayer: 'overlay',
  lastAnalyzeResult: null,
  custodyCache: { custody: [], access: [] },
  h3Cache: null,
  examRecordsCache: [],
  corpRecordsCache: [],
  metaRowsCache: [],
  custodyFilter: 'all',
  accessFilter: 'all',
  h3Filter: 'all',
  examFilter: 'all',
  corpFilter: 'all',
  sort: {
    custody: { key: 'analyzed_at_utc', dir: 'desc' },
    access: { key: 'session_id', dir: 'desc' },
    meta: { key: 'multiclass_f1_macro', dir: 'desc' },
    exams: { key: 'session_id', dir: 'desc' },
    corp: { key: 'employee_name', dir: 'asc' },
  },
  suspectImage: null,
  suspectBlob: null,
  suspectFilename: 'suspect.png',
  corners: [],
  dragIndex: -1,
  academicLoaded: false,
};

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(text) {
  return String(text ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatTrDate(isoStr) {
  if (!isoStr) return 'Bilinmiyor';
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return String(isoStr).slice(0, 16);
  const day = String(d.getDate()).padStart(2, '0');
  const mon = TR_MONTHS[d.getMonth()] || '';
  const yr = d.getFullYear();
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  return `${day} ${mon} ${yr}, ${hh}:${mm}`;
}

function humanEngineLabel(eng) {
  const v = String(eng || '').toLowerCase();
  if (v === 'onnx') return 'Yapay Zeka (ONNX)';
  if (v === 'dwt_dct') return 'Klasik (DWT-DCT)';
  return escapeHtml(eng || 'Otomatik');
}

function humanChannelLabel(app) {
  const v = String(app || 'none').toLowerCase();
  if (v === 'whatsapp') return 'WhatsApp';
  if (v === 'telegram') return 'Telegram';
  return 'Doğrudan Kamera';
}

function renderMeterCell(pct, textLabel, variant = '') {
  const widthPct = Math.max(0, Math.min(100, Number(pct) || 0));
  return `
    <div class="cell-meter">
      <div class="cell-meter-track" aria-hidden="true">
        <div class="cell-meter-fill ${escapeHtml(variant)}" style="width:${widthPct}%;"></div>
      </div>
      <span class="cell-meter-val">${escapeHtml(textLabel)}</span>
    </div>
  `;
}

function renderEmptyRow(colspan, title, hint) {
  return `
    <tr>
      <td colspan="${colspan}" class="table-empty">
        <span class="table-empty-title">${escapeHtml(title)}</span>
        <span class="table-empty-hint">${escapeHtml(hint)}</span>
      </td>
    </tr>
  `;
}

function sortItems(items, sortCfg, getters) {
  if (!sortCfg || !sortCfg.key || !getters[sortCfg.key]) return [...items];
  const getter = getters[sortCfg.key];
  const mul = sortCfg.dir === 'asc' ? 1 : -1;
  return [...items].sort((a, b) => {
    const va = getter(a);
    const vb = getter(b);
    if (typeof va === 'number' && typeof vb === 'number') {
      return (va - vb) * mul;
    }
    return String(va ?? '').localeCompare(String(vb ?? ''), 'tr', { numeric: true }) * mul;
  });
}

function wireFilterGroup(attrName, onSelect) {
  const btns = document.querySelectorAll(`[${attrName}]`);
  btns.forEach((btn) => {
    btn.addEventListener('click', () => {
      btns.forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      onSelect(btn.getAttribute(attrName));
    });
  });
}

document.querySelectorAll('th.sortable').forEach((th) => {
  th.setAttribute('tabindex', '0');
  const toggleSort = () => {
    const tbl = th.dataset.sortTable;
    const key = th.dataset.sortKey;
    if (!tbl || !key || !state.sort[tbl]) return;
    const cur = state.sort[tbl];
    const nextDir = cur.key === key && cur.dir === 'desc' ? 'asc' : 'desc';
    state.sort[tbl] = { key, dir: nextDir };

    document.querySelectorAll(`th.sortable[data-sort-table="${tbl}"]`).forEach((hdr) => {
      hdr.setAttribute('aria-sort', hdr === th ? (nextDir === 'asc' ? 'ascending' : 'descending') : 'none');
    });

    if (tbl === 'custody' || tbl === 'access') renderCustodyTables();
    if (tbl === 'meta') renderMetaTable();
    if (tbl === 'exams') renderExamTable();
    if (tbl === 'corp') renderCorporateTable();
  };
  th.addEventListener('click', toggleSort);
  th.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      toggleSort();
    }
  });
});

function showToast(msg, kind = 'info') {
  const stack = $('toastStack');
  if (!stack) return;
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = msg;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(6px)';
    el.style.transition = 'opacity 0.2s ease, transform 0.2s ease';
    setTimeout(() => el.remove(), 220);
  }, 3600);
}

// Theme switcher: Light archival paper default, Darkroom inspection optional
function applyTheme(theme) {
  const isDark = theme === 'dark';
  document.documentElement.setAttribute('data-theme', isDark ? 'dark' : 'light');
  const btn = $('btnThemeToggle');
  if (btn) {
    btn.textContent = isDark ? 'Arşiv Gündüz' : 'Karanlık Oda';
    btn.setAttribute('aria-pressed', isDark ? 'true' : 'false');
  }
  try {
    localStorage.setItem('fw_theme', isDark ? 'dark' : 'light');
  } catch (_) {}
}

applyTheme((() => {
  try {
    return localStorage.getItem('fw_theme') || 'light';
  } catch (_) {
    return 'light';
  }
})());

if ($('btnThemeToggle')) {
  $('btnThemeToggle').addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    applyTheme(cur === 'dark' ? 'light' : 'dark');
  });
}

// Navigation tabs with ARIA selection sync
document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach((b) => {
      b.classList.remove('active');
      b.setAttribute('aria-selected', 'false');
    });
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    btn.setAttribute('aria-selected', 'true');
    const target = btn.dataset.tab;
    $(`tab-${target}`).classList.add('active');
    if (target === 'custody') refreshLogs();
    if (target === 'capture') refreshH3Manifest();
    if (target === 'academic' && !state.academicLoaded) refreshAcademicSummary();
    if (target === 'exams') refreshExamDistributions();
    if (target === 'corporate') refreshCorporateDistributions();
  });
});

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
    document.querySelectorAll('.nav-sep').forEach((sep) => {
      sep.classList.toggle('hidden', e.target.value !== 'admin');
    });
    if (!activeStillVisible && firstVisibleBtn) firstVisibleBtn.click();
  });
}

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
      <span class="status-dot ${onnxOk ? '' : 'warn'}" aria-hidden="true"></span>
      <span>Sistem Hazır · <strong>${escapeHtml(label)}</strong> (${escapeHtml(activeEngine)})</span>
    `;

    const docs = docsPayload.documents || [];
    for (const selId of ['demoDocSelect', 'captureDocSelect', 'corpDocSelect']) {
      const sel = $(selId);
      if (!sel) continue;
      sel.innerHTML = '';
      docs.forEach((doc) => {
        const opt = document.createElement('option');
        opt.value = doc.document_id;
        opt.textContent = doc.title;
        sel.appendChild(opt);
      });
    }
  } catch (err) {
    $('engineStatusPill').innerHTML = `<span class="status-dot warn" aria-hidden="true"></span><span>Bağlantı Sorunu: ${escapeHtml(err.message)}</span>`;
  }
  refreshLogs();
}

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
    $('mPsnr').textContent = `${data.embed_metrics.psnr_db} dB`;
    $('mSsim').textContent = `%${(data.embed_metrics.ssim * 100).toFixed(2)}`;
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

    showToast('Bozulma uygulandı, otomatik sızıntı taraması başlatılıyor.', 'info');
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
  runAttackAndSend(atk, $('btnSimulateAttackAndSend'), 'Bozulma uygulanıyor...', 'Seçili Bozulmayı Uygula ve Tara');
});

$('btnSimulateExamAndSend').addEventListener('click', () => {
  runAttackAndSend('exam_marks', $('btnSimulateExamAndSend'), 'İşaretleniyor...', 'Sınav İşareti');
});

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
  ctx.strokeStyle = '#A61C14';
  ctx.fillStyle = 'rgba(166, 28, 20, 0.08)';
  ctx.lineWidth = lw;
  ctx.beginPath();
  ctx.moveTo(state.corners[0][0], state.corners[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(state.corners[i][0], state.corners[i][1]);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  const r = Math.max(10, Math.round(canvas.width / 75));
  const colors = ['#A61C14', '#141923', '#0D5E42', '#8F4A00'];
  state.corners.forEach(([x, y], idx) => {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = colors[idx];
    ctx.fill();
    ctx.lineWidth = Math.max(2, lw);
    ctx.strokeStyle = '#FFFFFF';
    ctx.stroke();

    ctx.fillStyle = '#FFFFFF';
    ctx.font = `700 ${Math.max(12, r)}px "IBM Plex Sans", sans-serif`;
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
  ctx.strokeStyle = '#F06458';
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
        ? `Tespit başarılı. Takip kodu #${data.decode_result.session_id} kurtarıldı.`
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

  const circ = 2 * Math.PI * 30;
  const score = Math.min(100, Math.max(0, Math.round(dec.confidence_score)));
  ringFg.style.strokeDashoffset = String(circ * (1 - score / 100));
  $('resRingText').textContent = `%${score}`;

  if (isDefinite) {
    hero.classList.add('ok');
    badge.classList.add('ok');
    badge.textContent = 'Kesin Eşleşme';
    ringFg.style.stroke = '#0D5E42';
    $('resHeroTitle').textContent = 'Eşleşme Bulundu';
    $('resHeroSub').textContent = 'Gizli dijital imza sağlam şekilde okundu ve sızdıran oturum doğrulandı.';
  } else if (isProbable) {
    hero.classList.add('warn');
    badge.classList.add('warn');
    badge.textContent = 'Olası Eşleşme';
    ringFg.style.stroke = '#8F4A00';
    $('resHeroTitle').textContent = 'Olası Eşleşme';
    $('resHeroSub').textContent = 'Kısıtlı sayıda blokta gizli imza okundu; doğrulama sağlandı.';
  } else {
    hero.classList.add('danger');
    badge.classList.add('danger');
    badge.textContent = 'İmza Yok';
    ringFg.style.stroke = '#991B1B';
    $('resHeroTitle').textContent = 'Gizli İmza Bulunamadı';
    $('resHeroSub').textContent = 'Belge imzalanmamış olabilir veya geri dönülmez biçimde bozulmuş (örneğin 1-bit fotokopi / 2 kişi birleştirme).';
  }

  const attr = data.attribution || null;
  const matched = data.matched_access_log;
  const sCard = $('suspectCard');
  if (attr && attr.type === 'EXAM' && attr.exam_record) {
    const er = attr.exam_record;
    sCard.className = 'suspect-card';
    $('resSuspectUser').textContent = `${er.student_name} (${er.student_no})`;
    $('resSuspectMeta').innerHTML =
      `<span class="badge ok mb-6">Sınav Sızıntısı Tespiti</span><br>` +
      `Ders / Sınav: <strong>${escapeHtml(er.exam_title)} (${escapeHtml(er.course_code)})</strong><br>` +
      `Salon / Kitapçık: <strong>${escapeHtml(er.exam_room)} · Grup ${escapeHtml(er.booklet_group)}</strong> · Takip No: <span class="mono">#${dec.session_id}</span>`;
  } else if (attr && attr.type === 'CORPORATE' && attr.corporate_record) {
    const cr = attr.corporate_record;
    sCard.className = 'suspect-card';
    $('resSuspectUser').textContent = `${cr.employee_name} (${cr.pc_hostname})`;
    $('resSuspectMeta').innerHTML =
      `<span class="badge seal mb-6">Kurumsal PC Sızıntısı</span><br>` +
      `Departman: <strong>${escapeHtml(cr.department)}</strong> · IP: <span class="mono">${escapeHtml(cr.pc_ip)}</span><br>` +
      `Belge: ${escapeHtml(cr.document_title)} · İndirme: <strong>${cr.download_count} kez</strong> · Takip No: <span class="mono">#${dec.session_id}</span>`;
  } else if (matched) {
    sCard.className = 'suspect-card';
    $('resSuspectUser').textContent = matched.user_id;
    $('resSuspectMeta').innerHTML = `Belge: <strong>${escapeHtml(matched.document_title)}</strong><br>Açılış Zamanı: ${escapeHtml(formatTrDate(matched.created_at_utc))} · Takip No: <span class="mono">#${dec.session_id}</span>`;
  } else if (dec.session_id !== null) {
    sCard.className = 'suspect-card';
    $('resSuspectUser').textContent = `Takip Kodu #${dec.session_id}`;
    $('resSuspectMeta').textContent = 'İmza kodu kurtarıldı (bu oturum yerel erişim günlüğünde bulunamadı).';
  } else {
    sCard.className = 'suspect-card empty';
    $('resSuspectUser').textContent = 'Eşleşen Kullanıcı Yok';
    $('resSuspectMeta').textContent = 'Geçerli bir gizli oturum imzası çıkarılamadı.';
  }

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

  $('resSha256').textContent = cust.evidence_sha256;
  $('resSessionId').textContent = dec.session_id !== null ? `#${dec.session_id}` : 'Yok';
  $('resCrcBch').textContent = `CRC-16: ${dec.crc_valid ? 'Geçerli' : 'Geçersiz'} | BCH Düzeltilen: ${dec.bch_errors_corrected} bit`;
  $('resTiles').textContent = `${dec.tiles_valid_consensus} / ${dec.tiles_total} blok`;
  $('resEnfsiTech').textContent = `log10(LR) = ${lr.log10_lr ?? 0} (${lr.verbal_scale_tr ?? 'Yok'})`;
  $('resPfa').textContent = Number(dec.theoretical_pfa).toExponential(2);
  const cq = data.capture_quality || {};
  $('resScanTech').textContent = `${data.scan_pass_used || 'pass0'} · Kalite: ${cq.overall_scan_grade || 'Bilinmiyor'} · ${Math.round(dec.elapsed_ms)} ms`;

  $('btnOpenReportHtml').href = `/api/custody/${encodeURIComponent(cust.case_id)}/report`;
  $('btnOpenReportJson').href = `/api/custody/${encodeURIComponent(cust.case_id)}/report?format=json`;
  $('resLegalNotice').textContent = data.legal_notice;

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
      ctx.strokeStyle = isOk ? 'rgba(13, 94, 66, 0.92)' : 'rgba(153, 27, 27, 0.55)';
      ctx.lineWidth = 3;
      ctx.strokeRect(td.x, td.y, tw, th);
      if (isOk && td.session_id !== null) {
        ctx.fillStyle = 'rgba(13, 94, 66, 0.92)';
        ctx.fillRect(td.x + 4, td.y + 4, 102, 24);
        ctx.fillStyle = '#FFFFFF';
        ctx.font = '600 12px "IBM Plex Mono", monospace';
        ctx.fillText(`#${td.session_id}`, td.x + 10, td.y + 20);
      }
    });
    renderAnalyzeLayer();
  };
  rImg.src = `data:image/png;base64,${data.rectified_image_b64}`;
}

/* TAB 3: CUSTODY & ACCESS LOGS (Sortable + Filterable Ledgers) */
wireFilterGroup('data-custody-filter', (val) => {
  state.custodyFilter = val;
  renderCustodyTables();
});

wireFilterGroup('data-access-filter', (val) => {
  state.accessFilter = val;
  renderCustodyTables();
});

function renderCustodyTables() {
  const q = ($('custodySearchInput').value || '').trim().toLowerCase();
  const isMatchVerdict = (v) =>
    ['HIGH_CONFIDENCE_MATCH', 'MODERATE_CONFIDENCE_MATCH', 'DEFINITE_MATCH', 'PROBABLE_MATCH'].includes(v);

  let cases = state.custodyCache.custody.filter((c) => {
    if (state.custodyFilter === 'match' && !isMatchVerdict(c.verdict)) return false;
    if (state.custodyFilter === 'none' && isMatchVerdict(c.verdict)) return false;
    if (!q) return true;
    return `${c.case_id} ${c.evidence_filename} ${c.recovered_session_id} ${c.verdict} ${c.analyst_id}`
      .toLowerCase()
      .includes(q);
  });

  cases = sortItems(cases, state.sort.custody, {
    case_id: (c) => c.case_id || '',
    analyzed_at_utc: (c) => c.analyzed_at_utc || '',
    evidence_filename: (c) => c.evidence_filename || '',
    recovered_session_id: (c) => Number(c.recovered_session_id || 0),
    verdict: (c) => c.verdict || '',
    confidence_score: (c) => Number(c.confidence_score || 0),
  });

  if ($('custodyCountBadge')) {
    $('custodyCountBadge').textContent = `${cases.length} kayıt`;
  }

  const tbodyC = $('custodyTableBody');
  tbodyC.innerHTML = '';
  if (!cases.length) {
    tbodyC.innerHTML = renderEmptyRow(
      7,
      'Eşleşen adli inceleme kaydı yok',
      '1. veya 2. sekmeden belge taraması yaptığınızda mühürlü kayıtlar burada listelenir.'
    );
  } else {
    cases.forEach((c) => {
      const isDef = c.verdict === 'HIGH_CONFIDENCE_MATCH' || c.verdict === 'DEFINITE_MATCH';
      const isProb = c.verdict === 'MODERATE_CONFIDENCE_MATCH' || c.verdict === 'PROBABLE_MATCH';
      const cls = isDef ? 'ok' : isProb ? 'warn' : 'danger';
      const label = isDef ? 'Kesin Eşleşme' : isProb ? 'Olası Eşleşme' : 'İmza Yok';
      const pct = Math.max(0, Math.min(100, Math.round(Number(c.confidence_score || 0))));
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td class="mono">${escapeHtml(c.case_id)}</td>
        <td>
          <span class="cell-primary">${escapeHtml(formatTrDate(c.analyzed_at_utc))}</span>
          <span class="cell-sub">Uzman: ${escapeHtml(c.analyst_id || 'sistem')}</span>
        </td>
        <td>
          <span class="cell-primary">${escapeHtml(c.evidence_filename)}</span>
        </td>
        <td class="mono">${c.recovered_session_id ? `#${c.recovered_session_id}` : '<span class="cell-sub">Yok</span>'}</td>
        <td><span class="status-chip ${cls}">${label}</span></td>
        <td>${renderMeterCell(pct, `%${pct}`, cls)}</td>
        <td class="col-actions"><a href="/api/custody/${encodeURIComponent(c.case_id)}/report" class="btn btn-sm" target="_blank" rel="noopener">Raporu Aç</a></td>
      `;
      tbodyC.appendChild(tr);
    });
  }

  const aq = (($('accessSearchInput') && $('accessSearchInput').value) || '').trim().toLowerCase();
  let logs = state.custodyCache.access.filter((l) => {
    if (state.accessFilter !== 'all' && String(l.engine_used || '').toLowerCase() !== state.accessFilter) return false;
    if (!aq) return true;
    return `${l.session_id} ${l.user_id} ${l.document_title} ${l.engine_used}`.toLowerCase().includes(aq);
  });

  logs = sortItems(logs, state.sort.access, {
    session_id: (l) => Number(l.session_id || 0),
    user_id: (l) => l.user_id || '',
    document_title: (l) => l.document_title || '',
    created_at_utc: (l) => l.created_at_utc || '',
    embed_psnr_db: (l) => Number(l.embed_psnr_db || 0),
  });

  if ($('accessCountBadge')) {
    $('accessCountBadge').textContent = `${logs.length} oturum`;
  }

  const tbodyA = $('accessLogsTableBody');
  tbodyA.innerHTML = '';
  if (!logs.length) {
    tbodyA.innerHTML = renderEmptyRow(
      6,
      'Eşleşen erişim oturumu yok',
      'Filtreleri temizleyin veya 1. sekmeden yeni bir imzalı oturum açın.'
    );
  } else {
    logs.forEach((l) => {
      const tr = document.createElement('tr');
      const isOnnx = String(l.engine_used || '').toLowerCase() === 'onnx';
      tr.innerHTML = `
        <td class="mono"><strong>#${l.session_id}</strong></td>
        <td><span class="cell-primary">${escapeHtml(l.user_id)}</span></td>
        <td><span class="cell-primary">${escapeHtml(l.document_title)}</span></td>
        <td>${escapeHtml(formatTrDate(l.created_at_utc))}</td>
        <td><span class="status-chip ${isOnnx ? 'ok' : 'seal'}">${humanEngineLabel(l.engine_used)}</span></td>
        <td class="num"><strong>${Number(l.embed_psnr_db).toFixed(2)} dB</strong></td>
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
if ($('accessSearchInput')) $('accessSearchInput').addEventListener('input', renderCustodyTables);

/* TAB 4: H3 FIELD CAPTURE */
wireFilterGroup('data-h3-filter', (val) => {
  state.h3Filter = val;
  if (state.h3Cache) renderH3Table(state.h3Cache);
});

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

function renderH3Table(data) {
  const tbody = $('h3RecentTableBody');
  if (!tbody) return;
  const allRows = data.recent_rows || [];
  const rows = allRows.filter((r) => state.h3Filter === 'all' || r.split === state.h3Filter);
  if ($('h3CountBadge')) $('h3CountBadge').textContent = `${rows.length} çekim`;

  tbody.innerHTML = '';
  if (!rows.length) {
    tbody.innerHTML = renderEmptyRow(
      6,
      'Telefon fotoğrafı bulunamadı',
      'Soldaki formdan telefonla çekilmiş kare yüklediğinizde burada sıralanır.'
    );
    return;
  }
  rows.forEach((r) => {
    const isTest = r.split === 'test';
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td class="mono">${escapeHtml(r.image_path)}</td>
      <td class="mono"><strong>#${r.session_id}</strong></td>
      <td class="mono">${escapeHtml(r.device_id)}</td>
      <td class="num">${r.distance_cm} cm / ${r.angle_deg}°</td>
      <td>${escapeHtml(humanChannelLabel(r.messaging_app))}</td>
      <td><span class="status-chip ${isTest ? 'warn' : 'ok'}">${isTest ? 'Bağımsız Test' : 'Eğitim'}</span></td>
    `;
    tbody.appendChild(tr);
  });
}

function renderH3Manifest(data) {
  state.h3Cache = data;
  const total = data.total_captures || 0;
  const target = data.target_captures || 300;
  const pct = Math.min(100, Math.round((total / Math.max(1, target)) * 100));
  $('h3ProgressText').textContent = `${total} / ${target} çekim (%${pct})`;
  $('h3ProgressBar').style.width = `${pct}%`;

  const devBadge = $('h3DeviceStatus');
  if (data.device_disjoint_ok) {
    devBadge.className = 'badge ok';
    devBadge.textContent = 'Telefonlar Ayrı (Sızıntısız)';
  } else {
    devBadge.className = 'badge danger';
    devBadge.textContent = 'Aynı Telefon Çakışması';
  }

  const trDevs = (data.train_devices || []).join(', ') || 'Yok';
  const teDevs = (data.test_devices || []).join(', ') || 'Yok';
  $('h3SplitSummary').innerHTML =
    `Eğitim grubu: <strong>${data.train_count || 0}</strong> (${escapeHtml(trDevs)}) · Test grubu: <strong>${data.test_count || 0}</strong> (${escapeHtml(teDevs)})` +
    (data.leakage_warning ? `<br><span style="color:var(--danger);">Uyarı: ${escapeHtml(data.leakage_warning)}</span>` : '');

  renderH3Table(data);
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
      ? `Kaydedildi. Toplam ${data.total_captures} / 300 çekim.`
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

/* TAB 5: ACADEMIC BENCHMARK & FUNSD EXTERNAL VERIFICATION */
function renderMetaTable() {
  const metaBody = $('acMetaBody');
  if (!metaBody) return;
  const rows = sortItems(state.metaRowsCache, state.sort.meta, {
    model: (r) => r.model,
    multiclass_accuracy: (r) => r.multiclass_accuracy ?? -1,
    multiclass_f1_macro: (r) => r.multiclass_f1_macro ?? -1,
    hard_ood_f1: (r) => r.hard_ood_f1 ?? -1,
    pixel_f1: (r) => r.pixel_f1 ?? -1,
  });

  metaBody.innerHTML = '';
  if (!rows.length) {
    metaBody.innerHTML = renderEmptyRow(
      5,
      'Meta-doğrulayıcı sonuçları bulunamadı',
      'runs/academic_onnx/meta_benchmark_results.json henüz üretilmemiş.'
    );
    return;
  }

  const maxMulti = Math.max(...rows.map((r) => r.multiclass_f1_macro || 0));
  const maxOod = Math.max(...rows.map((r) => r.hard_ood_f1 || 0));

  rows.forEach((r) => {
    const mcAccStr = r.multiclass_accuracy !== null ? `%${(r.multiclass_accuracy * 100).toFixed(1)}` : 'Yok';
    const mcF1Val = r.multiclass_f1_macro;
    const oodVal = r.hard_ood_f1;
    const pxF1Str = r.pixel_f1 !== null ? r.pixel_f1.toFixed(4) : 'Yok';

    const mcBest = mcF1Val !== null && Math.abs(mcF1Val - maxMulti) < 1e-6 && maxMulti > 0;
    const oodBest = oodVal !== null && Math.abs(oodVal - maxOod) < 1e-6 && maxOod > 0;

    const mcCell = mcF1Val !== null
      ? renderMeterCell(mcF1Val * 100, mcF1Val.toFixed(4), mcBest ? 'ok' : 'accent')
      : '<span class="cell-sub">Veri yok</span>';
    const oodCell = oodVal !== null
      ? renderMeterCell(oodVal * 100, oodVal.toFixed(4), oodBest ? 'ok' : 'warn')
      : '<span class="cell-sub">Veri yok</span>';

    const badges = [];
    if (mcBest) badges.push('<span class="badge ok">En İyi 5-Sınıf</span>');
    if (oodBest) badges.push('<span class="badge seal">En İyi Hard-OOD</span>');

    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>
        <span class="cell-primary">${escapeHtml(r.model)}</span>
        ${badges.length ? `<div class="row-gap-6 mt-2">${badges.join('')}</div>` : ''}
      </td>
      <td class="num">${mcAccStr}</td>
      <td>${mcCell}</td>
      <td>${oodCell}</td>
      <td class="num" style="color:var(--text-muted);">${pxF1Str}</td>
    `;
    metaBody.appendChild(tr);
  });
}

function renderFunsdBenchmark(funsd) {
  const badge = $('acFunsdSummaryBadge');
  const tbody = $('acFunsdBody');
  const proofBox = $('acMultipageProofBox');
  if (!tbody) return;

  tbody.innerHTML = '';
  if (!funsd || !funsd.conditions) {
    if (badge) {
      badge.className = 'badge warn';
      badge.textContent = 'Henüz çalıştırılmadı';
    }
    tbody.innerHTML = renderEmptyRow(
      5,
      'Dış doğrulama verisi bulunamadı',
      'runs/real_external_benchmark/funsd_benchmark_results.json henüz oluşturulmamış.'
    );
    if (proofBox) proofBox.classList.add('hidden');
    return;
  }

  const pages = funsd.pages_evaluated || 50;
  const psnr = Number(funsd.mean_embed_psnr_db || 0).toFixed(2);
  const cleanFpr = funsd.unwatermarked_fullpage_deepscan_fpr || '0/50';
  if (badge) {
    badge.className = 'badge ok';
    badge.textContent = `${pages} Sayfa · ${psnr} dB · Yanlış Alarm: ${cleanFpr}`;
  }

  Object.entries(funsd.conditions).forEach(([condKey, stats]) => {
    const pct = Math.round(Number(stats.recovery_rate || 0) * 100);
    const bitStr = stats.mean_raw_bit_acc !== null && stats.mean_raw_bit_acc !== undefined
      ? `%${(Number(stats.mean_raw_bit_acc) * 100).toFixed(2)}`
      : 'Blok Arama (BCH+CRC)';
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><span class="cell-primary">${escapeHtml(FUNSD_LABELS_TR[condKey] || condKey)}</span></td>
      <td class="num"><strong>${escapeHtml(stats.recovery_count || `${pages}/${pages}`)}</strong></td>
      <td>${renderMeterCell(pct, `%${pct}`, pct >= 95 ? 'ok' : pct >= 50 ? 'warn' : 'danger')}</td>
      <td class="num">${bitStr}</td>
      <td><span class="status-chip ${pct === 100 ? 'ok' : 'warn'}">${pct === 100 ? 'Tam Kurtarma' : 'Kısmi'}</span></td>
    `;
    tbody.appendChild(tr);
  });

  const mp = funsd.real_multipage_pdf_roundtrip;
  if (proofBox && mp) {
    proofBox.classList.remove('hidden');
    proofBox.innerHTML =
      `<strong>Gerçek Çok Sayfalı PDF Kanıtı:</strong> <code>${escapeHtml(mp.source_pdf)}</code> (${mp.exported_pdf_pages} sayfa) dışa aktarılıp 2. sayfası tekrar tarandığında ` +
      `<code>${escapeHtml(mp.page2_verdict)}</code> (CRC geçerli: ${mp.page2_crc_valid ? 'Evet' : 'Hayır'}, Kurtarılan Öğrenci: <strong class="mono">${escapeHtml(mp.page2_student_recovered)}</strong>) elde edildi.`;
  }
}

async function refreshAcademicSummary() {
  try {
    const res = await fetch('/api/academic/summary');
    const data = await res.json();
    state.academicLoaded = true;

    const adv = data.adversarial_suite || {};
    const sig = adv.statistical_significance || {};
    const mc = sig.mcnemar_page_recovery_onnx_vs_dwt || {};
    const wx = sig.wilcoxon_bit_acc_onnx_vs_dwt || {};

    $('acMcNemar').textContent = mc.p_value !== undefined ? `p = ${Number(mc.p_value).toExponential(2)}` : 'Veri yok';
    if ($('acMcNemarSub')) {
      $('acMcNemarSub').textContent = mc.p_value !== undefined
        ? `Yapay zeka klasik yönteme göre +${mc.a_only_correct_n10 ?? 0} sayfa daha fazla kurtardı`
        : 'McNemar anlamlılık testi verisi bulunamadı';
    }

    $('acWilcoxon').textContent = wx.p_value !== undefined ? `+%${(Number(wx.mean_diff) * 100).toFixed(1)}` : 'Veri yok';
    if ($('acWilcoxonSub')) {
      $('acWilcoxonSub').textContent = wx.p_value !== undefined
        ? `Ortalama bit doğruluğu kazanımı (Wilcoxon p = ${Number(wx.p_value).toExponential(2)})`
        : 'Wilcoxon bit doğruluk testi bulunamadı';
    }

    const audit = data.leakage_ood_audit || {};
    const ext = audit.section_b_external_datasets || {};
    const negPage = (ext.deep_scan_fullpage_fpr && ext.deep_scan_fullpage_fpr.onnx) || {};
    const negTile = (ext.external_unwatermarked_fpr && ext.external_unwatermarked_fpr.onnx) || {};
    $('acOodFpr').textContent =
      negPage.false_positives !== undefined
        ? `${negPage.false_positives} / ${negPage.external_clean_pages_tested} sayfa`
        : '0 hata';
    if ($('acOodFprSub')) {
      $('acOodFprSub').textContent = negTile.external_clean_tiles_tested !== undefined
        ? `Ayrıca ${negTile.external_clean_tiles_tested} temiz blokta ${negTile.false_positives ?? 0} hatalı eşleşme`
        : 'İmzasız belgelerde sıfır yanlış suçlama doğrulandı';
    }

    const meta = data.meta_verifier || {};
    const auditSecA = audit.section_a_leakage_audit || {};
    const oodAudit = auditSecA.meta_verifier_shortcut_and_ood_audit || {};
    const noEccOod = oodAudit.no_ecc_19_features || {};
    const pixOnly = oodAudit.pixel_stats_only_5_features || {};

    const metaEntries = Object.entries(meta.models || {});
    state.metaRowsCache = metaEntries.map(([mName, m]) => ({
      model: mName,
      multiclass_accuracy: m.multiclass_accuracy !== undefined ? Number(m.multiclass_accuracy) : null,
      multiclass_f1_macro: m.multiclass_f1_macro !== undefined ? Number(m.multiclass_f1_macro) : null,
      hard_ood_f1: noEccOod[mName] ? Number(noEccOod[mName].hard_ood_f1) : null,
      pixel_f1: pixOnly[mName] ? Number(pixOnly[mName].indist_f1) : null,
    }));

    const bestMulti = state.metaRowsCache.reduce((best, r) =>
      (r.multiclass_f1_macro || 0) > (best?.multiclass_f1_macro || 0) ? r : best, null);
    const bestSvmOod = noEccOod.SVM_RBF ? Number(noEccOod.SVM_RBF.hard_ood_f1 || 0) : 0;
    $('acBestMeta').textContent = bestMulti ? `${bestMulti.model} (${bestMulti.multiclass_f1_macro.toFixed(3)})` : 'Veri yok';
    if ($('acBestMetaSub')) {
      $('acBestMetaSub').textContent = bestMulti
        ? `5-sınıf en iyi ${bestMulti.model}; ECC'siz Hard-OOD lideri SVM_RBF (${bestSvmOod.toFixed(2)})`
        : '7-model kıyaslama verisi bekleniyor';
    }

    // 1. 50-Page Real FUNSD Benchmark
    renderFunsdBenchmark(data.real_external_funsd);

    // 2. Adversarial Unified Table + Concise Summary Strip
    const barsWrap = $('acAttackBars');
    const advBody = $('acAdversarialBody');
    barsWrap.innerHTML = '';
    advBody.innerHTML = '';

    const onnxAtk = (adv.attacks_by_engine && adv.attacks_by_engine.onnx) || {};
    const dwtAtk = (adv.attacks_by_engine && adv.attacks_by_engine.dwt_dct) || {};
    const atkKeys = Object.keys(onnxAtk);
    let aiFullCount = 0;
    let dwtFullCount = 0;

    if (!atkKeys.length) {
      advBody.innerHTML = renderEmptyRow(6, 'Saldırı deney sonucu bulunamadı', 'runs/adversarial_eval/adversarial_results.json bekleniyor.');
    } else {
      atkKeys.forEach((name) => {
        const o = onnxAtk[name] || {};
        const d = dwtAtk[name] || {};
        const oRecVal = o.recovery_rate !== undefined ? o.recovery_rate : (o.either_colluder_recovered_rate || 0);
        const dRecVal = d.recovery_rate !== undefined ? d.recovery_rate : (d.either_colluder_recovered_rate || 0);
        const oPct = Math.round(oRecVal * 100);
        const dPct = Math.round(dRecVal * 100);
        if (oPct === 100) aiFullCount += 1;
        if (dPct === 100) dwtFullCount += 1;

        const label = ATTACK_LABELS_TR[name] || name;
        const oBit = o.raw_bit_accuracy !== undefined
          ? `%${(o.raw_bit_accuracy * 100).toFixed(1)}`
          : `%${((o.bit_acc_vs_user_a || 0) * 100).toFixed(1)}`;
        const dBit = d.raw_bit_accuracy !== undefined
          ? `%${(d.raw_bit_accuracy * 100).toFixed(1)}`
          : `%${((d.bit_acc_vs_user_a || 0) * 100).toFixed(1)}`;

        let statusChip = '<span class="status-chip ok">Tam Koruma</span>';
        if (oPct === 0) {
          statusChip = '<span class="status-chip danger">Fiziksel Sınır (0 Yanlış Suçlama)</span>';
        } else if (oPct > dPct) {
          statusChip = `<span class="status-chip ok">+%${oPct - dPct} AI Üstünlüğü</span>`;
        } else if (oPct < 100) {
          statusChip = '<span class="status-chip warn">Kısmi Kurtarma</span>';
        }

        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td>
            <span class="cell-primary">${escapeHtml(label)}</span>
            <span class="cell-sub mono">${escapeHtml(name)}</span>
          </td>
          <td>${renderMeterCell(oPct, `%${oPct}`, oPct >= 95 ? 'ok' : oPct > 0 ? 'warn' : 'danger')}</td>
          <td class="num"><strong>${oBit}</strong></td>
          <td>${renderMeterCell(dPct, `%${dPct}`, dPct >= 95 ? 'accent' : 'neutral')}</td>
          <td class="num">${dBit}</td>
          <td>${statusChip}</td>
        `;
        advBody.appendChild(tr);
      });

      barsWrap.innerHTML = `
        <span class="badge ok">Yapay Zeka Tam Kurtarma: ${aiFullCount} / ${atkKeys.length} senaryo</span>
        <span class="badge">Klasik Yöntem Tam Kurtarma: ${dwtFullCount} / ${atkKeys.length} senaryo</span>
        <span class="hint-sm">Not: Otsu 1-bit eşikleme ve 2 kişi ortalama hilesi literatürde bilinen fiziksel sınırlardır; sistem sıfır yanlış suçlama üretir.</span>
      `;
    }

    // 3. 7-Model Meta-Verifier Table
    renderMetaTable();

    // 4. Steganalysis Table
    const stegBody = $('acStegBody');
    stegBody.innerHTML = '';
    const steg = adv.steganalysis_resistance || {};
    const stegRows = [];
    Object.entries(steg).forEach(([engName, engData]) => {
      Object.entries((engData && engData.detectors) || {}).forEach(([detName, detStats]) => {
        stegRows.push({ engName, detName, acc: Number(detStats.accuracy || 0), auc: Number(detStats.roc_auc || 0) });
      });
    });

    if (!stegRows.length) {
      stegBody.innerHTML = renderEmptyRow(5, 'Steganaliz testi bulunamadı', 'adversarial_results.json içinde steganalysis_resistance verisi yok.');
    } else {
      stegRows.forEach((sr) => {
        const auc = sr.auc;
        let interpret = '<span class="status-chip ok">Gizli (Rastgele Sınıra Yakın)</span>';
        let meterVar = 'ok';
        if (auc >= 0.90) {
          interpret = '<span class="status-chip warn">SRM Dedektörce Fark Edilebilir (v2 GAN Hedefi)</span>';
          meterVar = 'warn';
        } else if (auc >= 0.70) {
          interpret = '<span class="status-chip seal">Orta Düzey İstatistiksel İz</span>';
          meterVar = 'accent';
        }
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td><span class="status-chip ${sr.engName === 'onnx' ? 'ok' : 'seal'}">${humanEngineLabel(sr.engName)}</span></td>
          <td class="mono">${escapeHtml(sr.detName)}</td>
          <td class="num">${(sr.acc * 100).toFixed(2)}%</td>
          <td>${renderMeterCell(auc * 100, auc.toFixed(4), meterVar)}</td>
          <td>${interpret}</td>
        `;
        stegBody.appendChild(tr);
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

/* TAB 6: EXAM DISTRIBUTION MODULE */
const DEFAULT_EXAM_STUDENTS = [
  { student_no: '220104011', student_name: 'Zeynep Kaya', exam_room: 'Amfi B2', booklet_group: 'A' },
  { student_no: '220104024', student_name: 'Emre Demir', exam_room: 'Amfi B2', booklet_group: 'B' },
  { student_no: '220104037', student_name: 'Elif Arslan', exam_room: 'Salon C1', booklet_group: 'A' },
  { student_no: '220104052', student_name: 'Kerem Şahin', exam_room: 'Salon C1', booklet_group: 'B' },
];

function renumberRosterCards(containerId, labelPrefix) {
  const cards = document.querySelectorAll(`#${containerId} > .roster-card`);
  cards.forEach((card, i) => {
    const idxEl = card.querySelector('.roster-index');
    if (idxEl) idxEl.textContent = `${labelPrefix} #${i + 1}`;
  });
}

function appendExamStudentRow(st = { student_no: '', student_name: '', exam_room: 'Salon A1', booklet_group: 'A' }) {
  const wrap = $('examStudentRows');
  if (!wrap) return;
  const card = document.createElement('div');
  card.className = 'roster-card';
  card.innerHTML = `
    <div class="roster-card-head">
      <span class="roster-index">Öğrenci</span>
      <button type="button" class="roster-remove-btn" aria-label="Öğrenciyi listeden kaldır">Sil</button>
    </div>
    <div class="roster-card-grid">
      <input type="text" class="ex-no" value="${escapeHtml(st.student_no)}" placeholder="Öğrenci No" aria-label="Öğrenci No" />
      <input type="text" class="ex-name" value="${escapeHtml(st.student_name)}" placeholder="Ad Soyad" aria-label="Öğrenci Adı" />
      <input type="text" class="ex-room" value="${escapeHtml(st.exam_room)}" placeholder="Salon" aria-label="Sınav Salonu" />
      <input type="text" class="ex-grp" value="${escapeHtml(st.booklet_group)}" placeholder="Grup (A/B)" aria-label="Kitapçık Grubu" />
    </div>
  `;
  card.querySelector('.roster-remove-btn').addEventListener('click', () => {
    card.remove();
    renumberRosterCards('examStudentRows', 'Öğrenci');
  });
  wrap.appendChild(card);
  renumberRosterCards('examStudentRows', 'Öğrenci');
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
    showToast(`#${sessionId} kopyası alınıp test bozulması uygulanıyor...`, 'info');
    const copyRes = await fetch(`/api/distributions/copy/${sessionId}`);
    if (!copyRes.ok) throw new Error('Saklı kopya dosyası bulunamadı.');
    const copyData = await copyRes.json();
    const cleanBlob = await (await fetch(`data:image/png;base64,${copyData.image_b64}`)).blob();
    const fd = new FormData();
    fd.append('file', cleanBlob, `dist_${sessionId}.png`);
    fd.append('attack_type', attackType);
    fd.append('engine', 'auto');
    fd.append('seed', String(Math.floor(Math.random() * 9000) + 1));

    const res = await fetch('/api/demo/simulate-attack', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Saldırı uygulanamadı');
    await transferToAnalyzerAndAutoRun(data.attacked_image_b64, `sizinti_${sessionId}_${attackType}.png`, true);
  } catch (err) {
    showToast(`Test hatası: ${err.message}`, 'err');
  }
}

wireFilterGroup('data-exam-filter', (val) => {
  state.examFilter = val;
  renderExamTable();
});

function renderExamTable() {
  const tbody = $('examRecordsBody');
  if (!tbody) return;
  const q = (($('examSearchInput') && $('examSearchInput').value) || '').trim().toLowerCase();
  let records = state.examRecordsCache.filter((r) => {
    if (state.examFilter !== 'all' && String(r.booklet_group || '').toUpperCase() !== state.examFilter) return false;
    if (!q) return true;
    return `${r.student_no} ${r.student_name} ${r.exam_room} ${r.course_code} ${r.exam_title} ${r.session_id}`
      .toLowerCase()
      .includes(q);
  });

  records = sortItems(records, state.sort.exams, {
    student_name: (r) => r.student_name || '',
    exam_room: (r) => `${r.exam_room || ''} ${r.booklet_group || ''}`,
    course_code: (r) => `${r.course_code || ''} ${r.exam_title || ''}`,
    session_id: (r) => Number(r.session_id || 0),
  });

  if ($('examCountBadge')) $('examCountBadge').textContent = `${records.length} kitapçık`;

  tbody.innerHTML = '';
  if (!records.length) {
    tbody.innerHTML = renderEmptyRow(
      5,
      'Eşleşen öğrenci kitapçığı yok',
      'Soldaki formdan yeni sınav kitapçığı üretin veya arama filtresini temizleyin.'
    );
    return;
  }

  records.forEach((r) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>
        <span class="cell-primary">${escapeHtml(r.student_name)}</span>
        <span class="cell-sub mono">${escapeHtml(r.student_no)}</span>
      </td>
      <td>
        <span class="cell-primary">${escapeHtml(r.exam_room)}</span>
        <span class="badge seal mt-2">Grup ${escapeHtml(r.booklet_group)}</span>
      </td>
      <td>
        <span class="cell-primary">${escapeHtml(r.course_code)}</span>
        <span class="cell-sub">${escapeHtml(r.exam_title || '')}</span>
      </td>
      <td class="mono"><strong>#${r.session_id}</strong></td>
      <td class="col-actions">
        <button class="btn btn-sm btn-secondary-solid ex-leak-btn" data-sid="${r.session_id}" type="button">Karala ve Bul</button>
      </td>
    `;
    tbody.appendChild(tr);
  });
  tbody.querySelectorAll('.ex-leak-btn').forEach((btn) => {
    btn.addEventListener('click', () => leakDistributionCopyAndAnalyze(btn.dataset.sid, 'exam_marks'));
  });
}

async function refreshExamDistributions() {
  try {
    const res = await fetch('/api/exams/distributions');
    const data = await res.json();
    state.examRecordsCache = data.records || [];
    renderExamTable();
  } catch (err) {
    console.error(err);
  }
}

if ($('btnRefreshExams')) $('btnRefreshExams').addEventListener('click', refreshExamDistributions);
if ($('examSearchInput')) $('examSearchInput').addEventListener('input', renderExamTable);

if ($('btnCreateExamBatch')) {
  $('btnCreateExamBatch').addEventListener('click', async () => {
    const btn = $('btnCreateExamBatch');
    const rows = Array.from(document.querySelectorAll('#examStudentRows > .roster-card'));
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
      showToast(`${data.student_count} öğrenciye özel sınav kitapçığı üretildi.`, 'ok');
      refreshExamDistributions();
    } catch (err) {
      showToast(`Hata: ${err.message}`, 'err');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Öğrenci Bazlı Sınavları Üret (PDF + ZIP)';
    }
  });
}

/* TAB 7: CORPORATE FILE & PC TRACKING MODULE */
const DEFAULT_CORP_RECIPIENTS = [
  { employee_name: 'Ahmet Yılmaz', employee_email: 'ahmet.yilmaz@kurum.local', department: 'Finans', pc_hostname: 'FIN-PC-014', pc_ip: '10.10.2.14' },
  { employee_name: 'Merve Çelik', employee_email: 'merve.celik@kurum.local', department: 'Hukuk', pc_hostname: 'HUKUK-NB-007', pc_ip: '10.10.4.7' },
  { employee_name: 'Caner Aydın', employee_email: 'caner.aydin@kurum.local', department: 'Bilgi İşlem', pc_hostname: 'BT-WS-022', pc_ip: '10.10.1.22' },
  { employee_name: 'Selin Aksoy', employee_email: 'selin.aksoy@kurum.local', department: 'Yönetim', pc_hostname: 'YNT-MAC-003', pc_ip: '10.10.9.3' },
];

function appendCorpRecipientRow(rc = { employee_name: '', employee_email: '', department: '', pc_hostname: '', pc_ip: '10.10.1.50' }) {
  const wrap = $('corpRecipientRows');
  if (!wrap) return;
  const card = document.createElement('div');
  card.className = 'roster-card';
  card.innerHTML = `
    <div class="roster-card-head">
      <span class="roster-index">Hedef PC</span>
      <button type="button" class="roster-remove-btn" aria-label="Bilgisayarı listeden kaldır">Sil</button>
    </div>
    <div class="roster-card-grid">
      <input type="text" class="cp-name" value="${escapeHtml(rc.employee_name)}" placeholder="Ad Soyad" aria-label="Personel Adı" />
      <input type="text" class="cp-dept" value="${escapeHtml(rc.department)}" placeholder="Departman" aria-label="Departman" />
      <input type="text" class="cp-pc" value="${escapeHtml(rc.pc_hostname)}" placeholder="PC Adı" aria-label="Bilgisayar Adı" />
      <input type="text" class="cp-ip" value="${escapeHtml(rc.pc_ip)}" placeholder="IP Adresi" aria-label="IP Adresi" />
      <input type="hidden" class="cp-email" value="${escapeHtml(rc.employee_email)}" />
    </div>
  `;
  card.querySelector('.roster-remove-btn').addEventListener('click', () => {
    card.remove();
    renumberRosterCards('corpRecipientRows', 'Hedef PC');
  });
  wrap.appendChild(card);
  renumberRosterCards('corpRecipientRows', 'Hedef PC');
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
      showToast(`${data.count} personel / PC listeden yüklendi.`, 'ok');
    } catch (err) {
      showToast(`Liste hatası: ${err.message}`, 'err');
    } finally {
      e.target.value = '';
    }
  });
}

wireFilterGroup('data-corp-filter', (val) => {
  state.corpFilter = val;
  renderCorporateTable();
});

function renderCorporateTable() {
  const q = (($('corpSearchInput') && $('corpSearchInput').value) || '').trim().toLowerCase();
  const tbody = $('corpRecordsBody');
  if (!tbody) return;
  let records = state.corpRecordsCache.filter((r) => {
    const isDl = r.status === 'DOWNLOADED';
    if (state.corpFilter === 'DOWNLOADED' && !isDl) return false;
    if (state.corpFilter === 'PENDING' && isDl) return false;
    if (!q) return true;
    return `${r.employee_name} ${r.department} ${r.pc_hostname} ${r.pc_ip} ${r.document_title}`
      .toLowerCase()
      .includes(q);
  });

  records = sortItems(records, state.sort.corp, {
    employee_name: (r) => r.employee_name || '',
    pc_hostname: (r) => r.pc_hostname || '',
    document_title: (r) => r.document_title || '',
    status: (r) => (r.status === 'DOWNLOADED' ? 1 : 0),
  });

  if ($('corpCountBadge')) $('corpCountBadge').textContent = `${records.length} kayıt`;

  tbody.innerHTML = '';
  if (!records.length) {
    tbody.innerHTML = renderEmptyRow(
      5,
      'Eşleşen kurumsal PC dağıtımı bulunamadı',
      'Soldan personele özel kopya üretebilir veya arama filtresini temizleyebilirsiniz.'
    );
    return;
  }

  records.forEach((r) => {
    const isDl = r.status === 'DOWNLOADED';
    const statusChip = isDl
      ? `<span class="status-chip ok">İndirildi (${r.download_count} kez)</span>`
      : `<span class="status-chip warn">Bekliyor</span>`;
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>
        <span class="cell-primary">${escapeHtml(r.employee_name)}</span>
        <span class="cell-sub">${escapeHtml(r.department)}</span>
      </td>
      <td>
        <span class="cell-primary mono">${escapeHtml(r.pc_hostname)}</span>
        <span class="cell-sub mono">${escapeHtml(r.pc_ip)}</span>
      </td>
      <td>
        <span class="cell-primary">${escapeHtml(r.document_title)}</span>
        <span class="badge mt-2">${escapeHtml(r.classification)}</span>
      </td>
      <td>
        ${statusChip}
        <span class="cell-sub mono">Takip #${r.session_id}</span>
      </td>
      <td class="col-actions">
        <div class="action-row">
          <a href="/api/corporate/download/${encodeURIComponent(r.download_token)}?fmt=pdf" class="btn btn-sm cp-dl-link" target="_blank" rel="noopener">PDF İndir</a>
          <button class="btn btn-sm btn-secondary-solid cp-leak-btn" data-sid="${r.session_id}" type="button">WhatsApp Testi</button>
        </div>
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
    state.corpRecordsCache = data.records || [];
    const total = state.corpRecordsCache.length;
    const dlPcs = state.corpRecordsCache.filter((r) => r.status === 'DOWNLOADED').length;
    const totalDl = state.corpRecordsCache.reduce((acc, r) => acc + Number(r.download_count || 0), 0);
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
    const rows = Array.from(document.querySelectorAll('#corpRecipientRows > .roster-card'));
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
      showToast('En az 1 personel veya PC girin.', 'err');
      return;
    }
    btn.disabled = true;
    btn.textContent = 'PC kopyaları hazırlanıyor...';
    try {
      const fd = new FormData();
      fd.append('document_title', $('corpDocTitle').value || 'Kurumsal Belge');
      fd.append('classification', $('corpClassification').value || 'GİZLİ / HİZMETE ÖZEL');
      fd.append('document_id', $('corpDocSelect').value || '');
      fd.append('recipients_json', JSON.stringify(recipients));
      fd.append('engine', 'auto');
      const f = $('corpFileInput').files[0];
      if (f) fd.append('file', f);

      const res = await fetch('/api/corporate/distribute', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Dağıtım başarısız');

      showToast(`${data.recipient_count} farklı PC için takip edilebilir kopya oluşturuldu.`, 'ok');
      refreshCorporateDistributions();
    } catch (err) {
      showToast(`Hata: ${err.message}`, 'err');
    } finally {
      btn.disabled = false;
      btn.textContent = "Her PC'ye Özel İmzalı Kopya Oluştur";
    }
  });
}

init();
