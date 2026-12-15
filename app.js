import { YoloDetector, DEFAULT_CLASSES } from './src/detector.js';
import { Tracker } from './src/tracker.js';

const ort = globalThis.ort;
const $ = (id) => document.getElementById(id);

// Warna kelas (palet Okabe-Ito, tetap terbedakan untuk buta warna)
const COLORS = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#CC79A7', '#D55E00', '#0072B2', '#BBBBBB'];
const colorOf = (i) => COLORS[((i % COLORS.length) + COLORS.length) % COLORS.length];

// ---------------------------------------------------------------------------
// Status & pengaturan
// ---------------------------------------------------------------------------
const defaults = { conf: 35, iou: 50, hits: 3, roiTop: 0, roiBottom: 0, tiling: false, gps: false, accel: 'auto', classes: null };
const settings = { ...defaults, ...safeJson(localStorage.getItem('ms.settings'), {}) };
const saveSettings = () => localStorage.setItem('ms.settings', JSON.stringify(settings));

const state = {
  session: null,
  detector: null,
  ep: null,
  modelBuffer: null,
  modelName: '',
  classes: [...DEFAULT_CLASSES],
  mode: 'camera',
  activeKind: 'video', // 'video' | 'mjpeg'
  hasSource: false,
  stream: null,
  hls: null,
  fileUrl: null,
  running: false,
  raf: 0,
  lastW: 0,
  lastH: 0,
  tracker: new Tracker({ minHits: settings.hits }),
  tracks: [],
  findings: safeJson(localStorage.getItem('ms.findings'), []),
  seq: 0,
  gpsWatch: null,
  gpsLast: null,
  wake: null,
  ema: 0,
};
state.seq = state.findings.reduce((m, f) => Math.max(m, f.id), 0);

function safeJson(s, fallback) {
  try {
    return s ? JSON.parse(s) : fallback;
  } catch {
    return fallback;
  }
}

function showMsg(text, kind = 'warn') {
  const m = $('msg');
  m.textContent = text;
  m.dataset.kind = kind;
  m.hidden = !text;
}

function setModelChip(text, kind) {
  const c = $('chipModel');
  c.textContent = text;
  c.dataset.kind = kind;
}

function setEmpty(text, kind) {
  $('emptyText').textContent = text;
  $('empty').dataset.kind = kind || '';
}

// ---------------------------------------------------------------------------
// IndexedDB kecil untuk menyimpan model pilihan pengguna
// ---------------------------------------------------------------------------
function idb() {
  return new Promise((resolve, reject) => {
    const r = indexedDB.open('marine-scanner', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('kv');
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
}
async function idbGet(key) {
  const db = await idb();
  return new Promise((resolve, reject) => {
    const q = db.transaction('kv').objectStore('kv').get(key);
    q.onsuccess = () => resolve(q.result);
    q.onerror = () => reject(q.error);
  });
}
async function idbSet(key, value) {
  const db = await idb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction('kv', 'readwrite');
    tx.objectStore('kv').put(value, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}
async function idbDel(key) {
  const db = await idb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction('kv', 'readwrite');
    tx.objectStore('kv').delete(key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------
function configureOrt() {
  ort.env.wasm.wasmPaths = new URL('vendor/ort/', document.baseURI).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.min(4, navigator.hardwareConcurrency || 2)
    : 1;
}

function readClasses() {
  const list = $('classesTa').value.split('\n').map((s) => s.trim()).filter(Boolean);
  return list.length ? list : [...DEFAULT_CLASSES];
}

function inputShapeOf(session) {
  try {
    const m = session.inputMetadata;
    const meta = Array.isArray(m) ? m[0] : m && m[session.inputNames[0]];
    return (meta && meta.shape) || null;
  } catch {
    return null;
  }
}

function inputSizeOf(session) {
  const s = inputShapeOf(session);
  return s && typeof s[2] === 'number' && s[2] > 0 ? s[2] : 640;
}

function inputChannelsOf(session) {
  const s = inputShapeOf(session);
  return s && typeof s[1] === 'number' && s[1] > 0 ? s[1] : 3;
}

async function createSession(buffer, accel) {
  const order = accel === 'wasm' || !navigator.gpu ? ['wasm'] : ['webgpu', 'wasm'];
  let lastErr;
  for (const ep of order) {
    try {
      const session = await ort.InferenceSession.create(buffer, {
        executionProviders: [ep],
        graphOptimizationLevel: 'all',
      });
      return { session, ep };
    } catch (e) {
      lastErr = e;
      console.warn(`Gagal membuat sesi dengan ${ep}`, e);
    }
  }
  throw lastErr;
}

async function warmup(detector) {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  await detector.runRegion(c, 0, 0, 64, 64, { conf: 0.99, iou: 0.5 });
}

async function loadModel(buffer, name, accel = settings.accel) {
  stopScan();
  state.detector = null;
  setModelChip('Memuat model…', 'warn');
  $('btnScan').disabled = true;
  try {
    let { session, ep } = await createSession(buffer, accel);
    const channels = inputChannelsOf(session);
    if (channels !== 3) {
      if (session.release) await session.release().catch(() => {});
      const err = new Error(
        `Model ini menerima ${channels} kanal input, sedangkan kamera dan video hanya menghasilkan 3 kanal (RGB). ` +
          'Aplikasi ini hanya bisa memakai model yang dilatih dengan gambar RGB (mis. EXP_01_RGB).'
      );
      err.friendly = true;
      throw err;
    }
    state.classes = readClasses();
    let detector = new YoloDetector(ort, session, { classes: state.classes, size: inputSizeOf(session) });
    try {
      await warmup(detector);
    } catch (e) {
      if (ep === 'wasm') throw e;
      console.warn('WebGPU gagal saat pemanasan, beralih ke CPU', e);
      ({ session, ep } = await createSession(buffer, 'wasm'));
      detector = new YoloDetector(ort, session, { classes: state.classes, size: inputSizeOf(session) });
      await warmup(detector);
    }
    state.session = session;
    state.detector = detector;
    state.ep = ep;
    state.modelBuffer = buffer;
    state.modelName = name;

    const mb = (buffer.byteLength / 1048576).toFixed(1);
    const dims = detector.lastDims || [];
    let ncModel = null;
    if (dims.length === 3 && dims[2] !== 6) ncModel = Math.min(dims[1], dims[2]) - 4;
    let info = `${name} · ${mb} MB · input ${detector.size}px · ${state.classes.length} kelas · ${ep === 'webgpu' ? 'WebGPU' : 'CPU'}`;
    if (ncModel !== null && ncModel !== state.classes.length) {
      info += `. Peringatan: model punya ${ncModel} kelas, daftar kelas ada ${state.classes.length}. Samakan urutannya dengan data.yaml.`;
    }
    $('modelInfo').textContent = info;
    setModelChip(ep === 'webgpu' ? 'Model siap · WebGPU' : 'Model siap · CPU', 'ok');
    $('btnReload').disabled = false;
    $('btnScan').disabled = false;
    renderTally();
    if (!ort.env.wasm.numThreads || ort.env.wasm.numThreads < 2) {
      // Hanya info diagnostik; tidak mengganggu pengguna
      console.info('WASM single-thread (halaman belum cross-origin isolated).');
    }
    return true;
  } catch (e) {
    console.error(e);
    state.modelBuffer = null;
    $('btnReload').disabled = true;
    $('btnScan').disabled = false;
    if (e.friendly) {
      setModelChip('Model tidak cocok', 'bad');
      $('modelInfo').textContent = e.message;
    } else {
      setModelChip('Model gagal dimuat', 'bad');
      $('modelInfo').textContent = `Gagal memuat model: ${e.message || e}. Pastikan berkas hasil ekspor ONNX dari Ultralytics (opset 12).`;
    }
    $('secModel').open = true;
    return false;
  }
}

async function autoLoadModel() {
  // Daftar kelas: pengaturan pengguna > models/classes.json > bawaan
  let classes = settings.classes;
  if (!classes) {
    try {
      const r = await fetch('models/classes.json', { cache: 'no-cache' });
      if (r.ok) {
        const j = await r.json();
        classes = Array.isArray(j) ? j : Object.values(j.names || j);
      }
    } catch {
      /* tidak ada classes.json */
    }
  }
  $('classesTa').value = (classes && classes.length ? classes : DEFAULT_CLASSES).join('\n');

  try {
    const saved = await idbGet('model');
    if (saved && saved.buffer) {
      $('btnForget').hidden = false;
      await loadModel(saved.buffer, saved.name || 'model tersimpan');
      return;
    }
  } catch (e) {
    console.warn('IndexedDB tidak tersedia', e);
  }
  try {
    const r = await fetch('models/best.onnx');
    if (r.ok) {
      await loadModel(await r.arrayBuffer(), 'models/best.onnx');
      return;
    }
  } catch {
    /* tidak ada model di server */
  }
  setModelChip('Model belum dimuat', 'warn');
  $('btnScan').disabled = false; // tetap bisa ditekan untuk mendapat petunjuk
}

$('modelIn').addEventListener('change', async (ev) => {
  const f = ev.target.files[0];
  if (!f) return;
  const buffer = await f.arrayBuffer();
  settings.classes = readClasses();
  saveSettings();
  const ok = await loadModel(buffer, f.name);
  if (ok) {
    try {
      await idbSet('model', { name: f.name, buffer });
      $('btnForget').hidden = false;
    } catch (e) {
      showMsg('Model dimuat, tetapi tidak bisa disimpan di perangkat ini. Anda perlu memilihnya lagi saat membuka aplikasi.', 'warn');
    }
  }
  ev.target.value = '';
});

$('btnForget').addEventListener('click', async () => {
  await idbDel('model');
  $('btnForget').hidden = true;
  showMsg('Model tersimpan dihapus. Muat ulang halaman untuk memakai models/best.onnx jika ada.', 'warn');
});

$('btnReload').addEventListener('click', async () => {
  if (!state.modelBuffer) return;
  settings.accel = $('accel').value;
  settings.classes = readClasses();
  saveSettings();
  await loadModel(state.modelBuffer, state.modelName, settings.accel);
});

// ---------------------------------------------------------------------------
// Sumber video
// ---------------------------------------------------------------------------
const video = $('video');
const mjpeg = $('mjpeg');
const overlay = $('overlay');

function activeEl() {
  return state.activeKind === 'mjpeg' ? mjpeg : video;
}
function srcDims() {
  return state.activeKind === 'mjpeg'
    ? { w: mjpeg.naturalWidth, h: mjpeg.naturalHeight }
    : { w: video.videoWidth, h: video.videoHeight };
}
function setKind(kind) {
  state.activeKind = kind;
  video.hidden = kind === 'mjpeg';
  mjpeg.hidden = kind !== 'mjpeg';
}

function fitStage() {
  const { w, h } = srcDims();
  if (!w || !h) return;
  const wrap = $('stageWrap');
  const W = wrap.clientWidth;
  const H = parseFloat(getComputedStyle(wrap).maxHeight) || wrap.clientHeight;
  const r = w / h;
  let sw = W;
  let sh = W / r;
  if (sh > H) {
    sh = H;
    sw = H * r;
  }
  const st = $('stage');
  st.style.width = `${Math.round(sw)}px`;
  st.style.height = `${Math.round(sh)}px`;
  wrap.style.height = `${Math.round(sh)}px`;
  overlay.width = w;
  overlay.height = h;
}
window.addEventListener('resize', fitStage);
window.addEventListener('orientationchange', () => setTimeout(fitStage, 250));
video.addEventListener('loadedmetadata', fitStage);
mjpeg.addEventListener('load', fitStage);

function stopSource() {
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  state.stream = null;
  if (state.hls) {
    state.hls.destroy();
    state.hls = null;
  }
  video.pause();
  video.srcObject = null;
  video.removeAttribute('src');
  video.load();
  mjpeg.removeAttribute('src');
  if (state.fileUrl) {
    URL.revokeObjectURL(state.fileUrl);
    state.fileUrl = null;
  }
  state.hasSource = false;
  state.lastW = 0;
  state.lastH = 0;
  $('btnShot').disabled = true;
  overlay.getContext('2d').clearRect(0, 0, overlay.width, overlay.height);
  $('empty').hidden = false;
  $('stageWrap').style.height = '';
  $('chipSpeed').hidden = true;
}

async function waitForDims(ms = 10000) {
  const t0 = performance.now();
  while (performance.now() - t0 < ms) {
    const { w, h } = srcDims();
    if (w && h) return true;
    await new Promise((r) => setTimeout(r, 100));
  }
  return false;
}

function sourceReady() {
  state.hasSource = true;
  $('empty').hidden = true;
  $('btnShot').disabled = false;
  showMsg('');
  fitStage();
}

function cameraError(e) {
  if (!window.isSecureContext) return 'Kamera hanya bisa dipakai lewat HTTPS atau localhost. Buka aplikasi dari alamat https://.';
  switch (e && e.name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return 'Izin kamera ditolak. Izinkan kamera untuk situs ini di pengaturan browser, lalu tekan Nyalakan kamera lagi.';
    case 'NotFoundError':
    case 'OverconstrainedError':
      return 'Kamera tidak ditemukan. Pilih kamera lain di daftar atau sambungkan kamera USB.';
    case 'NotReadableError':
      return 'Kamera sedang dipakai aplikasi lain. Tutup aplikasi itu lalu coba lagi.';
    default:
      return `Kamera gagal dinyalakan: ${(e && e.message) || e}`;
  }
}

async function refreshCameras() {
  try {
    const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
    const sel = $('camSel');
    const cur = sel.value;
    sel.innerHTML = '<option value="">Kamera belakang (otomatis)</option>';
    devs.forEach((d, i) => {
      const o = document.createElement('option');
      o.value = d.deviceId;
      o.textContent = d.label || `Kamera ${i + 1}`;
      sel.appendChild(o);
    });
    sel.value = cur;
  } catch {
    /* abaikan */
  }
}

async function startCamera() {
  stopSource();
  setKind('video');
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showMsg(cameraError(null), 'bad');
    setEmpty(cameraError(null), 'bad');
    return false;
  }
  const id = $('camSel').value;
  const base = { width: { ideal: 1280 }, height: { ideal: 720 } };
  const constraints = {
    audio: false,
    video: id ? { ...base, deviceId: { exact: id } } : { ...base, facingMode: { ideal: 'environment' } },
  };
  try {
    state.stream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = state.stream;
    video.loop = false;
    await video.play();
    await waitForDims();
    sourceReady();
    refreshCameras();
    return true;
  } catch (e) {
    const t = cameraError(e);
    showMsg(t, 'bad');
    setEmpty(t, 'bad');
    return false;
  }
}

async function startFile(file) {
  stopSource();
  setKind('video');
  state.fileUrl = URL.createObjectURL(file);
  video.crossOrigin = null;
  video.src = state.fileUrl;
  video.loop = true;
  try {
    await video.play();
    await waitForDims();
    $('fileName').textContent = `${file.name}. Video diputar berulang untuk uji model.`;
    sourceReady();
    return true;
  } catch (e) {
    showMsg(`Video tidak bisa diputar: ${e.message || e}`, 'bad');
    return false;
  }
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error(`${src} gagal dimuat`));
    document.head.appendChild(s);
  });
}

async function startUrl() {
  const url = $('urlIn').value.trim();
  if (!url) {
    showMsg('Isi alamat stream dulu.', 'warn');
    return false;
  }
  stopSource();
  let type = $('urlType').value;
  if (type === 'auto') {
    if (/\.m3u8(\?|#|$)/i.test(url)) type = 'hls';
    else if (/\.(mp4|webm|ogv)(\?|#|$)/i.test(url)) type = 'video';
    else type = 'mjpeg';
  }
  try {
    if (type === 'mjpeg') {
      setKind('mjpeg');
      await new Promise((resolve, reject) => {
        mjpeg.onload = resolve;
        mjpeg.onerror = () => reject(new Error('Stream MJPEG tidak bisa dibuka'));
        mjpeg.src = url;
      });
    } else {
      setKind('video');
      video.crossOrigin = 'anonymous';
      video.loop = false;
      if (type === 'hls') {
        if (!window.Hls) await loadScript('vendor/hls.min.js');
        if (window.Hls.isSupported()) {
          state.hls = new window.Hls({ lowLatencyMode: true });
          state.hls.on(window.Hls.Events.ERROR, (_e, d) => {
            if (d.fatal) showMsg(`Stream HLS terputus (${d.details}). Periksa alamat dan CORS server.`, 'bad');
          });
          state.hls.loadSource(url);
          state.hls.attachMedia(video);
        } else {
          video.src = url; // Safari memutar HLS secara native
        }
      } else {
        video.src = url;
      }
      await video.play();
    }
    if (!(await waitForDims())) throw new Error('Tidak ada gambar dari stream');
    sourceReady();
    return true;
  } catch (e) {
    showMsg(`Gagal menghubungkan stream: ${e.message || e}`, 'bad');
    return false;
  }
}

// Pemilih jenis sumber
document.querySelectorAll('.seg button').forEach((b) => {
  b.addEventListener('click', () => {
    state.mode = b.dataset.mode;
    document.querySelectorAll('.seg button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    $('srcCamera').hidden = state.mode !== 'camera';
    $('srcFile').hidden = state.mode !== 'file';
    $('srcUrl').hidden = state.mode !== 'url';
  });
});
$('btnCam').addEventListener('click', startCamera);
$('btnEmptyCam').addEventListener('click', () => {
  document.querySelector('.seg button[data-mode="camera"]').click();
  startCamera();
});
$('camSel').addEventListener('change', () => {
  if (state.hasSource && state.mode === 'camera') startCamera();
});
$('fileIn').addEventListener('change', (ev) => {
  const f = ev.target.files[0];
  if (f) startFile(f);
});
$('btnUrl').addEventListener('click', startUrl);

// ---------------------------------------------------------------------------
// Pemindaian
// ---------------------------------------------------------------------------
function drawTracks(tracks) {
  const c = overlay;
  const g = c.getContext('2d');
  g.clearRect(0, 0, c.width, c.height);
  drawRoi(g, c);
  // Ukuran garis/teks mengikuti ukuran tampil di layar (canvas 1280 px bisa tampil 390 px di HP)
  const sc = c.clientWidth ? c.width / c.clientWidth : 1;
  const lw = Math.max(2, Math.round(2.5 * sc));
  const fs = Math.max(12, Math.round(14 * sc));
  g.font = `700 ${fs}px "Barlow Semi Condensed", system-ui, sans-serif`;
  g.textBaseline = 'alphabetic';
  g.lineJoin = 'round';
  for (const t of tracks) {
    const [x1, y1, x2, y2] = t.box;
    const col = colorOf(t.cls);
    g.lineWidth = lw;
    g.strokeStyle = col;
    g.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `${state.classes[t.cls] || `kelas ${t.cls}`} ${Math.round(t.conf * 100)}%`;
    const tw = g.measureText(label).width + 10;
    const th = fs + 6;
    let ly = y1 - th;
    if (ly < 0) ly = y1;
    const lx = Math.min(Math.max(x1, 0), c.width - tw);
    g.fillStyle = col;
    g.fillRect(lx, ly, tw, th);
    g.fillStyle = '#0e1d28';
    g.fillText(label, lx + 5, ly + fs);
  }
}

function drawRoi(g, c) {
  const top = settings.roiTop / 100;
  const bottom = settings.roiBottom / 100;
  if (!top && !bottom) return;
  g.save();
  g.fillStyle = 'rgba(2, 7, 11, 0.38)';
  if (top) g.fillRect(0, 0, c.width, c.height * top);
  if (bottom) g.fillRect(0, c.height * (1 - bottom), c.width, c.height * bottom);
  g.restore();
}

function makeThumb(el, box, W, H) {
  try {
    const [x1, y1, x2, y2] = box;
    const bw = Math.max(8, x2 - x1);
    const bh = Math.max(8, y2 - y1);
    const sx = Math.max(0, x1 - bw * 0.15);
    const sy = Math.max(0, y1 - bh * 0.15);
    const sw = Math.min(W - sx, bw * 1.3);
    const sh = Math.min(H - sy, bh * 1.3);
    const c = document.createElement('canvas');
    c.height = 112;
    c.width = Math.max(40, Math.min(224, Math.round((112 * sw) / sh)));
    c.getContext('2d').drawImage(el, sx, sy, sw, sh, 0, 0, c.width, c.height);
    return c.toDataURL('image/jpeg', 0.6);
  } catch {
    return null;
  }
}

function addFinding(track, el, W, H) {
  const g = $('gps').checked ? state.gpsLast : null;
  const f = {
    id: ++state.seq,
    t: new Date().toISOString(),
    cls: track.cls,
    conf: Number(track.conf.toFixed(3)),
    lat: g ? g.lat : null,
    lon: g ? g.lon : null,
    acc: g ? Math.round(g.acc) : null,
  };
  state.findings.unshift(f);
  state.thumbs = state.thumbs || new Map();
  const th = makeThumb(el, track.box, W, H);
  if (th) state.thumbs.set(f.id, th);
  localStorage.setItem('ms.findings', JSON.stringify(state.findings.slice(0, 2000)));
  renderTally();
  renderLog();
}

async function tick() {
  if (!state.running) return;
  const { w, h } = srcDims();
  const el = activeEl();
  const notReady = !w || !h || (state.activeKind === 'video' && video.readyState < 2);
  if (notReady) {
    state.raf = requestAnimationFrame(tick);
    return;
  }
  if (w !== state.lastW || h !== state.lastH) {
    state.lastW = w;
    state.lastH = h;
    fitStage();
  }
  const t0 = performance.now();
  let dets;
  try {
    dets = await state.detector.detect(el, w, h, {
      conf: settings.conf / 100,
      iou: settings.iou / 100,
      tiling: settings.tiling,
      roi: { top: settings.roiTop / 100, bottom: settings.roiBottom / 100 },
    });
  } catch (e) {
    await onInferError(e);
    return;
  }
  const dt = performance.now() - t0;
  state.ema = state.ema ? state.ema * 0.8 + dt * 0.2 : dt;
  const tracks = state.tracker.update(dets);
  state.tracks = tracks;
  drawTracks(tracks);
  for (const t of tracks) {
    if (!t.logged) {
      t.logged = true;
      addFinding(t, el, w, h);
    }
  }
  const chip = $('chipSpeed');
  chip.hidden = false;
  chip.textContent = `${Math.round(state.ema)} ms · ${(1000 / state.ema).toFixed(1)} fps`;
  if (state.running) state.raf = requestAnimationFrame(tick);
}

async function onInferError(e) {
  console.error('Inferensi gagal', e);
  if (state.ep === 'webgpu' && state.modelBuffer) {
    showMsg('WebGPU bermasalah di perangkat ini. Beralih ke CPU…', 'warn');
    settings.accel = 'wasm';
    $('accel').value = 'wasm';
    saveSettings();
    const wasRunning = state.running;
    await loadModel(state.modelBuffer, state.modelName, 'wasm');
    if (wasRunning && state.detector) startScan();
    return;
  }
  stopScan();
  showMsg(`Deteksi berhenti karena galat: ${e.message || e}`, 'bad');
}

async function requestWake() {
  try {
    if ('wakeLock' in navigator) state.wake = await navigator.wakeLock.request('screen');
  } catch {
    /* tidak kritis */
  }
}

function startScan() {
  if (state.running) return;
  state.running = true;
  state.tracker = new Tracker({ minHits: settings.hits });
  state.ema = 0;
  const b = $('btnScan');
  b.textContent = 'Hentikan pindai';
  b.dataset.running = 'true';
  requestWake();
  state.raf = requestAnimationFrame(tick);
}

function stopScan() {
  state.running = false;
  cancelAnimationFrame(state.raf);
  const b = $('btnScan');
  b.textContent = 'Mulai pindai';
  b.dataset.running = 'false';
  if (state.wake) {
    state.wake.release().catch(() => {});
    state.wake = null;
  }
  overlay.getContext('2d').clearRect(0, 0, overlay.width, overlay.height);
}

document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && state.running) requestWake();
});

$('btnScan').addEventListener('click', async () => {
  if (state.running) {
    stopScan();
    return;
  }
  if (!state.detector) {
    $('secModel').open = true;
    showMsg('Muat model best.onnx dulu di bagian Model.', 'warn');
    $('secModel').scrollIntoView({ behavior: 'smooth', block: 'start' });
    return;
  }
  if (!state.hasSource) {
    let ok = false;
    if (state.mode === 'camera') ok = await startCamera();
    else if (state.mode === 'url') ok = await startUrl();
    else {
      showMsg('Pilih berkas video dulu.', 'warn');
      $('fileIn').click();
    }
    if (!ok) return;
  }
  showMsg('');
  startScan();
});

// ---------------------------------------------------------------------------
// Papan hitung dan catatan
// ---------------------------------------------------------------------------
function counts() {
  const c = new Array(Math.max(state.classes.length, 1)).fill(0);
  for (const f of state.findings) {
    if (f.cls >= 0 && f.cls < c.length) c[f.cls] += 1;
    else c[f.cls] = (c[f.cls] || 0) + 1;
  }
  return c;
}

function renderTally() {
  const c = counts();
  $('totalNum').textContent = String(state.findings.length);
  const box = $('tally');
  box.textContent = '';
  c.forEach((n, i) => {
    const d = document.createElement('div');
    d.className = 'tally-item';
    d.setAttribute('role', 'listitem');
    d.style.setProperty('--c', colorOf(i));
    d.dataset.zero = String(!n);
    const nn = document.createElement('span');
    nn.className = 'n';
    nn.textContent = String(n || 0);
    const kk = document.createElement('span');
    kk.className = 'k';
    kk.textContent = state.classes[i] || `kelas ${i}`;
    d.append(nn, kk);
    box.appendChild(d);
  });
}

function fmtTime(iso) {
  const d = new Date(iso);
  return d.toLocaleTimeString('id-ID', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function renderLog() {
  const ol = $('log');
  ol.textContent = '';
  const has = state.findings.length > 0;
  $('logCount').textContent = String(state.findings.length);
  $('logEmpty').hidden = has;
  ['btnCsv', 'btnGeo', 'btnClear'].forEach((id) => ($(id).disabled = !has));
  for (const f of state.findings.slice(0, 60)) {
    const li = document.createElement('li');
    li.style.setProperty('--c', colorOf(f.cls));
    const th = state.thumbs && state.thumbs.get(f.id);
    let img;
    if (th) {
      img = document.createElement('img');
      img.src = th;
      img.alt = '';
      img.className = 'thumb';
    } else {
      img = document.createElement('span');
      img.className = 'thumb none';
    }
    const txt = document.createElement('div');
    const t = document.createElement('div');
    t.className = 't';
    t.textContent = state.classes[f.cls] || `kelas ${f.cls}`;
    const m = document.createElement('div');
    m.className = 'm';
    const pos = f.lat != null ? ` · ${f.lat.toFixed(5)}, ${f.lon.toFixed(5)} (±${f.acc} m)` : '';
    m.textContent = `${fmtTime(f.t)} · ${Math.round(f.conf * 100)}%${pos}`;
    txt.append(t, m);
    li.append(img, txt);
    ol.appendChild(li);
  }
}

function download(name, blob) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

const stamp = () => new Date().toISOString().replace(/[-:]/g, '').replace(/\..+/, '').replace('T', '-');

$('btnCsv').addEventListener('click', () => {
  const esc = (v) => (v == null ? '' : `"${String(v).replace(/"/g, '""')}"`);
  const rows = ['id,waktu,kelas,keyakinan,lat,lon,akurasi_m'];
  for (const f of [...state.findings].reverse()) {
    rows.push([f.id, f.t, state.classes[f.cls] || `kelas ${f.cls}`, f.conf, f.lat, f.lon, f.acc].map(esc).join(','));
  }
  download(`temuan-${stamp()}.csv`, new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8' }));
});

$('btnGeo').addEventListener('click', () => {
  const feats = state.findings
    .filter((f) => f.lat != null)
    .map((f) => ({
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [f.lon, f.lat] },
      properties: { id: f.id, waktu: f.t, kelas: state.classes[f.cls] || `kelas ${f.cls}`, keyakinan: f.conf, akurasi_m: f.acc },
    }));
  if (!feats.length) {
    showMsg('Belum ada temuan dengan lokasi. Aktifkan "Catat lokasi GPS" sebelum memindai.', 'warn');
    return;
  }
  download(
    `temuan-${stamp()}.geojson`,
    new Blob([JSON.stringify({ type: 'FeatureCollection', features: feats }, null, 2)], { type: 'application/geo+json' })
  );
});

$('btnClear').addEventListener('click', () => {
  if (!confirm('Hapus semua catatan temuan?')) return;
  state.findings = [];
  state.thumbs = new Map();
  localStorage.removeItem('ms.findings');
  renderTally();
  renderLog();
});

$('btnShot').addEventListener('click', () => {
  const { w, h } = srcDims();
  if (!w) return;
  try {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const g = c.getContext('2d');
    g.drawImage(activeEl(), 0, 0, w, h);
    g.drawImage(overlay, 0, 0, w, h);
    c.toBlob((b) => b && download(`pindai-${stamp()}.png`, b), 'image/png');
  } catch (e) {
    showMsg('Gambar tidak bisa disimpan (sumber video diblokir CORS).', 'bad');
  }
});

// ---------------------------------------------------------------------------
// Pengaturan deteksi, GPS
// ---------------------------------------------------------------------------
function bindRange(id, outId, key, fmt) {
  const el = $(id);
  el.value = settings[key];
  $(outId).textContent = fmt(settings[key]);
  el.addEventListener('input', () => {
    settings[key] = Number(el.value);
    $(outId).textContent = fmt(settings[key]);
    saveSettings();
    if (key === 'hits') state.tracker.minHits = settings.hits;
  });
}
bindRange('conf', 'confOut', 'conf', (v) => `${v}%`);
bindRange('iou', 'iouOut', 'iou', (v) => `${v}%`);
bindRange('hits', 'hitsOut', 'hits', (v) => String(v));
bindRange('roiTop', 'roiTopOut', 'roiTop', (v) => `${v}%`);
bindRange('roiBottom', 'roiBottomOut', 'roiBottom', (v) => `${v}%`);

$('tiling').checked = settings.tiling;
$('tiling').addEventListener('change', () => {
  settings.tiling = $('tiling').checked;
  saveSettings();
});
$('accel').value = settings.accel;

function updateGpsInfo(text) {
  const el = $('gpsInfo');
  el.hidden = false;
  if (text) {
    el.textContent = text;
    return;
  }
  const g = state.gpsLast;
  el.textContent = g ? `GPS: ${g.lat.toFixed(5)}, ${g.lon.toFixed(5)} (±${Math.round(g.acc)} m)` : 'GPS: menunggu sinyal…';
}

function setGps(on) {
  if (state.gpsWatch != null) {
    navigator.geolocation.clearWatch(state.gpsWatch);
    state.gpsWatch = null;
  }
  state.gpsLast = null;
  if (!on) {
    $('gpsInfo').hidden = true;
    return;
  }
  if (!navigator.geolocation || !window.isSecureContext) {
    updateGpsInfo('GPS tidak tersedia. Buka aplikasi lewat HTTPS dan izinkan lokasi.');
    $('gps').checked = false;
    return;
  }
  updateGpsInfo();
  state.gpsWatch = navigator.geolocation.watchPosition(
    (p) => {
      state.gpsLast = { lat: p.coords.latitude, lon: p.coords.longitude, acc: p.coords.accuracy, ts: p.timestamp };
      updateGpsInfo();
    },
    (err) => updateGpsInfo(err.code === 1 ? 'GPS: izin lokasi ditolak.' : 'GPS: sinyal tidak tersedia.'),
    { enableHighAccuracy: true, maximumAge: 2000, timeout: 20000 }
  );
}
$('gps').checked = settings.gps;
$('gps').addEventListener('change', () => {
  settings.gps = $('gps').checked;
  saveSettings();
  setGps(settings.gps);
});

// ---------------------------------------------------------------------------
// Mulai
// ---------------------------------------------------------------------------
async function init() {
  if (!ort) {
    setModelChip('ONNX Runtime tidak termuat', 'bad');
    showMsg('Pustaka ONNX Runtime Web tidak termuat. Periksa folder vendor/ort.', 'bad');
    return;
  }
  configureOrt();
  renderTally();
  renderLog();
  if (settings.gps) setGps(true);
  if (!window.isSecureContext) {
    showMsg('Halaman ini tidak memakai HTTPS, jadi kamera dan GPS diblokir browser. Buka dari alamat https:// atau localhost.', 'bad');
  }
  await autoLoadModel();
}

if ('serviceWorker' in navigator && window.isSecureContext) {
  navigator.serviceWorker
    .register('sw.js')
    .then(() => navigator.serviceWorker.ready)
    .then(() => {
      // Sekali saja: muat ulang agar header isolasi dari service worker aktif (WASM multi-thread).
      if (!self.crossOriginIsolated && !localStorage.getItem('ms.coi')) {
        localStorage.setItem('ms.coi', '1');
        location.reload();
      }
    })
    .catch((e) => console.warn('Service worker tidak aktif', e));
}

init();
