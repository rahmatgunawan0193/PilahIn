// Inti deteksi YOLO untuk ONNX Runtime Web.
// Tidak bergantung pada DOM kecuali saat membuat canvas, sehingga bisa diuji di Node.

export const DEFAULT_CLASSES = [
  'aluminum_can',
  'glass_bottle',
  'plastic_bottle',
  'plastic_cup',
  'plastic_fragment',
  'styrofoam',
];

// ---------------------------------------------------------------------------
// Geometri
// ---------------------------------------------------------------------------
export function letterboxParams(sw, sh, size) {
  const scale = Math.min(size / sw, size / sh);
  const nw = Math.round(sw * scale);
  const nh = Math.round(sh * scale);
  return {
    scale,
    nw,
    nh,
    padX: Math.floor((size - nw) / 2),
    padY: Math.floor((size - nh) / 2),
  };
}

/** RGBA (0-255) -> Float32 CHW (0-1). `out` panjangnya 3*size*size. */
export function rgbaToCHW(rgba, size, out) {
  const n = size * size;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    out[i] = rgba[j] / 255;
    out[n + i] = rgba[j + 1] / 255;
    out[2 * n + i] = rgba[j + 2] / 255;
  }
  return out;
}

function areaOf(d) {
  return Math.max(0, d.x2 - d.x1) * Math.max(0, d.y2 - d.y1);
}

export function iouOf(a, b) {
  const iw = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const ih = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = iw * ih;
  return inter / (areaOf(a) + areaOf(b) - inter + 1e-9);
}

/** NMS per kelas. dets: [{x1,y1,x2,y2,score,cls}] */
export function nmsClassWise(dets, thr) {
  const byCls = new Map();
  for (const d of dets) {
    if (!byCls.has(d.cls)) byCls.set(d.cls, []);
    byCls.get(d.cls).push(d);
  }
  const out = [];
  for (const list of byCls.values()) {
    list.sort((a, b) => b.score - a.score);
    const alive = new Array(list.length).fill(true);
    for (let i = 0; i < list.length; i++) {
      if (!alive[i]) continue;
      out.push(list[i]);
      for (let j = i + 1; j < list.length; j++) {
        if (alive[j] && iouOf(list[i], list[j]) > thr) alive[j] = false;
      }
    }
  }
  return out;
}

/**
 * Gabungkan deteksi dari beberapa pass/tile (mirip NMM di SAHI).
 * Kotak parsial akibat objek terpotong batas tile (IoU tinggi atau
 * intersection-over-smaller tinggi) digabung menjadi union.
 */
export function mergeDets(dets, iouThr = 0.5, iosThr = 0.6) {
  const byCls = new Map();
  for (const d of dets) {
    if (!byCls.has(d.cls)) byCls.set(d.cls, []);
    byCls.get(d.cls).push(d);
  }
  const out = [];
  for (const list of byCls.values()) {
    list.sort((a, b) => b.score - a.score);
    const alive = new Array(list.length).fill(true);
    for (let i = 0; i < list.length; i++) {
      if (!alive[i]) continue;
      const cur = { ...list[i] };
      let changed = true;
      while (changed) {
        changed = false;
        for (let j = i + 1; j < list.length; j++) {
          if (!alive[j]) continue;
          const b = list[j];
          const iw = Math.max(0, Math.min(cur.x2, b.x2) - Math.max(cur.x1, b.x1));
          const ih = Math.max(0, Math.min(cur.y2, b.y2) - Math.max(cur.y1, b.y1));
          const inter = iw * ih;
          const aa = areaOf(cur);
          const ab = areaOf(b);
          const iou = inter / (aa + ab - inter + 1e-9);
          const ios = inter / (Math.min(aa, ab) + 1e-9);
          if (iou > iouThr || ios > iosThr) {
            cur.x1 = Math.min(cur.x1, b.x1);
            cur.y1 = Math.min(cur.y1, b.y1);
            cur.x2 = Math.max(cur.x2, b.x2);
            cur.y2 = Math.max(cur.y2, b.y2);
            alive[j] = false;
            changed = true;
          }
        }
      }
      out.push(cur);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Decode keluaran model
// ---------------------------------------------------------------------------
/**
 * Mendukung tiga format keluaran Ultralytics ONNX:
 *   [1, 4+nc, N]  (default export, kotak xywh di piksel letterbox)
 *   [1, N, 4+nc]
 *   [1, N, 6]     (export dengan nms=True: x1,y1,x2,y2,conf,cls)
 * Hasil dikembalikan dalam koordinat sumber (piksel gambar asli).
 *
 * opts: { nc, conf, iou, lb, sx, sy, sw, sh }
 *   lb = letterboxParams(sw, sh, size); (sx, sy) = pojok region di sumber.
 */
export function decode(data, dims, opts) {
  const { nc, conf, iou, lb, sx = 0, sy = 0, sw, sh } = opts;
  if (dims.length !== 3) throw new Error(`Bentuk keluaran tidak dikenal: [${dims}]`);
  const d1 = dims[1];
  const d2 = dims[2];
  const dets = [];
  const toSrc = (x1, y1, x2, y2, score, cls) => {
    const ax1 = Math.min(Math.max((x1 - lb.padX) / lb.scale, 0), sw) + sx;
    const ay1 = Math.min(Math.max((y1 - lb.padY) / lb.scale, 0), sh) + sy;
    const ax2 = Math.min(Math.max((x2 - lb.padX) / lb.scale, 0), sw) + sx;
    const ay2 = Math.min(Math.max((y2 - lb.padY) / lb.scale, 0), sh) + sy;
    if (ax2 - ax1 < 1 || ay2 - ay1 < 1) return;
    dets.push({ x1: ax1, y1: ay1, x2: ax2, y2: ay2, score, cls });
  };

  let format;
  if (d1 === 4 + nc && d2 > d1) format = 'raw_t'; // [1, C, N]
  else if (d2 === 4 + nc && d1 > d2) format = 'raw'; // [1, N, C]
  else if (d2 === 6) format = 'e2e'; // [1, N, 6]
  else if (d1 > 4 && d2 > d1) format = 'raw_t'; // nc di model berbeda dari daftar kelas
  else if (d2 > 4 && d1 > d2) format = 'raw';
  else throw new Error(`Bentuk keluaran tidak cocok dengan ${nc} kelas: [${dims}]`);

  if (format === 'e2e') {
    for (let i = 0; i < d1; i++) {
      const b = i * 6;
      const score = data[b + 4];
      if (score < conf) continue;
      toSrc(data[b], data[b + 1], data[b + 2], data[b + 3], score, Math.round(data[b + 5]));
    }
    return dets;
  }

  const n = format === 'raw_t' ? d2 : d1;
  const c = format === 'raw_t' ? d1 : d2;
  const ncm = c - 4; // jumlah kelas menurut model
  for (let i = 0; i < n; i++) {
    let best = -1;
    let bestScore = 0;
    for (let k = 0; k < ncm; k++) {
      const s = format === 'raw_t' ? data[(4 + k) * n + i] : data[i * c + 4 + k];
      if (s > bestScore) {
        bestScore = s;
        best = k;
      }
    }
    if (best < 0 || bestScore < conf) continue;
    let cx, cy, w, h;
    if (format === 'raw_t') {
      cx = data[i];
      cy = data[n + i];
      w = data[2 * n + i];
      h = data[3 * n + i];
    } else {
      cx = data[i * c];
      cy = data[i * c + 1];
      w = data[i * c + 2];
      h = data[i * c + 3];
    }
    toSrc(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, bestScore, best);
  }
  return nmsClassWise(dets, iou);
}

// ---------------------------------------------------------------------------
// Detektor
// ---------------------------------------------------------------------------
function defaultCanvasFactory(size) {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(size, size);
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  return c;
}

export class YoloDetector {
  /**
   * @param ort      modul onnxruntime-web (global `ort`)
   * @param session  InferenceSession
   * @param opts     { classes, size, makeCanvas }
   */
  constructor(ort, session, opts = {}) {
    this.ort = ort;
    this.session = session;
    this.classes = opts.classes || DEFAULT_CLASSES;
    this.size = opts.size || 640;
    this.inputName = session.inputNames[0];
    this.outputName = session.outputNames[0];
    this.buf = new Float32Array(3 * this.size * this.size);
    this.canvas = (opts.makeCanvas || defaultCanvasFactory)(this.size);
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    this.lastDims = null; // bentuk keluaran model terakhir
  }

  /** Satu kali inferensi pada region (sx,sy,sw,sh) dari sumber (video/img/canvas). */
  async runRegion(source, sx, sy, sw, sh, { conf, iou }) {
    const S = this.size;
    const lb = letterboxParams(sw, sh, S);
    const ctx = this.ctx;
    ctx.fillStyle = 'rgb(114,114,114)';
    ctx.fillRect(0, 0, S, S);
    ctx.drawImage(source, sx, sy, sw, sh, lb.padX, lb.padY, lb.nw, lb.nh);
    const rgba = ctx.getImageData(0, 0, S, S).data;
    rgbaToCHW(rgba, S, this.buf);
    const tensor = new this.ort.Tensor('float32', this.buf, [1, 3, S, S]);
    const out = await this.session.run({ [this.inputName]: tensor });
    const o = out[this.outputName];
    this.lastDims = Array.from(o.dims);
    return decode(o.data, o.dims, {
      nc: this.classes.length,
      conf,
      iou,
      lb,
      sx,
      sy,
      sw,
      sh,
    });
  }

  /**
   * Deteksi pada frame. `roi` = {top, bottom} (fraksi 0-1 yang diabaikan di atas/bawah),
   * berguna untuk membuang langit/badan kapal. Wilayah yang diproses juga diperbesar ke input
   * model, sehingga objek kecil lebih mudah terdeteksi.
   * Mode `tiling` menjalankan satu pass penuh pada ROI ditambah grid 2x2 (tumpang tindih 20%).
   */
  async detect(source, W, H, { conf = 0.35, iou = 0.5, tiling = false, roi = null } = {}) {
    const top = roi ? Math.min(Math.max(roi.top || 0, 0), 0.9) : 0;
    const bottom = roi ? Math.min(Math.max(roi.bottom || 0, 0), 0.9) : 0;
    const y0 = Math.round(H * top);
    const RH = Math.max(32, Math.round(H * (1 - top - bottom)));
    if (!tiling) return this.runRegion(source, 0, y0, W, RH, { conf, iou });
    const ov = 0.2;
    const cols = 2;
    const rows = 2;
    const tw = Math.round(W / (cols - (cols - 1) * ov));
    const th = Math.round(RH / (rows - (rows - 1) * ov));
    const xs = [];
    const ys = [];
    for (let i = 0; i < cols; i++) xs.push(Math.round(((W - tw) * i) / (cols - 1)));
    for (let j = 0; j < rows; j++) ys.push(y0 + Math.round(((RH - th) * j) / (rows - 1)));
    let all = await this.runRegion(source, 0, y0, W, RH, { conf, iou });
    for (const y of ys) {
      for (const x of xs) {
        const part = await this.runRegion(source, x, y, tw, th, { conf, iou });
        all = all.concat(part);
      }
    }
    return mergeDets(all, iou, 0.6);
  }
}
