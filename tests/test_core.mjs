import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { letterboxParams, decode, mergeDets, nmsClassWise, YoloDetector, DEFAULT_CLASSES } from '../src/detector.js';
import { Tracker } from '../src/tracker.js';
const require = createRequire(import.meta.url);
const ort = require('onnxruntime-web');
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('./node_modules/onnxruntime-web/dist/', import.meta.url).pathname;

const near = (a, b, tol = 1.01) => assert.ok(Math.abs(a - b) <= tol, `${a} vs ${b}`);

// --- letterbox
const lb = letterboxParams(1280, 720, 640);
assert.equal(lb.scale, 0.5); assert.equal(lb.padX, 0); assert.equal(lb.padY, 140);

// --- fake canvas (hanya untuk uji alur, isi piksel nol)
const S = 640;
const calls = [];
const makeCanvas = () => ({ getContext: () => ({
  fillRect() {}, set fillStyle(v) {},
  drawImage(...a) { calls.push(a.slice(1)); },
  getImageData: () => ({ data: new Uint8ClampedArray(S * S * 4) }),
}) });

for (const model of ['synthetic_raw.onnx', 'synthetic_e2e.onnx']) {
  const session = await ort.InferenceSession.create(new URL(model, import.meta.url).pathname, { executionProviders: ['wasm'] });
  const det = new YoloDetector(ort, session, { classes: DEFAULT_CLASSES, size: S, makeCanvas });
  const dets = await det.detect({}, 1280, 720, { conf: 0.35, iou: 0.5 });
  const sorted = [...dets].sort((a, b) => b.score - a.score);
  assert.equal(sorted.length, 2, `${model}: jumlah deteksi ${sorted.length}`);
  // objek 1: letterbox (270,280)-(370,360) -> sumber (540,280)-(740,440), kelas 2
  assert.equal(sorted[0].cls, 2);
  near(sorted[0].x1, 540); near(sorted[0].y1, 280); near(sorted[0].x2, 740); near(sorted[0].y2, 440);
  // objek 2: letterbox (80,185)-(120,215) -> sumber (160,90)-(240,150), kelas 0
  assert.equal(sorted[1].cls, 0);
  near(sorted[1].x1, 160); near(sorted[1].y1, 90); near(sorted[1].x2, 240); near(sorted[1].y2, 150);
  console.log('OK', model, '->', sorted.map(d => `${DEFAULT_CLASSES[d.cls]} ${d.score.toFixed(2)}`).join(', '));
}

// --- tiling: 1 pass penuh + 4 tile = 5 pemanggilan drawImage, hasil digabung
{
  calls.length = 0;
  const session = await ort.InferenceSession.create(new URL('synthetic_raw.onnx', import.meta.url).pathname, { executionProviders: ['wasm'] });
  const det = new YoloDetector(ort, session, { size: S, makeCanvas });
  const dets = await det.detect({}, 1280, 720, { conf: 0.35, iou: 0.5, tiling: true });
  assert.equal(calls.length, 5, `drawImage dipanggil ${calls.length}x`);
  assert.ok(dets.length >= 2, 'tiling harus tetap menghasilkan deteksi');
  const r = calls.map(c => c.slice(0, 4).join(','));
  console.log('OK tiling, region:', r.join(' | '));
}

// --- ROI: wilayah (0, y0, W, RH) dipakai dan koordinat dipetakan kembali ke gambar penuh
{
  calls.length = 0;
  const session = await ort.InferenceSession.create(new URL('synthetic_raw.onnx', import.meta.url).pathname, { executionProviders: ['wasm'] });
  const det = new YoloDetector(ort, session, { size: S, makeCanvas });
  const dets = await det.detect({}, 1280, 720, { conf: 0.35, iou: 0.5, roi: { top: 0.3, bottom: 0.1 } });
  // region = (0,216,1280,432) -> scale .5, nh=216, padY=212. Objek letterbox (270,280)-(370,360):
  // sumber x 540..740, y=(280-212)/.5+216=352 .. (360-212)/.5+216=512
  assert.deepEqual(calls[0].slice(0, 4), [0, 216, 1280, 432]);
  const b = [...dets].sort((p, q) => q.score - p.score)[0];
  near(b.x1, 540); near(b.y1, 352); near(b.x2, 740); near(b.y2, 512);
  console.log('OK ROI', calls[0].slice(0, 4).join(','), '->', [b.x1, b.y1, b.x2, b.y2].map(Math.round).join(','));
}

// --- merge: kotak parsial di batas tile tergabung
{
  const full = { x1: 100, y1: 100, x2: 200, y2: 180, score: 0.8, cls: 1 };
  const part = { x1: 100, y1: 150, x2: 200, y2: 180, score: 0.9, cls: 1 };
  const other = { x1: 400, y1: 400, x2: 440, y2: 430, score: 0.6, cls: 1 };
  const m = mergeDets([full, part, other], 0.5, 0.6);
  assert.equal(m.length, 2);
  const big = m.find(d => d.x1 === 100);
  assert.deepEqual([big.x1, big.y1, big.x2, big.y2], [100, 100, 200, 180]);
  console.log('OK mergeDets');
}

// --- NMS per kelas: kelas berbeda tidak saling menekan
{
  const a = { x1: 0, y1: 0, x2: 100, y2: 100, score: 0.9, cls: 0 };
  const b = { x1: 5, y1: 5, x2: 100, y2: 100, score: 0.8, cls: 1 };
  assert.equal(nmsClassWise([a, b], 0.5).length, 2);
  console.log('OK nms per kelas');
}

// --- tracker
{
  const tr = new Tracker({ minHits: 3, hold: 2 });
  const shown = [];
  for (let f = 0; f < 10; f++) {
    const dets = (f === 5 || f === 6) ? [] : [{ x1: 100 + f, y1: 100, x2: 160 + f, y2: 160, score: 0.8, cls: 3 }];
    shown.push(tr.update(dets).map(t => t.id));
  }
  assert.deepEqual(shown[0], []); assert.deepEqual(shown[1], []);
  assert.ok(shown.slice(2).every(s => s.length === 1 && s[0] === shown[2][0]), JSON.stringify(shown));
  console.log('OK tracker');
}
console.log('SEMUA TES LULUS');
