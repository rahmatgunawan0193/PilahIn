// Uji asap UI: memuat index.html di jsdom, menjalankan app.js sungguhan dengan
// ONNX Runtime asli (model sintetis), kamera/GPS/canvas ditiru.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { JSDOM } from 'jsdom';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const require = createRequire(import.meta.url);

const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8')
  .replace(/<script[\s\S]*?<\/script>/g, '')
  .replace('<head>', `<head><base href="file://${root}/">`);
const dom = new JSDOM(html, { url: 'http://localhost/', pretendToBeVisual: true });
const { window } = dom;
window.isSecureContext = true;

// --- globals untuk app.js
const def = (k, v) => Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true });
def('window', window); def('document', window.document); def('self', window);
def('localStorage', window.localStorage); def('location', window.location);
def('navigator', window.navigator);
def('requestAnimationFrame', (f) => setTimeout(() => f(performance.now()), 5));
def('cancelAnimationFrame', (id) => clearTimeout(id));
def('HTMLElement', window.HTMLElement);
def('confirm', () => true);
def('getComputedStyle', (el) => window.getComputedStyle(el));

// --- ort asli (build Node) memakai berkas vendor/ort via wasmPaths dari app
const ort = require(path.join(here, 'node_modules/onnxruntime-web'));
def('ort', ort);

// --- tiruan canvas/video/GPS/kamera
const drawn = [];
window.HTMLCanvasElement.prototype.getContext = function () {
  const self = this;
  return {
    fillRect() {}, clearRect() {}, strokeRect(...a) { drawn.push(a); }, fillText() {},
    measureText: () => ({ width: 50 }), drawImage() {},
    getImageData: () => ({ data: new Uint8ClampedArray(640 * 640 * 4) }),
    set fillStyle(v) {}, set strokeStyle(v) {}, set lineWidth(v) {}, set font(v) {}, set textBaseline(v) {}, set lineJoin(v) {},
    canvas: self,
  };
};
window.HTMLCanvasElement.prototype.toDataURL = () => 'data:image/jpeg;base64,AAAA';
Object.defineProperty(window.HTMLVideoElement.prototype, 'videoWidth', { get: () => 1280 });
Object.defineProperty(window.HTMLVideoElement.prototype, 'videoHeight', { get: () => 720 });
Object.defineProperty(window.HTMLVideoElement.prototype, 'readyState', { get: () => 4 });
window.HTMLMediaElement.prototype.play = async () => {};
window.HTMLMediaElement.prototype.pause = () => {};
window.HTMLMediaElement.prototype.load = () => {};
Object.defineProperty(navigator, 'mediaDevices', {
  configurable: true,
  value: {
    getUserMedia: async (c) => { globalThis.__constraints = c; return { getTracks: () => [{ stop() {} }] }; },
    enumerateDevices: async () => [{ kind: 'videoinput', deviceId: 'cam1', label: 'Kamera belakang HP' }],
  },
});
const downloads = [];
window.URL.createObjectURL = (b) => { downloads.push(b); return 'blob:x'; };
window.URL.revokeObjectURL = () => {};
window.Element.prototype.scrollIntoView = () => {};
globalThis.URL.createObjectURL = window.URL.createObjectURL;

// --- muat app
const logs = [];
const origErr = console.error;
console.error = (...a) => { logs.push(a.join(' ')); };
await import('../app.js');
console.error = origErr;
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// 1. keadaan awal
assert.equal($('chipModel').textContent, 'Model belum dimuat');
assert.equal($('classesTa').value.split('\n').length, 6);
assert.equal($('totalNum').textContent, '0');
assert.equal($('tally').children.length, 6);
console.log('OK keadaan awal');

// 2. tekan Mulai pindai tanpa model -> petunjuk
$('btnScan').click(); await sleep(50);
assert.match($('msg').textContent, /Muat model/);
console.log('OK petunjuk tanpa model');

// 2b. model 4 kanal ditolak dengan penjelasan, dan tidak dipakai
{
  const b4 = fs.readFileSync(path.join(here, 'synthetic_4ch.onnx'));
  const f4 = { name: 'best_4kanal.onnx', arrayBuffer: async () => b4.buffer.slice(b4.byteOffset, b4.byteOffset + b4.byteLength) };
  Object.defineProperty($('modelIn'), 'files', { value: [f4], configurable: true });
  $('modelIn').dispatchEvent(new window.Event('change'));
  for (let i = 0; i < 100 && !/tidak cocok/.test($('chipModel').textContent); i++) await sleep(100);
  assert.match($('chipModel').textContent, /Model tidak cocok/);
  assert.match($('modelInfo').textContent, /4 kanal/);
  assert.equal($('btnForget').hidden, true, 'model yang ditolak tidak boleh tersimpan');
  console.log('OK model 4 kanal ditolak:', $('modelInfo').textContent.slice(0, 60) + '…');
}

// 3. pilih model (sintetis)
const buf = fs.readFileSync(path.join(here, 'synthetic_raw.onnx'));
const fakeFile = { name: 'best.onnx', arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) };
Object.defineProperty($('modelIn'), 'files', { value: [fakeFile], configurable: true });
$('modelIn').dispatchEvent(new window.Event('change'));
for (let i = 0; i < 100 && !/Model siap/.test($('chipModel').textContent); i++) await sleep(100);
assert.match($('chipModel').textContent, /Model siap/, `chip: ${$('chipModel').textContent} | ${$('modelInfo').textContent}`);
console.log('OK model dimuat:', $('modelInfo').textContent);

// 4. pindai dengan kamera tiruan
$('btnScan').click();
for (let i = 0; i < 60 && $('totalNum').textContent === '0'; i++) await sleep(100);
assert.ok(globalThis.__constraints.video.facingMode, 'harus meminta kamera belakang');
assert.equal($('btnScan').textContent, 'Hentikan pindai');
assert.equal($('totalNum').textContent, '2', `total temuan: ${$('totalNum').textContent}`);
const tallyTxt = [...$('tally').children].map((d) => d.textContent);
assert.ok(tallyTxt.includes('1plastic_bottle') && tallyTxt.includes('1aluminum_can'), tallyTxt.join('|'));
assert.ok(drawn.length > 0, 'kotak harus digambar di overlay');
assert.match($('chipSpeed').textContent, /ms/);
console.log('OK pemindaian:', tallyTxt.join(', '), '|', $('chipSpeed').textContent);

// 5. tidak ada temuan ganda untuk objek yang sama saat terus berjalan
await sleep(600);
assert.equal($('totalNum').textContent, '2');
console.log('OK tidak ada temuan ganda');

// 6. berhenti, ekspor CSV
$('btnScan').click();
assert.equal($('btnScan').textContent, 'Mulai pindai');
$('btnCsv').click();
const csv = await downloads.at(-1).text();
const lines = csv.split('\n');
assert.equal(lines[0], 'id,waktu,kelas,keyakinan,lat,lon,akurasi_m');
assert.equal(lines.length, 3);
console.log('OK CSV:\n' + lines.slice(0, 2).join('\n'));

// 7. GeoJSON tanpa GPS -> pesan
$('btnGeo').click();
assert.match($('msg').textContent, /GPS/);
console.log('OK GeoJSON tanpa lokasi memberi petunjuk');

// 8. hapus catatan
$('btnClear').click();
assert.equal($('totalNum').textContent, '0');
console.log('OK hapus catatan');

assert.equal(logs.filter((l) => /TypeError|ReferenceError/.test(l)).length, 0, logs.join('\n'));
console.log('\nSEMUA TES UI LULUS');
process.exit(0);
