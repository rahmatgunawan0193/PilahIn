# Pemindai Sampah Laut

Aplikasi web (PWA) untuk mendeteksi sampah laut dari kamera ponsel, kamera USV, atau berkas video.
Model YOLO Anda (`best.pt`) berjalan langsung di browser memakai ONNX Runtime Web, jadi tidak ada
server inferensi, tidak ada video yang dikirim keluar perangkat, dan aplikasi tetap jalan offline
setelah dibuka sekali.

Fitur: kamera belakang ponsel, pilih kamera lain (kartu capture HDMI/USB dari USV), berkas video,
alamat stream (HLS, MJPEG, MP4), papan hitung per kelas, catatan temuan dengan foto kecil dan
lokasi GPS, ekspor CSV/GeoJSON, simpan gambar, mode detail untuk objek kecil.

## Langkah cepat

### 1. Ekspor `best.pt` ke ONNX

Di Colab atau komputer yang punya `ultralytics`:

```bash
python tools/export_model.py --weights /path/ke/best.pt --imgsz 640
```

Hasilnya `models/best.onnx` dan `models/classes.json` (paket ini sudah menyertakan `best.onnx` dari model RGB `RGB_S0_SYN_seed42` yang Anda kirim) (nama kelas dari `model.names`).
Gunakan `imgsz` yang sama dengan training (640 di skrip Anda) dan biarkan FP32.

Untuk ponsel, pakai model **RGB 3 kanal** (`EXP_01_RGB`). Kamera ponsel hanya menghasilkan RGB, jadi model
I0/I45/I90/I135 atau model multikanal lain tidak bisa dipakai di sana. Aplikasi memeriksa jumlah kanal
input dan menolak model selain 3 kanal dengan penjelasan (skrip ekspor juga memberi peringatan).

Tidak mau menaruh model di server? Lewati folder `models/` dan pilih `best.onnx` langsung di
aplikasi (bagian Model). Berkasnya tersimpan di perangkat dan dimuat otomatis lain kali.

### 2. Jalankan atau hosting

- **Di laptop (stasiun darat USV):** `python tools/serve.py`, lalu buka `http://localhost:8000`.
- **Untuk ponsel:** kamera dan GPS ponsel hanya diizinkan lewat **HTTPS**. Hosting gratis yang cocok:
  Netlify (seret folder ini ke Netlify Drop), Cloudflare Pages, atau GitHub Pages. Tidak perlu build.
  Berkas terbesar (`ort-wasm-simd-threaded.jsep.wasm`) sekitar 30 MB, masih di bawah batas ketiganya.
- Uji cepat dari laptop ke ponsel tanpa hosting: jalankan `serve.py`, lalu buka terowongan HTTPS
  (mis. `cloudflared tunnel --url http://localhost:8000`) dan buka alamat https-nya di ponsel.

### 3. Pakai

1. Buka aplikasi, tunggu chip di kanan atas menunjukkan **Model siap**.
2. Tekan **Mulai pindai**. Izinkan kamera. Di HP, kamera belakang dipakai otomatis.
3. Temuan muncul di papan hitung dan di Catatan temuan. Unduh CSV/GeoJSON kapan saja.
4. Di iPhone: Safari, lalu Bagikan, lalu Tambahkan ke Layar Utama agar tampil layar penuh.

## Memakai kamera USV

Pilih salah satu, sesuai cara video keluar dari USV:

| Cara | Langkah |
|---|---|
| Kartu capture HDMI/USB di laptop stasiun darat | Colok, buka aplikasi di laptop, pilih kameranya di **Sumber video, Kamera**. Paling sederhana dan paling andal. |
| Stream HLS (mis. MediaMTX, nginx-rtmp) | **Alamat stream**, tempel URL `.m3u8`. |
| Stream MJPEG | **Alamat stream**, tempel URL MJPEG. |
| RTSP | Browser tidak bisa memutar RTSP. Ubah ke HLS/WebRTC dengan MediaMTX atau ffmpeg di sisi USV/stasiun. |

Catatan penting untuk stream:

- Server stream harus mengirim header `Access-Control-Allow-Origin`. Tanpa itu browser memblokir
  pembacaan piksel dan deteksi tidak bisa jalan (video tetap terlihat, tapi tidak bisa dianalisis).
- Aplikasi yang dihosting di `https://` tidak boleh membuka stream `http://192.168.x.x`
  (mixed content). Solusinya: jalankan aplikasi dari laptop lewat `tools/serve.py`
  (`http://localhost` dikecualikan), atau beri stream USV sertifikat HTTPS.
- GPS ponsel/laptop adalah lokasi perangkat yang membuka aplikasi, bukan lokasi USV. Untuk USV, hubungkan
  log GPS kapal lewat stempel waktu CSV (kolom `waktu`, UTC).

## Pengaturan

- **Ambang keyakinan**: naikkan jika banyak salah deteksi, turunkan jika ada sampah yang terlewat.
- **Frame berturut-turut sebelum dicatat** (default 3): objek baru dicatat sebagai temuan setelah
  terlihat sebanyak ini. Menekan kedipan dan temuan palsu sesaat.
- **Abaikan bagian atas/bawah layar (ROI)**: sembunyikan langit, tepi sungai, atau badan kapal USV yang
  selalu terlihat di kamera (di video uji, badan kapal menimbulkan sebagian besar salah deteksi `styrofoam`).
  Bagian yang diproses juga diperbesar ke input model.
- **Mode detail**: memindai frame penuh plus grid 2x2 yang saling tumpang tindih. Lebih peka untuk
  objek kecil/jauh, tetapi lima kali lebih berat. Pakai bila perangkat cukup cepat.
- **Akselerasi**: WebGPU dipakai otomatis jika ada (Chrome/Edge di Android dan desktop). Jika bermasalah,
  aplikasi beralih ke CPU (WASM) sendiri.
- **Nama kelas**: harus berurutan sama dengan `names` di `data.yaml` saat training:
  `aluminum_can, glass_bottle, plastic_bottle, plastic_cup, plastic_fragment, styrofoam`.

## Batasan yang perlu Anda ketahui

- **Hasil uji model Anda pada video demo (belum memuaskan).** `best.pt` RGB (YOLOv8n, run `RGB_S0_SYN_seed42`)
  dibandingkan dengan anotasi manual pada 156 frame video demo hasil generate AI: pada panel penuh hampir tidak ada
  deteksi (recall sekitar 1%). Dengan ROI dan grid 3x2 recall naik ke sekitar 22% dengan presisi sekitar 42%
  (ambang 0,35). Kaleng dan styrofoam relatif terdeteksi, botol plastik transparan dan fragmen plastik
  sering terlewat atau dibaca `glass_bottle`. Itu bukan ukuran akurasi di lapangan (video bukan data nyata,
  anotasi manual tidak sempurna), tetapi menunjukkan model sensitif terhadap ukuran objek: objek harus cukup
  besar di layar. Validasi dengan foto lapangan nyata sebelum dipakai.
- **Kecepatan di ponsel belum diukur.** Di Chromium tanpa GPU (1 core, WASM) model ini 0,35 detik/frame (mode
  normal) dan sekitar 1,8 detik/frame (mode detail); ponsel bisa lebih cepat atau lebih lambat. Aplikasi diuji di Chromium dengan model sintetis, bukan di
  ponsel dengan `best.onnx` Anda. YOLO11n pada 640 px di CPU ponsel bisa hanya beberapa fps. Ukur di
  perangkat Anda; WebGPU membantu bila tersedia.
- **Akurasi mengikuti model.** Model dilatih dari 60 scene dengan test set 12 gambar, jadi hasil di
  lapangan (pantulan air, objek kecil dan jauh, gerak kamera) bisa jauh di bawah mAP test.
  Validasi di lokasi sebelum angkanya dipakai sebagai data.
- **Hitungan = objek unik menurut pelacak, bukan sensus.** Jika kamera bergerak sehingga objek
  keluar lalu masuk lagi, objek yang sama bisa tercatat dua kali. Untuk survei kuantitatif,
  periksa foto kecil di catatan atau gunakan rute dengan tumpang tindih minimal.
- Kamera ponsel dan GPS membutuhkan HTTPS (atau `localhost`).
- Layar ponsel dikunci tetap menyala saat memindai (Wake Lock), yang menguras baterai lebih cepat.

## Struktur

```
index.html, styles.css, app.js     antarmuka dan alur aplikasi
src/detector.js                    letterbox, decode YOLO, NMS, tiling (dapat diuji di Node)
src/tracker.js                     pelacak IoU, penghalusan kotak, voting kelas
sw.js, manifest.webmanifest        PWA, cache offline, header isolasi untuk WASM multi-thread
vendor/ort, vendor/hls.min.js      ONNX Runtime Web 1.31.1 dan hls.js 1.6.15 (lokal, tanpa CDN)
fonts/                             Barlow Semi Condensed
models/                            best.onnx (opsional) dan classes.json
tools/export_model.py              ekspor best.pt ke ONNX
tools/serve.py                     server lokal dengan header yang benar
tests/                             tes inti, tes UI (jsdom), dua model ONNX sintetis
```

Tes: `cd tests && npm install && node test_core.mjs && node test_ui.mjs`.

## Format keluaran model yang didukung

`[1, 4+nc, N]` (bawaan ekspor Ultralytics), `[1, N, 4+nc]`, dan `[1, N, 6]` (ekspor `nms=True`).
Ukuran input dibaca dari model; model dengan input dinamis dianggap 640 px.

## Lisensi pihak ketiga

ONNX Runtime Web (MIT), hls.js (Apache-2.0), Barlow Semi Condensed (SIL OFL 1.1). Berkas lisensi
ada di `vendor/licenses/`.
# PilahIn
