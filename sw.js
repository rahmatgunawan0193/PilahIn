// Service worker: cache offline + header isolasi (COOP/COEP) agar WASM bisa multi-thread.
const VERSION = 'v1';
const SHELL = `ms-shell-${VERSION}`;
const RUNTIME = `ms-runtime-${VERSION}`;

const PRECACHE = [
  './',
  'index.html',
  'styles.css',
  'app.js',
  'src/detector.js',
  'src/tracker.js',
  'manifest.webmanifest',
  'icons/icon.svg',
  'icons/icon-192.png',
  'icons/icon-512.png',
  'fonts/barlow-semi-condensed-latin-500-normal.woff2',
  'fonts/barlow-semi-condensed-latin-700-normal.woff2',
  'vendor/ort/ort.all.min.js',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(SHELL).then((c) => c.addAll(PRECACHE)).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => ![SHELL, RUNTIME].includes(k)).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

function isolate(res) {
  if (!res || res.status === 0 || res.type === 'opaque' || res.type === 'opaqueredirect') return res;
  const h = new Headers(res.headers);
  h.set('Cross-Origin-Embedder-Policy', 'credentialless');
  h.set('Cross-Origin-Opener-Policy', 'same-origin');
  h.set('Cross-Origin-Resource-Policy', 'cross-origin');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}

// Berkas besar (WASM, model) disimpan saat pertama dipakai; kode aplikasi pakai network-first.
const CACHE_FIRST = /\/(vendor|fonts|icons|models)\//;

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return; // stream USV / HLS lintas origin: biarkan browser

  event.respondWith((async () => {
    if (CACHE_FIRST.test(url.pathname)) {
      const hit = await caches.match(req);
      if (hit) return isolate(hit);
      const res = await fetch(req);
      if (res.ok) (await caches.open(RUNTIME)).put(req, res.clone());
      return isolate(res);
    }
    try {
      const res = await fetch(req);
      if (res.ok) (await caches.open(SHELL)).put(req, res.clone());
      return isolate(res);
    } catch (e) {
      const hit = await caches.match(req, { ignoreSearch: true });
      if (hit) return isolate(hit);
      throw e;
    }
  })());
});
