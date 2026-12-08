// @ts-check
const CACHE_NAME = 'felt-pwa-v36.0';
const CORE_ASSETS = [
  './',
  './index.html',
  './app.js?v=27.0',
  './manifest.json',
  './fonts/SpaceGrotesk-Variable-Latin.woff2',
  './fonts/SpaceGrotesk-Variable-LatinExt.woff2',
  './icons/icon-192.png',
  './icons/icon-512.png',
  './wasm/fretmidi-worklet.js?v=27.0',
  './wasm/fretmidi_wasm.js?v=27.0',
  './wasm/fretmidi_wasm.wasm?v=27.0',
  './wasm/fretmidi_browser.fmw?v=19.0',
];

self.addEventListener('install', (evt) => {
  const e = /** @type {ExtendableEvent} */ (evt);
  e.waitUntil(
    caches.open(CACHE_NAME)
      .then((c) => c.addAll(CORE_ASSETS))
      .then(() => window.skipWaiting())
      .catch(() => window.skipWaiting())
  );
});

self.addEventListener('activate', (evt) => {
  const e = /** @type {ExtendableEvent} */ (evt);
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => window.clients.claim())
  );
});

self.addEventListener('fetch', (evt) => {
  const e = /** @type {FetchEvent} */ (evt);
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  const isNav = (req.mode === 'navigate' && !url.pathname.endsWith('.js')) || url.pathname.endsWith('/') || url.pathname.endsWith('.html');
  if (isNav) {
    e.respondWith(
      fetch(req)
        .then((res) => {
          if (res.ok) {
            const copy = res.clone();
            void caches.open(CACHE_NAME).then((c) => c.put(req, copy));
          }
          return res;
        })
        .catch(() => caches.match(req).then((r) => r ?? caches.match('./index.html')).then((r) => r ?? Response.error()))
    );
    return;
  }

  e.respondWith(
    caches.match(req).then((cached) => {
      if (cached) return cached;
      return fetch(req).then((res) => {
        if (res.ok && res.status === 200) {
          const copy = res.clone();
          void caches.open(CACHE_NAME).then((c) => c.put(req, copy));
        }
        return res;
      });
    })
  );
});
