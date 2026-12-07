// Felt v20 Offline-Capable Service Worker
// Caches the app shell, WebAssembly binary, AudioWorklet, icons, and neural weights
// so Felt launches instantaneously from iOS/Android Home Screen even with airplane mode ON.
const CACHE_NAME = 'felt-pwa-v35.0';
const CORE_ASSETS = [
  './',
  './index.html',
  './manifest.json',
  './fonts/SpaceGrotesk-Variable-Latin.woff2',
  './fonts/SpaceGrotesk-Variable-LatinExt.woff2',
  './icons/icon-192.png',
  './icons/icon-512.png',
  './wasm/fretmidi-worklet.js?v=26.0',
  './wasm/fretmidi_wasm.js?v=26.0',
  './wasm/fretmidi_wasm.wasm?v=26.0',
  './wasm/fretmidi_browser.fmw?v=19.0',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then((cache) => cache.addAll(CORE_ASSETS))
      .then(() => self.skipWaiting())
      .catch(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  // Network-first for HTML navigation so updates land cleanly; cache-first for versioned WASM/weights/assets
  const isNav = (req.mode === 'navigate' && !url.pathname.endsWith('.js')) || url.pathname.endsWith('/') || url.pathname.endsWith('.html');
  if (isNav) {
    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((c) => c.put(req, copy)).catch(() => {});
          }
          return res;
        })
        .catch(() => caches.match(req).then((r) => r || caches.match('./index.html')))
    );
    return;
  }

  event.respondWith(
    caches.match(req).then((cached) => {
      if (cached) return cached;
      return fetch(req).then((res) => {
        if (res && res.ok && res.status === 200) {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((c) => c.put(req, copy)).catch(() => {});
        }
        return res;
      });
    })
  );
});
