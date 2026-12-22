// Offline shell. The app must open on a train with no signal and still show the
// last episode it saw, so the shell is cached on install and data is served
// stale-while-revalidate. Audio is deliberately not cached — episodes are tens
// of megabytes and the podcast app already keeps its own copy.
const CACHE = "ppp-v1";
const SHELL = ["./index.html", "./manifest.json", "./icon-192.png"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys()
      .then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET") return;              // never intercept uploads
  if (url.pathname.endsWith(".mp3")) return;           // stream audio, don't cache

  // index.json AND the page itself are network-first. Serving index.html
  // cache-first from a fixed cache name meant a republished app never reached
  // an already-installed PWA: the old shell was returned forever and only a
  // manual cache clear could break out of it. Offline still works, because a
  // failed fetch falls back to the cached copy.
  const isShellPage =
    url.pathname.endsWith("index.json") ||
    url.pathname.endsWith("index.html") ||
    url.pathname.endsWith("/") ||
    e.request.mode === "navigate";

  if (isShellPage) {
    e.respondWith(
      fetch(e.request)
        .then((r) => {
          if (r && r.ok) {
            const copy = r.clone();
            caches.open(CACHE).then((c) => c.put(e.request, copy));
          }
          return r;
        })
        .catch(() => caches.match(e.request).then(
          (hit) => hit || caches.match("./index.html")
        ))
    );
    return;
  }
  e.respondWith(caches.match(e.request).then((hit) => hit || fetch(e.request)));
});
