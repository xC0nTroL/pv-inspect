// Network-first service worker: always try the network (bypassing the HTTP cache),
// fall back to the cached copy so the app still opens without signal.
// Change CACHE on every release so phones pick up the new version at once.
const CACHE = "pv-inspect-v4";
const SHELL = ["./", "./index.html", "./config.js", "./engine.js", "./knowledge.json", "./manifest.json", "./icons/icon-192.png"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)));
  self.skipWaiting();
});

self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE && !k.startsWith("pv-models-")).map((k) => caches.delete(k)))));
  self.clients.claim();
});

self.addEventListener("fetch", (e) => {
  const req = e.request;
  // only this site's own files; Supabase and the CDNs go to the network,
  // and the models are kept by engine.js in their own cache (pv-models-v1)
  const u = new URL(req.url);
  if (req.method !== "GET" || u.origin !== location.origin || u.pathname.includes("/models/")) return;
  e.respondWith(
    fetch(req, { cache: "no-cache" })
      .then((res) => {
        if (res.ok) {
          const copy = res.clone();
          caches.open(CACHE).then((c) => c.put(req, copy));
        }
        return res;
      })
      .catch(() => caches.match(req).then((hit) => hit || caches.match("./index.html"))),
  );
});
