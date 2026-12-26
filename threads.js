// Without a GPU the models run on several processor threads, which browsers allow only on pages
// sent with two extra headers. Static hosts cannot set headers, so a service worker adds them.
if (typeof window === "undefined") {
  self.addEventListener("install", () => self.skipWaiting());
  self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));
  self.addEventListener("fetch", (event) => {
    if (new URL(event.request.url).origin !== self.location.origin) return;
    event.respondWith(fetch(event.request).then((reply) => {
      const headers = new Headers(reply.headers);
      headers.set("Cross-Origin-Opener-Policy", "same-origin");
      headers.set("Cross-Origin-Embedder-Policy", "require-corp");
      return new Response(reply.body, { status: reply.status, statusText: reply.statusText, headers });
    }));
  });
} else if (!window.crossOriginIsolated && navigator.serviceWorker && !sessionStorage.getItem("threads")) {
  navigator.serviceWorker.register("threads.js").then(() => navigator.serviceWorker.ready).then(() => {
    sessionStorage.setItem("threads", "tried"); // reload once only, even if it did not help
    location.reload();
  }).catch(() => {});
}
