/**
 * Upload endpoint for voice feedback.
 *
 * R2 can be public-read (that is how a podcast app fetches the feed) but never
 * public-write, so something has to hold write credentials and decide what to
 * accept. It cannot be the phone — a credential in a Shortcut is readable by
 * anyone holding the phone — and it cannot be the Mac, which is asleep at the
 * moment you actually want to leave feedback. This runs on demand instead.
 *
 * Deploy: cd deploy && npx wrangler deploy
 * The R2 bucket binding is named BUCKET (see wrangler.toml).
 *
 * POST   /feedback/<feedId>[?ep=<slug>]   body: audio bytes -> {ok, key}
 * DELETE /feedback/<feedId>/<key>         take back a recording the Mac hasn't read
 * GET    /feedback/<feedId>/pending       which recordings are still uncollected
 * GET    /feedback/<feedId>/ping          liveness check, writes nothing
 *
 * The inbox is the source of truth for "has the Mac read this yet". The Mac
 * deletes each recording as it collects it, so presence in the inbox means
 * uncollected, and absence means already read. The app needs no other signal.
 */

const MAX_BYTES = 12 * 1024 * 1024;   // ~12 MB; a few minutes of voice memo
const MAX_PER_HOUR = 20;              // a stuck Shortcut retrying is the real risk
const FEED_ID_RE = /^[A-Za-z0-9_-]{16,64}$/;

// Only names this Worker itself could have produced. Without this, a delete
// could be aimed at any key under the feed prefix, episodes included.
const OBJECT_RE = /^feedback-\d{8}T\d{6}(--[a-z0-9-]{1,60})?\.(m4a|mp3|wav|webm|ogg)$/;

const ALLOWED_TYPES = [
  "audio/mp4", "audio/m4a", "audio/x-m4a", "audio/mpeg",
  "audio/wav", "audio/x-wav", "audio/webm", "audio/ogg",
];

function cors(res) {
  const h = new Headers(res.headers);
  h.set("Access-Control-Allow-Origin", "*");
  h.set("Access-Control-Allow-Methods", "POST, GET, DELETE, OPTIONS");
  h.set("Access-Control-Allow-Headers", "Content-Type");
  return new Response(res.body, { status: res.status, headers: h });
}

const json = (status, obj) =>
  cors(new Response(JSON.stringify(obj) + "\n",
    { status, headers: { "Content-Type": "application/json" } }));

const msg = (status, text) => json(status, { ok: status < 400, message: text });

function extensionFor(type) {
  if (!type) return "m4a";
  if (type.includes("mpeg")) return "mp3";
  if (type.includes("wav")) return "wav";
  if (type.includes("webm")) return "webm";
  if (type.includes("ogg")) return "ogg";
  return "m4a";                        // Safari's MediaRecorder default
}

// The episode slug rides along in the object name so the Mac can file feedback
// against the right show without any metadata store. Feedback left on an older
// episode would otherwise be attributed to whatever aired most recently.
function slugFor(raw) {
  if (!raw) return "";
  const s = String(raw).toLowerCase().replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "").slice(0, 60).replace(/-+$/, "");
  return s;
}

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") return cors(new Response(null, { status: 204 }));

    const url = new URL(request.url);
    const parts = url.pathname.split("/").filter(Boolean);   // ["feedback", id, ...]

    if (parts[0] !== "feedback" || !parts[1] || !FEED_ID_RE.test(parts[1])) {
      return msg(404, "not found");
    }
    const feedId = parts[1];
    const prefix = `f/${feedId}/inbox/`;

    // Shape is not identity. Without this, any well-formed string is accepted
    // and uploads land under f/<madeup-id>/inbox/ — paths nothing ever prunes.
    // A published feed at this id is the proof that it is a real one.
    const feed = await env.BUCKET.head(`f/${feedId}/feed.xml`);
    if (!feed) return msg(404, "not found");

    if (parts[2] === "ping") return msg(200, "endpoint alive");

    // --- which recordings has the Mac not collected yet ---
    // One request tells the app the status of every recording it is showing,
    // rather than one request per row.
    if (parts[2] === "pending") {
      if (request.method !== "GET") return msg(405, "GET this URL");
      const listed = await env.BUCKET.list({ prefix, limit: 1000 });
      return json(200, {
        ok: true,
        pending: listed.objects.map(o => o.key.slice(prefix.length)),
      });
    }

    // --- take back a recording the Mac has not read yet ---
    if (request.method === "DELETE") {
      const name = parts[2] ? decodeURIComponent(parts[2]) : "";
      if (!OBJECT_RE.test(name)) return msg(400, "not a recording name");
      // R2 delete succeeds whether or not the object exists, so head first —
      // otherwise "already read by your Mac" is indistinguishable from success,
      // which is exactly the thing the caller needs to know.
      const existing = await env.BUCKET.head(prefix + name);
      if (!existing) {
        return json(404, {
          ok: false,
          gone: true,
          message: "already collected by your Mac — remove it there instead",
        });
      }
      await env.BUCKET.delete(prefix + name);
      return json(200, { ok: true, deleted: name, message: "deleted" });
    }

    if (request.method !== "POST") return msg(405, "POST audio to this URL");

    // --- size: checked before reading the body, so an oversized upload is
    // rejected without buying the bandwidth to receive it ---
    const declared = Number(request.headers.get("content-length") || 0);
    if (declared > MAX_BYTES) {
      return msg(413, `recording too large (${(declared / 1e6).toFixed(1)} MB, limit ${MAX_BYTES / 1e6} MB)`);
    }

    const type = (request.headers.get("content-type") || "").split(";")[0].trim();
    if (type && !ALLOWED_TYPES.includes(type)) {
      return msg(415, `unsupported audio type: ${type}`);
    }

    // --- rate limit, using R2 itself rather than adding a second service.
    // Counting recent objects costs one list and no extra state to maintain. ---
    const listed = await env.BUCKET.list({ prefix, limit: 200 });
    const hourAgo = Date.now() - 3600_000;
    const recent = listed.objects.filter(o => new Date(o.uploaded).getTime() > hourAgo).length;
    if (recent >= MAX_PER_HOUR) {
      return msg(429, `too many uploads in the last hour (${recent}); try later`);
    }

    const body = await request.arrayBuffer();
    if (body.byteLength === 0) return msg(400, "empty recording");
    if (body.byteLength > MAX_BYTES) return msg(413, "recording too large");

    const stamp = new Date().toISOString().replace(/[-:]/g, "").replace(/\..+/, "");
    const slug = slugFor(url.searchParams.get("ep"));
    const name = `feedback-${stamp}${slug ? "--" + slug : ""}.${extensionFor(type)}`;
    await env.BUCKET.put(prefix + name, body, {
      httpMetadata: { contentType: type || "audio/mp4" },
    });

    // The key goes back to the caller so the app can offer to take it back.
    return json(200, {
      ok: true,
      key: name,
      message: `saved (${(body.byteLength / 1e6).toFixed(2)} MB) — it will be read on the next run`,
    });
  },
};
