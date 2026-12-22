"""Network address detection for serving the podcast feed.

Two ways the phone can reach this Mac:

  Tailscale (preferred) — a stable HTTPS hostname on your private tailnet that
    works from any network and never changes. Nothing is exposed publicly.

  LAN (fallback) — plain HTTP on the local IP. Only works on the same WiFi, and
    the address changes whenever the Mac rejoins a network.

The feed embeds absolute URLs for the cover art and every episode, so whichever
host we choose has to be reachable from the phone — a feed that says "localhost"
resolves to the phone itself and silently 404s.
"""
import json
import shutil
import socket
import subprocess

# The Homebrew cask puts the CLI inside the app bundle; the formula puts it on PATH.
TAILSCALE_PATHS = [
    "tailscale",
    "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
    "/opt/homebrew/bin/tailscale",
    "/usr/local/bin/tailscale",
]


def tailscale_bin() -> str | None:
    """Path to a usable tailscale CLI, or None."""
    for p in TAILSCALE_PATHS:
        found = shutil.which(p) if "/" not in p else (p if _executable(p) else None)
        if found:
            return found
    return None


def _executable(path: str) -> bool:
    import os
    return os.path.isfile(path) and os.access(path, os.X_OK)


def _run(args: list[str], timeout: int = 10) -> str | None:
    try:
        return subprocess.check_output(
            args, text=True, stderr=subprocess.DEVNULL, timeout=timeout
        ).strip()
    except Exception:
        return None


def tailscale_status() -> dict | None:
    """Parsed `tailscale status --json`, or None if unavailable/not logged in."""
    exe = tailscale_bin()
    if not exe:
        return None
    raw = _run([exe, "status", "--json"])
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def tailnet_hostname() -> str | None:
    """This machine's tailnet DNS name, e.g. 'my-mac.tailnet-name.ts.net'."""
    st = tailscale_status()
    if not st:
        return None
    if st.get("BackendState") != "Running":
        return None
    name = (st.get("Self") or {}).get("DNSName", "").rstrip(".")
    return name or None


def https_enabled() -> bool:
    """Whether the tailnet has HTTPS certificates turned on.

    Without this, `tailscale serve` blocks indefinitely trying to provision a
    cert instead of returning an error — so this must be checked up front.
    """
    st = tailscale_status()
    return bool(st and st.get("CertDomains"))


def tailscale_ready() -> tuple[bool, str]:
    """(usable, human-readable reason)."""
    if not tailscale_bin():
        return False, "Tailscale is not installed"
    st = tailscale_status()
    if st is None:
        return False, "Tailscale is installed but not responding (is the app running?)"
    state = st.get("BackendState", "?")
    if state == "NeedsLogin":
        return False, "Tailscale is installed but not signed in"
    if state != "Running":
        return False, f"Tailscale backend state is {state!r}"
    if not tailnet_hostname():
        return False, "Tailscale is running but has no tailnet hostname yet"
    return True, "ok"


def lan_ip() -> str | None:
    """Best-effort LAN IPv4 for this machine."""
    for iface in ("en0", "en1", "en2"):
        ip = _run(["ipconfig", "getifaddr", iface], timeout=5)
        if ip:
            return ip
    # Fallback: let the OS pick a route. No packets are actually sent.
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        finally:
            s.close()
    except Exception:
        return None


def serve_over_tailscale(local_port: int) -> tuple[bool, str]:
    """Put Tailscale's HTTPS proxy in front of the local Flask port.

    Returns (ok, message). Uses `tailscale serve`, which terminates TLS with a
    real cert for the tailnet name and forwards to localhost.
    """
    exe = tailscale_bin()
    if not exe:
        return False, "tailscale CLI not found"

    if not https_enabled():
        # `tailscale serve` blocks forever rather than failing when the tailnet
        # has no cert config, so refuse before we get stuck.
        return False, (
            "HTTPS certificates are not enabled for this tailnet. "
            "Enable them at https://login.tailscale.com/admin/dns "
            "(HTTPS Certificates -> Enable), then retry."
        )

    # Newer CLIs accept `serve --bg <port>`; older ones need the explicit form.
    attempts = [
        [exe, "serve", "--bg", "--yes", str(local_port)],
        [exe, "serve", "--bg", "--yes", "--https=443", f"http://127.0.0.1:{local_port}"],
    ]
    last = ""
    for args in attempts:
        try:
            proc = subprocess.run(args, text=True, capture_output=True, timeout=45)
            if proc.returncode == 0:
                return True, "tailscale serve configured"
            last = (proc.stderr or proc.stdout or "").strip().splitlines()[0] if (
                proc.stderr or proc.stdout
            ) else ""
        except subprocess.TimeoutExpired:
            last = "tailscale serve timed out (cert provisioning may be stuck)"
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
    return False, last or "tailscale serve failed"


def stop_tailscale_serve() -> None:
    exe = tailscale_bin()
    if exe:
        subprocess.run([exe, "serve", "--bg", "off"],
                       capture_output=True, text=True, timeout=20)


def best_feed_host(port: int = 8000, prefer_tailscale: bool = True) -> tuple[str, str]:
    """Pick the host the feed should advertise.

    Returns (url, kind):
      'tailscale-https' — HTTPS via `tailscale serve`, best case
      'tailscale-http'  — tailnet hostname on the raw port; still private and
                          still works from any network, just without TLS
      'lan'             — same-WiFi only
      'localhost'       — unusable from a phone
    """
    if prefer_tailscale:
        ok, _ = tailscale_ready()
        if ok:
            host = tailnet_hostname()
            if host:
                if https_enabled():
                    return f"https://{host}", "tailscale-https"
                # Flask is reachable directly on the tailnet address.
                return f"http://{host}:{port}", "tailscale-http"
    ip = lan_ip()
    if ip:
        return f"http://{ip}:{port}", "lan"
    return f"http://localhost:{port}", "localhost"
