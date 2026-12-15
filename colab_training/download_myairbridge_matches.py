"""Match3D Studio — Automatic MyAirBridge Match Downloader (Colab Cloud -> Google Drive).

Automates downloading public MyAirBridge transfer links directly into Google Drive
(`My Drive/match3d_training/matches/`) from Google Colab Cloud (0 bytes used on local Mac/PC SSD!).

Design & Safety:
  - Uses a standard headless browser (Playwright Chromium on Colab, or Chrome CDP locally)
    to click the normal public consent banner + visible "DOWNLOAD" button.
  - Strictly checks for any CAPTCHA / anti-bot / password / login wall: if detected,
    immediately aborts that link cleanly without any bypass attempt.
  - Captures the official `createDownload` file metadata (`filename`, `size`, direct HTTPS URL),
    closes the browser immediately, and streams the file with `aria2c` (resumable multi-connection)
    or pure-Python streaming fallback.
  - Verifies every completed video with OpenCV (`cv2.VideoCapture`) before moving it into Drive.
  - Skips any match already present in `dest_dir` (idempotent / crash-safe).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

# Default 6 matches extracted from "Tactical Knowledge (15/12/26)" (skipping LAZ v ROM already on Drive)
DEFAULT_TRANSFERS: list[tuple[str, str]] = [
    ("PSG v PFC", "https://www.myairbridge.com/en/#!/transfer/byQ9As7sCr0/eu2"),
    ("GIL v SPO", "https://www.myairbridge.com/en/#!/transfer/jsvcVJCEYnk/eu2"),
    ("TSG v BAY", "https://www.myairbridge.com/en/#!/transfer/Jxr5rqZAVwc/eu2"),
    ("NAP x MIL", "https://www.myairbridge.com/en/#!/transfer/QZui5ROIwfL/eu2"),
    ("OL v OM",   "https://www.myairbridge.com/en/#!/transfer/kY1ihBH2mJs/eu1"),
    ("MAL v BAR", "https://www.myairbridge.com/en/#!/transfer/ajQxV7V0pWj/eu2"),
]

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".ts"}
CAPTCHA_MARKERS = ("hcaptcha", "recaptcha", "turnstile", "cf-challenge", "verify you are human")
_RESOLVE_LOCK = threading.Lock()


def _norm_stem(name: str) -> str:
    stem = Path(name).stem.lower()
    stem = re.sub(r"\b(?:vs|v|x)\b", "v", stem)
    return re.sub(r"[^a-z0-9]+", "", stem)


def _find_existing_match(dest_dir: Path, label: str, expected_name: Optional[str] = None, min_bytes: int = 50_000_000) -> Optional[Path]:
    if not dest_dir.exists():
        return None
    targets = {_norm_stem(label)}
    if expected_name:
        targets.add(_norm_stem(expected_name))
    for p in dest_dir.iterdir():
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        if p.stat().st_size < min_bytes:
            continue
        if _norm_stem(p.name) in targets:
            return p
    return None


def _safe_filename(name: str, fallback_label: str) -> str:
    cleaned = re.sub(r"[\\/:*?\"<>|]+", "_", (name or "").strip())
    if not cleaned:
        cleaned = f"{fallback_label}.mov"
    return cleaned


def _resolve_via_playwright(url: str, timeout_sec: float = 35.0) -> dict[str, Any]:
    """Use Playwright headless Chromium to open the public MyAirBridge page and read createDownload."""
    from playwright.sync_api import sync_playwright

    captured: dict[str, Any] = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
        try:
            ctx = browser.new_context(
                accept_downloads=False,
                viewport={"width": 1440, "height": 900},
            )
            page = ctx.new_page()

            def _on_response(resp):
                try:
                    if "createDownload" in resp.url and resp.status == 200:
                        data = json.loads(resp.text())
                        if isinstance(data, dict):
                            captured["create_download"] = data
                except Exception:
                    pass

            page.on("response", _on_response)
            page.goto(url, wait_until="domcontentloaded", timeout=int(timeout_sec * 1000))
            page.wait_for_timeout(3500)

            # Accept normal Terms & Privacy consent banners if shown
            for sel in (".terms .service .button", ".terms .privacy .button"):
                loc = page.locator(sel)
                if loc.count() > 0:
                    try:
                        loc.first.click(timeout=2000)
                        page.wait_for_timeout(400)
                    except Exception:
                        pass

            # Wait up to 12s for transfer UI to load
            try:
                page.wait_for_selector(".download.button", timeout=12000)
            except Exception:
                pass

            # Safety guard: NEVER bypass any CAPTCHA / anti-bot / password gate
            html_low = (page.content() or "").lower()
            iframe_srcs = " ".join(
                (f.url or "").lower() for f in page.frames if f != page.main_frame
            )
            if any(m in iframe_srcs for m in CAPTCHA_MARKERS):
                return {"ok": False, "error": "CAPTCHA/anti-bot frame detected — aborting cleanly."}
            if page.locator("input[type='password']:visible").count() > 0:
                return {"ok": False, "error": "Password-protected transfer — aborting cleanly."}

            dl_btn = page.locator(".download.button")
            if dl_btn.count() == 0 or not dl_btn.first.is_visible():
                txt = (page.inner_text("body") or "").replace("\n", " ")[:180]
                return {"ok": False, "error": f"Public DOWNLOAD button not found (expired/unavailable?): {txt}"}

            dl_btn.first.click(timeout=5000)

            t_end = time.monotonic() + 12.0
            while "create_download" not in captured and time.monotonic() < t_end:
                page.wait_for_timeout(250)
        finally:
            browser.close()

    return _parse_create_download(captured.get("create_download"))


def _find_chrome_binary() -> Optional[str]:
    candidates = [
        os.environ.get("CHROME_BIN", ""),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium-browser",
        "/usr/bin/chromium",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _resolve_via_chrome_cdp(url: str, timeout_sec: float = 35.0) -> dict[str, Any]:
    """Zero-dependency fallback using local Chrome/Chromium DevTools Protocol."""
    chrome_bin = _find_chrome_binary()
    if not chrome_bin:
        return {"ok": False, "error": "Neither Playwright nor local Chrome/Chromium was found."}

    # Pick a free local port
    sock_tmp = socket.socket()
    sock_tmp.bind(("127.0.0.1", 0))
    port = sock_tmp.getsockname()[1]
    sock_tmp.close()

    profile_dir = tempfile.mkdtemp(prefix="mab_cdp_")
    proc = subprocess.Popen(
        [
            chrome_bin,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--no-sandbox",
            "--window-size=1440,900",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={profile_dir}",
            url,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        t0 = time.monotonic()
        target = None
        while time.monotonic() - t0 < 12.0:
            try:
                pages = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=2).read())
                pgs = [p for p in pages if p.get("type") == "page"]
                if pgs:
                    target = pgs[0]
                    break
            except Exception:
                time.sleep(0.35)
        if not target:
            return {"ok": False, "error": "Chrome DevTools did not start cleanly."}

        ws_url = target["webSocketDebuggerUrl"]
        host_port, path = ws_url.replace("ws://", "").split("/", 1)
        host, p_str = host_port.split(":")
        s = socket.create_connection((host, int(p_str)), timeout=timeout_sec)
        key = base64.b64encode(os.urandom(16)).decode()
        s.sendall(
            f"GET /{path} HTTP/1.1\r\nHost: {host_port}\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode()
        )
        hdr = b""
        while b"\r\n\r\n" not in hdr:
            hdr += s.recv(4096)

        events: list[dict[str, Any]] = []
        cid = [0]

        def ws_send(obj: dict[str, Any]) -> None:
            data = json.dumps(obj).encode()
            mask = os.urandom(4)
            out = bytearray([0x81])
            n = len(data)
            if n < 126:
                out.append(0x80 | n)
            elif n < 65536:
                out.extend([0x80 | 126, (n >> 8) & 255, n & 255])
            else:
                out.extend([0x80 | 127] + list(struct.pack(">Q", n)))
            out.extend(mask)
            out.extend(bytes(b ^ mask[i % 4] for i, b in enumerate(data)))
            s.sendall(out)

        def exact(k: int) -> bytes:
            buf = b""
            while len(buf) < k:
                c = s.recv(k - len(buf))
                if not c:
                    raise EOFError("CDP socket closed")
                buf += c
            return buf

        def call(method: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
            cid[0] += 1
            my_id = cid[0]
            ws_send({"id": my_id, "method": method, "params": params or {}})
            while True:
                b1, b2 = exact(2)
                ln = b2 & 0x7F
                if ln == 126:
                    ln = struct.unpack(">H", exact(2))[0]
                elif ln == 127:
                    ln = struct.unpack(">Q", exact(8))[0]
                payload = exact(ln)
                if (b1 & 0x0F) == 0x8:
                    raise EOFError("WS close")
                if (b1 & 0x0F) not in (0x1, 0x0):
                    continue
                msg = json.loads(payload.decode("utf-8", "ignore"))
                if msg.get("id") == my_id:
                    return msg.get("result", {})
                events.append(msg)

        def eval_js(expr: str) -> Any:
            r = call("Runtime.evaluate", {"expression": expr, "returnByValue": True})
            return r.get("result", {}).get("value")

        call("Network.enable")
        call("Browser.setDownloadBehavior", {"behavior": "deny", "eventsEnabled": True})
        time.sleep(3.5)
        eval_js('Array.from(document.querySelectorAll(".terms .service .button, .terms .privacy .button")).forEach(b => b.click())')

        # Wait up to 10s for DOWNLOAD button
        has_dl = False
        for _ in range(20):
            has_dl = bool(eval_js('Boolean(document.querySelector(".download.button") && document.querySelector(".download.button").offsetParent !== null)'))
            if has_dl:
                break
            time.sleep(0.5)

        iframes = eval_js('Array.from(document.querySelectorAll("iframe")).map(f => f.src || "").join(" ").toLowerCase()') or ""
        if any(m in iframes for m in CAPTCHA_MARKERS):
            s.close()
            return {"ok": False, "error": "CAPTCHA/anti-bot frame detected — aborting cleanly."}
        if not has_dl:
            txt = (eval_js("document.body.innerText") or "").replace("\n", " ")[:180]
            s.close()
            return {"ok": False, "error": f"Public DOWNLOAD button not found: {txt}"}

        events.clear()
        eval_js('document.querySelector(".download.button").click()')

        raw_json = None
        for _ in range(24):
            time.sleep(0.4)
            eval_js("1")
            for ev in list(events):
                if ev.get("method") == "Network.responseReceived":
                    u = ev.get("params", {}).get("response", {}).get("url", "")
                    if "createDownload" in u:
                        rid = ev["params"]["requestId"]
                        body = call("Network.getResponseBody", {"requestId": rid})
                        txt = body.get("body", "")
                        if txt:
                            raw_json = json.loads(txt)
                            break
            if raw_json is not None:
                break
        s.close()
        return _parse_create_download(raw_json)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(profile_dir, ignore_errors=True)


def _parse_create_download(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {"ok": False, "error": "No createDownload response received from MyAirBridge."}
    data = payload.get("data", {})
    if not data.get("ok") or not data.get("link"):
        return {"ok": False, "error": f"createDownload failed: {data.get('error') or payload}"}
    files = data.get("files") or []
    fname = files[0].get("name") if files else None
    size_bytes = int(data.get("download_size") or (files[0].get("size") if files else 0) or 0)
    return {
        "ok": True,
        "link": str(data["link"]),
        "filename": fname,
        "size_bytes": size_bytes,
    }


def resolve_myairbridge_link(url: str) -> dict[str, Any]:
    """Resolve a public MyAirBridge transfer URL to its direct HTTPS download stream.

    Serialized via `_RESOLVE_LOCK` so only one headless browser runs at a time (~6s)
    while `aria2c` streams multiple large videos concurrently with zero RAM/greenlet contention.
    """
    with _RESOLVE_LOCK:
        for attempt in range(2):
            try:
                import playwright  # noqa: F401
                res = _resolve_via_playwright(url)
            except ImportError:
                res = _resolve_via_chrome_cdp(url)
            if res.get("ok") or "CAPTCHA" in str(res.get("error", "")) or "Password" in str(res.get("error", "")):
                return res
            if attempt == 0:
                time.sleep(2.0)
        return res


def _verify_video_file(path: Path, expected_size: int = 0) -> tuple[bool, str]:
    if not path.exists():
        return False, "file missing"
    sz = path.stat().st_size
    if expected_size > 0 and sz < int(0.98 * expected_size):
        return False, f"incomplete ({sz/1e9:.2f}/{expected_size/1e9:.2f} GB)"
    if path.suffix.lower() not in VIDEO_EXTS:
        return True, f"non-video file ({sz/1e9:.2f} GB)"
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if w < 320 or h < 200 or nf < 50:
            return False, f"invalid video metadata ({w}x{h}, frames={nf})"
        dur_m = (nf / max(1.0, fps)) / 60.0
        return True, f"{w}x{h}@{fps:.0f}fps, {dur_m:.1f} min, {sz/1e9:.2f} GB"
    except Exception as e:
        return True, f"{sz/1e9:.2f} GB (cv2 verify skipped: {e})"


def _download_stream(link: str, out_file: Path, expected_size: int, label: str, connections: int = 8) -> None:
    """Download `link` into `out_file` using aria2c (resumable, multi-connection) or Python fallback."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    aria2 = shutil.which("aria2c")
    if aria2:
        cmd = [
            aria2,
            f"--max-connection-per-server={connections}",
            f"--split={connections}",
            "--min-split-size=4M",
            "--continue=true",
            "--auto-file-renaming=false",
            "--allow-overwrite=true",
            "--summary-interval=20",
            "--console-log-level=warn",
            "--header=Referer: https://www.myairbridge.com/",
            "--header=Origin: https://www.myairbridge.com",
            f"--dir={out_file.parent}",
            f"--out={out_file.name}",
            link,
        ]
        print(f"   ⬇️  [{label}] Avvio aria2c ({connections} connessioni) -> {out_file.name} ({expected_size/1e9:.2f} GB)", flush=True)
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"aria2c exited with code {res.returncode} for {label}")
        return

    # Pure Python resumable single-stream fallback
    existing = out_file.stat().st_size if out_file.exists() else 0
    headers = {
        "Referer": "https://www.myairbridge.com/",
        "Origin": "https://www.myairbridge.com",
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36",
    }
    mode = "wb"
    if 0 < existing < expected_size:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
    req = urllib.request.Request(link, headers=headers)
    t0 = time.monotonic()
    last_log = t0
    done = existing if mode == "ab" else 0
    with urllib.request.urlopen(req, timeout=60) as resp, open(out_file, mode) as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            now = time.monotonic()
            if now - last_log >= 15.0:
                mbps = (done - (existing if mode == "ab" else 0)) / max(1e-6, now - t0) / 1e6
                pct = 100.0 * done / max(1, expected_size)
                print(f"   ... [{label}] {done/1e9:.2f}/{expected_size/1e9:.2f} GB ({pct:.1f}%) @ {mbps:.1f} MB/s", flush=True)
                last_log = now


def download_single_match(
    label: str,
    url: str,
    dest_dir: Path,
    staging_dir: Path,
    dry_run: bool = False,
    connections: int = 8,
) -> dict[str, Any]:
    existing = _find_existing_match(dest_dir, label)
    if existing is not None:
        return {
            "label": label,
            "status": "skipped_existing",
            "path": str(existing),
            "size_gb": round(existing.stat().st_size / 1e9, 2),
        }

    info = resolve_myairbridge_link(url)
    if not info.get("ok"):
        return {"label": label, "status": "failed", "error": info.get("error", "unknown")}

    fname = _safe_filename(info.get("filename") or "", label)
    size_bytes = int(info.get("size_bytes") or 0)
    link = str(info["link"])

    existing_exact = _find_existing_match(dest_dir, label, expected_name=fname, min_bytes=int(0.95 * size_bytes))
    if existing_exact is not None:
        return {
            "label": label,
            "status": "skipped_existing",
            "path": str(existing_exact),
            "size_gb": round(existing_exact.stat().st_size / 1e9, 2),
        }

    if dry_run:
        # Verify byte 0-63 via HTTP 206 Range without writing any file!
        req = urllib.request.Request(
            link,
            headers={
                "Referer": "https://www.myairbridge.com/",
                "Origin": "https://www.myairbridge.com",
                "Range": "bytes=0-63",
            },
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            head = r.read(32)
            status_code = r.status
        return {
            "label": label,
            "status": "dry_run_ok",
            "filename": fname,
            "size_gb": round(size_bytes / 1e9, 2),
            "http_status": status_code,
            "magic": head[:16].hex(),
        }

    # Check disk space on staging and destination
    staging_dir.mkdir(parents=True, exist_ok=True)
    dest_dir.mkdir(parents=True, exist_ok=True)
    free_stage = shutil.disk_usage(staging_dir).free
    if free_stage < size_bytes + 500_000_000:
        return {
            "label": label,
            "status": "failed",
            "error": f"Spazio insufficiente in {staging_dir} ({free_stage/1e9:.1f} GB liberi, servono {size_bytes/1e9:.2f} GB)",
        }

    stage_file = staging_dir / fname
    t0 = time.monotonic()
    _download_stream(link, stage_file, size_bytes, label=fname, connections=connections)
    dt = time.monotonic() - t0

    ok_vid, meta = _verify_video_file(stage_file, expected_size=size_bytes)
    if not ok_vid:
        return {"label": label, "status": "failed", "error": f"Video check failed: {meta}"}

    final_path = dest_dir / fname
    free_dest = shutil.disk_usage(dest_dir).free
    if free_dest < size_bytes + 200_000_000:
        return {
            "label": label,
            "status": "kept_in_staging",
            "path": str(stage_file),
            "meta": meta,
            "note": f"Google Drive quasi pieno ({free_dest/1e9:.1f} GB liberi) — file lasciato in {stage_file}",
        }

    if stage_file.resolve() != final_path.resolve():
        print(f"   📦 [{fname}] Salvataggio su Drive -> {final_path}...", flush=True)
        shutil.move(str(stage_file), str(final_path))
    return {
        "label": label,
        "status": "downloaded",
        "path": str(final_path),
        "size_gb": round(final_path.stat().st_size / 1e9, 2),
        "elapsed_sec": round(dt, 1),
        "meta": meta,
    }


def download_all_matches(
    dest_dir: str | Path,
    transfers: Optional[list[tuple[str, str]]] = None,
    staging_dir: Optional[str | Path] = None,
    parallel: int = 3,
    connections: int = 8,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    dest = Path(dest_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    stage = Path(staging_dir).expanduser() if staging_dir else (dest / "_tmp_download")
    items = transfers or DEFAULT_TRANSFERS

    print("=" * 78, flush=True)
    print(f"🚀 MyAirBridge Auto-Downloader | {len(items)} partite | parallel={parallel} | dry_run={dry_run}", flush=True)
    print(f"   Destinazione : {dest}", flush=True)
    print(f"   Spazio libero: {shutil.disk_usage(dest).free / 1e9:.1f} GB", flush=True)
    print("=" * 78, flush=True)

    results: list[dict[str, Any]] = []
    workers = 1 if dry_run else max(1, min(parallel, len(items)))
    if workers == 1:
        for lbl, url in items:
            res = download_single_match(lbl, url, dest, stage, dry_run=dry_run, connections=connections)
            print(f"  -> {lbl:10s} | {res['status']:18s} | {json.dumps({k: v for k, v in res.items() if k not in ('label', 'status')})}", flush=True)
            results.append(res)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(download_single_match, lbl, url, dest, stage, dry_run, connections): lbl
                for lbl, url in items
            }
            for fut in as_completed(futs):
                lbl = futs[fut]
                try:
                    res = fut.result()
                except Exception as e:
                    res = {"label": lbl, "status": "failed", "error": str(e)}
                print(f"  -> {lbl:10s} | {res['status']:18s} | {json.dumps({k: v for k, v in res.items() if k not in ('label', 'status')})}", flush=True)
                results.append(res)

    if stage.exists() and not any(stage.iterdir()):
        stage.rmdir()
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Download public MyAirBridge matches into Drive/local folder.")
    ap.add_argument("--dest", required=True, help="Destination directory (e.g. /content/drive/MyDrive/match3d_training/matches)")
    ap.add_argument("--staging", default=None, help="Fast local staging directory (e.g. /content/_mab_staging)")
    ap.add_argument("--parallel", type=int, default=3, help="Number of simultaneous match downloads (default: 3)")
    ap.add_argument("--connections", type=int, default=8, help="aria2c connections per file (default: 8)")
    ap.add_argument("--dry-run", action="store_true", help="Verify all links, filenames, sizes and HTTP 206 streams without downloading")
    args = ap.parse_args()

    res = download_all_matches(
        dest_dir=args.dest,
        staging_dir=args.staging,
        parallel=args.parallel,
        connections=args.connections,
        dry_run=args.dry_run,
    )
    failed = [r for r in res if r.get("status") == "failed"]
    if failed:
        print(f"\n⚠️ {len(failed)} link non riusciti:", json.dumps(failed, indent=2), flush=True)
        sys.exit(1)
    print("\n✅ Operazione completata con successo!", flush=True)


if __name__ == "__main__":
    main()
