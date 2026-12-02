"""Render a recorded game (website/replays/<file>.json) to an .mp4 clip or an animated .gif for the README.

    python scripts/render_video.py --replay win-30000121.json --out videos/final.mp4 --fps 4 --last 70
    python scripts/render_video.py --replay win-30000121.json --out results/videos/win.gif --fps 4 --last 70

Opens website/replay.html in headless Chrome (Playwright), takes a screenshot of every step in the
chosen range and joins them with ffmpeg: H.264/yuv420p for .mp4, a 64-colour palette for .gif.
Needs: `pip install playwright` (uses the installed Chrome) and ffmpeg on PATH.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "website"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def serve() -> tuple[http.server.ThreadingHTTPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(SITE))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--replay", required=True, help="file name in website/replays/")
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=float, default=3.0, help="game steps shown per second")
    p.add_argument("--first", type=int, default=None, help="show only the first N steps")
    p.add_argument("--last", type=int, default=None, help="show only the last N steps")
    p.add_argument("--hold", type=float, default=2.0, help="seconds to hold the final frame")
    p.add_argument("--width", type=int, default=1100)
    p.add_argument("--height", type=int, default=640)
    p.add_argument("--gif-width", type=int, default=760, help="width of an .gif output")
    a = p.parse_args()

    from playwright.sync_api import sync_playwright

    n = len(json.loads((SITE / "replays" / a.replay).read_text(encoding="utf-8"))["steps"])
    steps = list(range(n))
    if a.first:
        steps = steps[: a.first]
    if a.last:
        steps = steps[-a.last:]
    srv, port = serve()
    tmp = Path(tempfile.mkdtemp())
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome")
            page = browser.new_page(viewport={"width": a.width, "height": a.height}, device_scale_factor=1)
            page.goto(f"http://127.0.0.1:{port}/replay.html?file={a.replay}")
            page.wait_for_function("game !== null")
            page.add_style_tag(content=".card, .bar > div { transition: none !important; }")
            for k, s in enumerate(steps):
                page.evaluate(f"go({s})")
                page.screenshot(path=str(tmp / f"f{k:05d}.png"))
            browser.close()
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        src = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(tmp / "f%05d.png")]
        hold = f"tpad=stop_mode=clone:stop_duration={a.hold}"
        if out.suffix == ".gif":  # animated GIF: plays inline in a GitHub README when committed to the repo
            vf = f"{hold},fps={a.fps},scale={a.gif_width}:-1:flags=lanczos,split[a][b];" \
                 "[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none"
            subprocess.run(src + ["-filter_complex", vf, "-loop", "0", str(out)], check=True)
        else:
            subprocess.run(src + ["-vf", f"{hold},fps=24,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
                                  "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", str(out)], check=True)
        print(f"{a.replay}: steps {steps[0]}..{steps[-1]} -> {out} ({out.stat().st_size / 1e6:.1f} MB, "
              f"{len(steps) / a.fps + a.hold:.0f} s)")
    finally:
        srv.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
