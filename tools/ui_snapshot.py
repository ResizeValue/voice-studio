"""Screenshot every tab of the UI in a hidden Edge, with the real library and packs as mock data.

    python tools/ui_snapshot.py --out <folder> [--lang en uk] [--width 1380 --height 900]

The page runs exactly as in the app, except that window.pywebview.api answers from a JSON snapshot of
the real Api (state, voices, takes, drafts, batches, catalog, update status). Nothing appears on screen.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
TABS = ["speak", "voices", "create", "batch", "models"]
MOCK_JS = r"""
(function () {
  const params = new URLSearchParams(location.search);
  const data = window.__MOCK__;
  if (params.get("lang")) data.state.ui_language = params.get("lang");
  if (params.get("engine")) data.state.default_engine = params.get("engine");
  const answers = {
    state: () => data.state, voices: () => data.voices, takes: () => data.takes, drafts: () => data.drafts,
    batches: () => data.batches, catalog: () => data.catalog, update_status: () => data.update,
    update_check: () => data.update, jobs: () => data.jobs, set_ui_language: (l) => ({ ...data.state, ui_language: l }),
  };
  window.pywebview = { api: new Proxy({}, { get: (_, name) => async (...args) => (answers[name] ? answers[name](...args) : null) }) };
  window.addEventListener("load", () => {
    window.dispatchEvent(new Event("pywebviewready"));
    setTimeout(() => { const b = document.querySelector(`.nav[data-tab="${params.get("tab") || "speak"}"]`); if (b) b.click(); }, 300);
  });
})();
"""


def snapshot_data() -> dict:
    from studio.api import Api
    api = Api()
    voices = api.voices()
    data = {"state": api.state(), "voices": voices, "takes": api.takes(None, None, 6), "drafts": api.drafts(),
            "batches": api.batches(), "catalog": api.catalog(),
            "update": {**api.update_status(), "state": "ready", "info": {"latest": "9.9.9"}}, "jobs": []}
    api._pool.stop_all()
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--lang", nargs="+", default=["en", "uk"])
    parser.add_argument("--tabs", nargs="+", default=TABS)
    parser.add_argument("--width", type=int, default=1380)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--engine", help="engine id to preselect, e.g. kokoro@runtime-torch-rocm")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="vs-ui-"))
    try:
        shutil.copytree(ROOT / "ui", work / "ui")
        (work / "ui" / "mock-data.js").write_text("window.__MOCK__ = " + json.dumps(snapshot_data(), ensure_ascii=False)
                                                  + ";", encoding="utf-8")
        (work / "ui" / "mock.js").write_text(MOCK_JS, encoding="utf-8")
        page = work / "ui" / "index.html"
        html = page.read_text(encoding="utf-8")
        page.write_text(html.replace('<script src="i18n.js"></script>',
                                     '<script src="mock-data.js"></script><script src="mock.js"></script>'
                                     '<script src="i18n.js"></script>'), encoding="utf-8")
        for lang in args.lang:
            for tab in args.tabs:
                suffix = f"-{args.engine.split('@')[0]}" if args.engine else ""
                target = out / f"{tab}-{lang}{suffix}.png"
                url = page.as_uri() + f"?tab={tab}&lang={lang}" + (f"&engine={args.engine}" if args.engine else "")
                subprocess.run([str(EDGE), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                                f"--user-data-dir={work / 'profile'}", f"--window-size={args.width},{args.height}",
                                "--virtual-time-budget=5000", f"--screenshot={target}", url],
                               check=True, capture_output=True, timeout=120)
                print(target)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
