"""Head-less end-to-end check: one generate job (2 takes, radio, Whisper) through the real Api.

    runtimes/app/Scripts/python.exe tools/smoke_test.py [voice_id] [--runtime qwen-gpu] [--full <export folder>]
--full also designs one voice candidate and runs + exports a one-line batch.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio.api import Api  # noqa: E402


def wait(api: Api, job: dict) -> dict:
    last = None
    while True:
        state = api.job(job["id"])
        if state["progress"] != last:
            last = state["progress"]
            print(f"  [{time.strftime('%H:%M:%S')}] {state['state']}: {last}", flush=True)
        if state["state"] in ("done", "error", "cancelled"):
            return state
        time.sleep(0.5)


def main() -> None:
    api = Api()
    runtime = sys.argv[sys.argv.index("--runtime") + 1] if "--runtime" in sys.argv else api.state()["default_engine"]
    print("engines:", [e["id"] for e in api.state()["engines"]], "asr:", api.state()["asr"], "| using", runtime)
    voices = api.voices()
    voice = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else voices[0]["id"]
    print("voice:", voice)
    rows = api.batch_parse("id,text\nVO_EN_test_01,Contact front. Two hundred meters.\n")
    assert rows == [{"id": "VO_EN_test_01", "text": "Contact front. Two hundred meters."}], rows
    start = time.monotonic()
    result = wait(api, api.generate(voice, "Squad, move up and hold that ridge.", "English", 2, 1234, runtime,
                                    {}, ["radio_hard"], True))
    print("generate:", result["state"], result["error"] or result["result"], f"{time.monotonic() - start:.0f} s")
    for take in api.takes(voice, None, 2):
        print("  take", take["id"], take["duration"], "s, gen", take["gen_seconds"], "s, asr", take.get("asr"),
              "fx", list(take["fx_paths"]))
    ok = result["state"] == "done"
    if "--full" in sys.argv:
        design = wait(api, api.design("A calm female radio operator in her thirties, clear mid voice, dry studio "
                                      "recording, one isolated speaker.", "Control here. All units, hold your "
                                      "positions and report contacts.", "English", 3, 77, runtime, {}))
        print("design:", design["state"], design["error"] or design["result"])
        ok &= design["state"] == "done"
        batch = wait(api, api.batch_run("smoke-batch", rows, voice, "English", 1, 5, runtime, {}, [], False))
        print("batch:", batch["state"], batch["error"] or batch["result"])
        out = Path(sys.argv[sys.argv.index("--full") + 1])
        export = api.batch_export("smoke-batch", str(out), "radio_hard")
        print("export:", export, sorted(p.name for p in out.iterdir()))
        ok &= batch["state"] == "done" and export["exported"] == 1
    api._shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
