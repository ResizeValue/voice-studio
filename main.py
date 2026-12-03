"""Voice Studio: a desktop app for local text-to-speech, voice design and voice cloning."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from studio.settings import FROZEN, LOGS, RESOURCES, VERSION  # noqa: E402

# A windowed app has no console: the app's output and every uncaught error go to logs/app.log, in UTF-8.
LOGS.mkdir(parents=True, exist_ok=True)
_log = open(LOGS / "app.log", "a", encoding="utf-8", buffering=1)
if sys.stdout is None or FROZEN or "pythonw" in Path(sys.executable).name.lower():
    sys.stdout = sys.stderr = _log
else:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
print(f"--- Voice Studio {VERSION} start {time.strftime('%Y-%m-%d %H:%M:%S')}", file=_log)
if "--diag-ssl" in sys.argv:
    import os
    import ssl
    try:
        ssl.create_default_context()
        print("ssl before webview: ok", ssl.OPENSSL_VERSION, file=_log)
    except Exception as _error:
        print("ssl before webview: FAIL", repr(_error), getattr(_error, "filename", None), file=_log)
    print("env:", {k: v for k, v in os.environ.items() if "SSL" in k or "OPENSSL" in k or k == "PATH"}, file=_log)
    print("cwd:", os.getcwd(), "exe:", sys.executable, file=_log)

def _after_update_retry() -> None:
    """Started by the installer right after a silent update (--after-update [--attempt N]): the fresh
    DLLs can still be locked (installer finishing, antivirus scanning them) and an import then fails with
    "being used by another process". Wait, and on failure start again instead of showing nothing."""
    attempt = int(sys.argv[sys.argv.index("--attempt") + 1]) if "--attempt" in sys.argv else 0
    if attempt >= 5:
        return
    import subprocess
    time.sleep(3)
    args, skip = [], False
    for arg in sys.argv[1:]:  # everything but an old "--attempt N"
        if skip or arg == "--attempt":
            skip = not skip
            continue
        args.append(arg)
    subprocess.Popen([sys.executable, *args, "--attempt", str(attempt + 1)], close_fds=True)
    sys.exit(0)


if "--after-update" in sys.argv and "--attempt" not in sys.argv:
    time.sleep(3)  # let the installer and the antivirus let go of the new files
try:
    import webview  # noqa: E402

    from studio.api import Api  # noqa: E402
except (ImportError, OSError):
    if "--after-update" not in sys.argv:
        raise
    import traceback
    traceback.print_exc()
    _after_update_retry()
    raise


def selftest() -> int:
    """`VoiceStudio.exe --selftest [--generate]`: no window; checks resources, packs and engines.

    Writes logs/selftest.json and returns 0 when every installed engine answers.
    """
    import json
    api = Api()
    state = api.state()
    report = {"version": VERSION, "frozen": FROZEN, "resources": str(RESOURCES),
              "ui": (RESOURCES / "ui" / "index.html").exists(), "workers": (RESOURCES / "workers").is_dir(),
              "data_root": state["data_root"], "packs": [(p["id"], p["ok"]) for p in state["packs"]],
              "engines": {}, "asr": None, "generate": None}
    ok = report["ui"] and report["workers"]
    for engine in [e["id"] for e in state["engines"]] + (["asr"] if state["asr"] else []):
        try:
            info = api._pool.get(engine).call("info") if engine != "asr" else api._pool.get("asr").call(
                "check", {"path": str(RESOURCES / "assets" / "selftest.wav"), "text": "", "language": "English"})
            report["engines" if engine != "asr" else "asr"] = ({**report["engines"], engine: info}
                                                              if engine != "asr" else info)
        except Exception as error:
            ok = False
            report["engines"][engine] = f"ERROR {error}"
    if state.get("enhance"):
        try:
            report["enhance"] = api._pool.get("enhance").call("info")
        except Exception as error:
            ok = False
            report["enhance"] = f"ERROR {error}"
    try:  # PortAudio must load in the frozen app (sounddevice's DLL); listing devices records nothing
        report["mic_devices"] = [d["name"] for d in api.rec_devices()]
    except Exception as error:
        ok = False
        report["mic_devices"] = f"ERROR {type(error).__name__}: {error}"
    if "--generate" in sys.argv and state["engines"] and api.voices():
        job = api.generate(api.voices()[0]["id"], "Voice Studio self test.", "English", 1, 1, state["default_engine"],
                           {}, [], False)
        while (current := api.job(job["id"]))["state"] not in ("done", "error", "cancelled"):
            time.sleep(0.5)
        report["generate"] = {"state": current["state"], "error": current["error"]}
        ok &= current["state"] == "done"
        for take_id in (current.get("result") or {}).get("takes", []):
            api.take_delete(take_id)
    if "--check-update" in sys.argv or "--apply-update" in sys.argv:
        # pretend to be very old: the latest release must be found, downloaded and pass its checksum
        from studio import updater

        class _Quiet:
            def report(self, text):
                pass

            def check(self):
                pass
        try:
            info = updater.check("0.0.1")
            setup = updater.download_setup(info, _Quiet())
            report["update"] = {"latest": info["latest"], "sha256_published": bool(info["sha256"]),
                                "self_update": info["self_update"], "setup": setup}
            if "--apply-update" in sys.argv and info["self_update"]:
                # the real version guard applies: only the current release or newer is reinstalled
                updater.run_installer(setup, relaunch="--relaunch" in sys.argv, setup_version=info["latest"])
                report["update"]["applied"] = True
        except Exception as error:
            import traceback
            ok = False
            report["update"] = f"ERROR {type(error).__name__}: {error}"
            report["update_trace"] = traceback.format_exc()
    api._pool.stop_all()
    report["ok"] = bool(ok)
    (LOGS / "selftest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if ok else 1


def main() -> None:
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    api = Api()
    window = webview.create_window(f"Voice Studio {VERSION} · Blacksmith Forge", str(RESOURCES / "ui" / "index.html"), js_api=api,
                                   width=1380, height=900, min_size=(900, 600), background_color="#0e1013")
    api._attach(window)
    window.events.closed += api._shutdown
    webview.start(debug="--debug" in sys.argv)


if __name__ == "__main__":
    main()
