"""Everything the UI can call (pywebview js_api: window.pywebview.api.<method>).

Public methods only take and return JSON-friendly values. Internal objects are
underscored so pywebview does not try to expose them.
"""
from __future__ import annotations

import base64
import csv
import io
import os
import random
import re
import shutil
import time
from pathlib import Path

import webview

import webbrowser

import threading

from . import download, i18n, packs, radio, recorder, updater, voicefx, voicerepair
from . import settings as settings_module
from .jobs import JobQueue
from .library import Library, new_id, slug
from .recordings import READING, VOICE_LANGUAGE, Recordings
from .settings import LOGS, VERSION
from .workers import WorkerPool

LANGUAGES = ["English", "Auto", "German", "French", "Spanish", "Italian", "Portuguese", "Russian",
             "Chinese", "Japanese", "Korean"]
AUDIO_TYPES = ("Audio (*.wav;*.flac;*.mp3;*.ogg)",)


def _seed(value, offset: int = 0) -> int:
    if value in (None, "", "random"):
        return random.randrange(1, 2**31)
    return int(value) + offset


class Api:
    def __init__(self):
        self._settings = settings_module.load()
        self._t = i18n.Translator(self._settings.get("ui_language", "en"))
        self._jobs = JobQueue()
        self._window = None
        self._pool = WorkerPool({})
        self._catalog = {"packs": []}
        self._gpus = None
        self._recorder = recorder.Recorder()
        # self-update state, outside the job queue so a long generation never holds it up
        self._update = {"state": "idle", "info": None, "setup": None, "error": None, "progress": ""}
        self._open_data()

    def _open_data(self) -> None:
        """(Re)open the library and the packs of the current data root."""
        self._paths = settings_module.data_paths(self._settings)
        self._library = Library(str(self._paths["library"]))
        self._recordings = Recordings(self._paths["root"] / "recordings")
        self._fx_levels = {}  # (recording id, mtime) -> its band levels, for the clarity curve
        self._rescan()

    def _rescan(self) -> None:
        self._packs = packs.scan(self._paths["packs"])
        self._engines = packs.engines(self._packs, self._paths["cache"])
        self._pool.reset(self._engines)

    def _attach(self, window) -> None:
        self._window = window

    def _shutdown(self) -> None:
        self._recorder.cancel()
        self._pool.stop_all()
        # a downloaded update installs quietly when the window closes (no restart: the user left)
        if self._update["state"] == "ready" and self._settings.get("auto_update", True) and updater.can_self_update():
            updater.run_installer(self._update["setup"], relaunch=False, setup_version=self._update["info"]["latest"])

    # ---- self-update --------------------------------------------------------------------------
    def update_status(self) -> dict:
        return {**self._update, "auto": self._settings.get("auto_update", True), "version": VERSION,
                "self_update": updater.can_self_update()}

    def update_check(self, manual: bool = False) -> dict:
        if self._update["state"] in ("checking", "downloading"):
            return self.update_status()
        self._update.update(state="checking", error=None)

        class _Progress:  # the job-like object download_setup reports to
            def report(inner, text):
                self._update["progress"] = text

            def check(inner):
                pass

        def run():
            try:
                info = updater.check()
                self._update["info"] = info
                if not info["newer"]:
                    self._update["state"] = "none"
                    return
                self._update["state"] = "available"
                if info["self_update"] and info["setup_url"] and (manual or self._settings.get("auto_update", True)):
                    self._update["state"] = "downloading"
                    self._update["setup"] = updater.download_setup(info, _Progress())
                    self._update["state"] = "ready"
            except Exception as error:  # offline or rate-limited: try again next start
                self._update.update(state="error", error=f"{type(error).__name__}: {error}")
                print("update check:", self._update["error"], flush=True)
        threading.Thread(target=run, daemon=True).start()
        return self.update_status()

    def update_install(self) -> None:
        """Install the downloaded update now and start the new version."""
        if self._update["state"] != "ready":
            raise ValueError(self._t("update_not_ready"))
        self._pool.stop_all()
        updater.run_installer(self._update["setup"], relaunch=True, setup_version=self._update["info"]["latest"])
        self._update["state"] = "installing"
        if self._window:
            self._window.destroy()

    def update_open_page(self) -> None:
        info = self._update.get("info") or {}
        webbrowser.open(info.get("page") or f"https://github.com/{updater.REPO}/releases/latest")

    def open_link(self, name: str) -> None:
        """Open one of the app's own pages in the browser (a fixed list: the page cannot ask for any URL)."""
        links = {"github": f"https://github.com/{updater.REPO}", "discord": "https://discord.gg/xhBR4y22gg",
                 "releases": f"https://github.com/{updater.REPO}/releases"}
        if name in links:
            webbrowser.open(links[name])

    def set_auto_update(self, enabled: bool) -> dict:
        self._settings = settings_module.save({"auto_update": bool(enabled)})
        return self.update_status()

    def _default_engine(self) -> str | None:
        tts = [k for k in self._engines if k not in ("asr", "enhance", "restore")]
        wanted = self._settings.get("default_engine")
        return wanted if wanted in tts else (tts[0] if tts else None)

    # ---- general ------------------------------------------------------------------------------
    def state(self) -> dict:
        engines = [{"id": key, **{k: v for k, v in spec.items() if k in ("label", "engine", "license", "runtime",
                                                                         "can_design", "can_clone", "can_speak",
                                                                         "batch_size", "languages", "params",
                                                                         "voices", "accent_free")}}
                   for key, spec in self._engines.items() if key not in ("asr", "enhance", "restore")]
        return {"version": VERSION, "engines": engines, "default_engine": self._default_engine(),
                "asr": "asr" in self._engines, "enhance": "enhance" in self._engines,
                "restore": "restore" in self._engines, "packs": self._packs,
                "missing": packs.missing(self._packs, self._engines),
                "packs_dir": str(self._paths["packs"]), "packs_url": self._settings.get("packs_url"),
                "data_root": str(self._paths["root"]), "library": str(self._paths["library"]), "logs": str(LOGS),
                "languages": LANGUAGES, "presets": {k: self._t(f"preset.{k}") for k in radio.PRESETS},
                "ui_language": self._t.language, "ui_languages": i18n.LANGUAGES}

    def models_loaded(self) -> list:
        """Engines whose process holds a model in memory, for the side panel's "free memory" button."""
        return [{"id": name, "label": self._engines.get(name, {}).get("label") or name}
                for name in self._pool.loaded()]

    def models_release(self) -> dict:
        """Stop every idle engine process: its model leaves video memory and RAM (a request in flight finishes)."""
        stopped, busy = self._pool.release_idle()
        return {"stopped": stopped, "busy": busy}

    def log_client(self, message: str) -> None:
        """A UI error (window.onerror / unhandled promise) lands in logs/app.log."""
        print(f"[ui {time.strftime('%H:%M:%S')}] {message}", flush=True)

    def set_ui_language(self, language: str) -> dict:
        self._t = i18n.Translator(language)
        self._settings = settings_module.save({"ui_language": self._t.language})
        return self.state()

    def set_default_engine(self, engine: str) -> None:
        self._settings = settings_module.save({"default_engine": engine})

    # ---- packs and data -----------------------------------------------------------------------
    def packs_rescan(self) -> dict:
        self._rescan()
        return self.state()

    def packs_open_folder(self) -> None:
        self._paths["packs"].mkdir(parents=True, exist_ok=True)
        os.startfile(str(self._paths["packs"]))

    def packs_download_page(self) -> None:
        webbrowser.open(self._settings.get("packs_url") or settings_module.DEFAULT_PACKS_URL)

    def packs_install_zip(self) -> dict | None:
        picked = self._window.create_file_dialog(webview.FileDialog.OPEN, allow_multiple=True,
                                                 file_types=("Voice Studio pack (*.zip)",))
        if not picked:
            return None

        def run(job):
            self._pool.stop_all()  # a running worker may hold files of the pack being replaced
            installed = []
            for index, path in enumerate(picked, 1):
                job.check()
                name = Path(path).name
                installed.append(packs.install_zip(Path(path), self._paths["packs"],
                                                   lambda p: job.report(f"{index}/{len(picked)} {name}: {p}")))
            self._rescan()
            return {"installed": installed}
        return self._jobs.submit("install", self._t("job_install", n=len(picked)), run)

    def catalog(self) -> dict:
        """Downloadable packs with their local state; fetched on every call (the Models tab opens rarely)."""
        self._catalog = download.load_catalog(self._settings.get("catalog_url"))
        if self._gpus is None:
            self._gpus = download.gpu_names()
        profile = download.hardware_profile(self._gpus)
        return {"items": download.merge(self._catalog, self._packs, profile), "source": self._catalog.get("source"),
                "offline_reason": self._catalog.get("offline_reason"), "profile": profile, "gpus": self._gpus,
                "free_bytes": download.free_bytes(self._paths["packs"]), "packs_dir": str(self._paths["packs"])}

    def packs_download(self, ids: list) -> dict:
        by_id = {e["id"]: e for e in self._catalog.get("packs", [])}
        installed = {p["id"] for p in self._packs if p.get("ok")}
        wanted, queue = [], list(ids)
        while queue:  # a model pulls in the libraries it needs (requires), unless they are installed
            pack_id = queue.pop(0)
            if pack_id in wanted or pack_id not in by_id:
                continue
            wanted.append(pack_id)
            queue += [r for r in by_id[pack_id].get("requires", []) if r not in installed]
        entries = [by_id[i] for i in wanted]
        if not entries:
            raise ValueError(self._t("nothing_to_download"))

        def run(job):
            self._pool.stop_all()  # a running worker may hold files of a pack being replaced
            done = []
            for index, entry in enumerate(entries, 1):
                job.check()
                job.report(f"{index}/{len(entries)} {entry['id']}")
                done.append(download.fetch_pack(entry, self._paths["packs"], job))
                self._rescan()
            return {"installed": done}
        names = ", ".join(e["name"] for e in entries)
        return self._jobs.submit("download", self._t("job_download", names=names[:80]), run)

    def packs_remove(self, pack_id: str) -> dict:
        self._pool.stop_all()
        packs.remove(self._paths["packs"], pack_id)
        self._rescan()
        return self.state()

    def set_data_root(self) -> dict | None:
        picked = self._window.create_file_dialog(webview.FileDialog.FOLDER)
        if not picked:
            return None
        self._pool.stop_all()
        self._settings = settings_module.save({"data_root": picked[0]})
        self._open_data()
        return self.state()

    def audio(self, path: str) -> str:
        data = Path(path).read_bytes()
        return "data:audio/wav;base64," + base64.b64encode(data).decode("ascii")

    def open_folder(self, path: str) -> None:
        target = Path(path)
        os.startfile(str(target if target.is_dir() else target.parent))

    def pick_audio(self) -> str | None:
        picked = self._window.create_file_dialog(webview.FileDialog.OPEN, file_types=AUDIO_TYPES)
        return picked[0] if picked else None

    def pick_text_file(self) -> str | None:
        picked = self._window.create_file_dialog(webview.FileDialog.OPEN,
                                                 file_types=("Text or CSV (*.csv;*.tsv;*.txt)", "All files (*.*)"))
        return picked[0] if picked else None

    def pick_folder(self) -> str | None:
        picked = self._window.create_file_dialog(webview.FileDialog.FOLDER)
        return picked[0] if picked else None

    def read_text_file(self, path: str) -> str:
        return Path(path).read_text(encoding="utf-8-sig")

    # ---- jobs ---------------------------------------------------------------------------------
    def jobs(self) -> list:
        return self._jobs.list()

    def job(self, job_id: str):
        return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> None:
        self._jobs.cancel(job_id)

    def engine_info(self, runtime: str) -> dict:
        def run(job):
            job.report(self._t("p_starting"))
            return self._pool.get(runtime).call("info", on_progress=job.report)
        return self._jobs.submit("info", self._t("job_engine", runtime=runtime), run)

    # ---- voices -------------------------------------------------------------------------------
    def voices(self) -> list:
        return self._library.voices()

    def voice_update(self, voice_id: str, changes: dict) -> dict:
        return self._library.update_voice(voice_id, changes)

    def voice_delete(self, voice_id: str) -> None:
        self._library.delete_voice(voice_id)

    def voice_from_file(self, name: str, path: str, text: str, language: str, tags: list, consent: bool) -> dict:
        if not consent:
            raise ValueError(self._t("consent"))
        if not name.strip() or not Path(path).exists():
            raise ValueError(self._t("need_name_file"))
        return self._library.create_voice(name.strip(), path, text.strip(), origin="recording", language=language,
                                          tags=tags, source_file=str(path))

    def transcribe(self, path: str, language: str = "English") -> dict:
        def run(job):
            job.report(self._t("p_transcribing"))
            return self._pool.get("asr").call("check", {"path": path, "text": "", "language": language},
                                              on_progress=job.report)
        return self._jobs.submit("asr", self._t("job_transcribe"), run)

    # ---- studio: microphone, recordings, clean-up -----------------------------------------------
    def rec_devices(self) -> list:
        return recorder.devices()

    def rec_start(self, device_id) -> dict:
        self._recorder.start(None if device_id in (None, "") else int(device_id))
        return self._recorder.level()

    def rec_level(self) -> dict:
        return self._recorder.level()

    def rec_stop(self, keep: bool, name: str = "", text: str = "", language: str = "") -> dict:
        """keep=False: a microphone check, only the analysis comes back. keep=True: a saved recording."""
        wave, analysis = self._recorder.stop()
        if not keep:
            return {"analysis": analysis}
        if "no_signal" in analysis["verdicts"]:
            raise ValueError(self._t("rec_no_signal"))
        name = name.strip() or time.strftime("Recording %Y-%m-%d %H:%M")
        return self._recordings.create(recorder.trim_silence(wave), name, "mic", text.strip(), language)

    def rec_cancel(self) -> None:
        self._recorder.cancel()

    def reading_texts(self) -> dict:
        return {"texts": READING, "voice_language": VOICE_LANGUAGE}

    def recordings(self) -> list:
        return self._recordings.list()

    def recording_import(self) -> dict | None:
        picked = self._window.create_file_dialog(webview.FileDialog.OPEN, file_types=AUDIO_TYPES)
        if not picked:
            return None
        wave = recorder.load(picked[0])
        return self._recordings.create(wave, Path(picked[0]).stem, "file", source_file=picked[0])

    def recording_update(self, rec_id: str, changes: dict) -> dict:
        return self._recordings.update(rec_id, changes)

    def recording_delete(self, rec_id: str) -> None:
        self._recordings.delete(rec_id)

    def fx_spec(self) -> dict:
        """The voice chain for the Studio tab: stages, presets, and the chain the user had last."""
        out = voicefx.spec()
        stored = self._settings.get("studio_chain")
        if not stored or "declick" not in stored:  # a 0.7 chain mixed instead of repairing: start from the preset
            stored, self._settings["studio_preset"] = None, out["default_preset"]
        out["chain"] = voicefx.normalise_chain(stored or out["presets"][out["default_preset"]])
        out["preset"] = self._settings.get("studio_preset", out["default_preset"])
        return out

    def fx_curve(self, chain: dict, rec_id: str = "") -> dict:
        """The curve the Studio tab draws; with a recording, the clarity stage's correction for that take."""
        levels = None
        if rec_id:
            try:
                item = self._recordings.get(rec_id)
                key = (rec_id, Path(item["path"]).stat().st_mtime)
                if key not in self._fx_levels:
                    self._fx_levels = {key: voicerepair.band_levels(recorder.load(item["path"]).astype("float64"))}
                levels = self._fx_levels[key]
            except (OSError, ValueError):
                levels = None
        return voicefx.curve(chain, clarity_levels=levels)

    def fx_remember(self, chain: dict, preset: str) -> None:
        self._settings = settings_module.save({"studio_chain": voicefx.normalise_chain(chain), "studio_preset": preset})

    def recording_clean(self, rec_id: str, chain: dict | None = None, preset: str = "") -> dict:
        """The voice chain on a recording -> clean.wav. Noise removal (DeepFilterNet, when installed) runs first
        and is kept as denoised-<dB>.wav, so turning the other knobs re-runs only the fast numpy stages."""
        item = self._recordings.get(rec_id)
        chain = voicefx.normalise_chain(chain if chain is not None else self.fx_spec()["chain"])
        self.fx_remember(chain, preset or "custom")

        def run(job):
            folder = Path(item["folder"])
            source, denoised = item["path"], False
            if chain["denoise"]["on"] and "enhance" in self._engines:
                reduce_db = chain["denoise"]["reduce_db"]
                target = folder / f"denoised-{int(reduce_db)}.wav"
                if not target.exists() or target.stat().st_mtime < Path(item["path"]).stat().st_mtime:
                    job.report(self._t("p_denoise"))
                    params = {"atten_lim_db": None if reduce_db >= 100 else float(reduce_db)}
                    self._pool.get("enhance").call("enhance", {"items": [{"in": source, "out": str(target)}],
                                                               "params": params}, on_progress=job.report)
                    for old in folder.glob("denoised-*.wav"):
                        if old != target:
                            old.unlink(missing_ok=True)
                source, denoised = str(target), True
            job.check()
            restored = False
            if chain["restore"]["on"] and "restore" in self._engines:
                r = chain["restore"]
                params = {"mode": "enhance", "lambd": round(r["strength"] / 100, 2), "tau": round(r["freedom"] / 100, 2),
                          "nfe": int(r["quality"])}
                key = f"{Path(source).stem}-{int(r['strength'])}-{int(r['freedom'])}-{int(r['quality'])}"
                target = folder / f"restored-{key}.wav"
                if not target.exists() or target.stat().st_mtime < Path(source).stat().st_mtime:
                    job.report(self._t("p_restore"))
                    self._pool.release_others("restore")  # the GPU's memory: a loaded TTS model and this do not both fit
                    self._pool.get("restore").call("restore", {"items": [{"in": source, "out": str(target)}],
                                                               "params": params},
                                                   on_progress=lambda p: job.report(self._t("p_restore_sub", p=p)))
                    for old in folder.glob("restored-*.wav"):
                        if old != target:
                            old.unlink(missing_ok=True)
                source, restored = str(target), True
                job.check()
            job.report(self._t("p_studio"))
            raw = recorder.load(item["path"])
            report = {}
            wave = voicefx.process(recorder.load(source), chain, report=report,
                                   progress=lambda stage: job.report(self._t("p_stage", stage=self._t("fx_" + stage))))
            recorder.write(folder / "clean.wav", wave)
            return self._recordings.update(rec_id, {"clean": {
                "denoised": denoised, "restored": restored, "chain": chain, "preset": preset or "custom",
                "created": time.strftime("%Y-%m-%d %H:%M:%S"), "analysis": recorder.analyse(wave),
                "before": voicefx.measure(raw), "after": voicefx.measure(wave), "report": report}})
        return self._jobs.submit("clean", self._t("job_clean", name=item.get("name", "")), run)

    def recording_export(self, rec_id: str) -> str | None:
        """Save the processed recording (or the original, when there is none) where the user picks."""
        item = self._recordings.get(rec_id)
        source = item["clean_path"] or item["path"]
        suffix = "" if not item["clean_path"] else " (studio)"
        picked = self._window.create_file_dialog(webview.FileDialog.SAVE, save_filename=f"{item['name']}{suffix}.wav",
                                                 file_types=("WAV (*.wav)",))
        if not picked:
            return None
        target = Path(picked if isinstance(picked, str) else picked[0])
        if target.suffix.lower() != ".wav":
            target = target.with_suffix(".wav")
        shutil.copyfile(source, target)
        return str(target)

    def recording_transcribe(self, rec_id: str, language: str = "Auto") -> dict:
        item = self._recordings.get(rec_id)

        def run(job):
            job.report(self._t("p_transcribing"))
            heard = self._pool.get("asr").call("check", {"path": item["clean_path"] or item["path"], "text": "",
                                                         "language": language}, on_progress=job.report)
            return self._recordings.update(rec_id, {"text": heard["heard"]})
        return self._jobs.submit("asr", self._t("job_transcribe"), run)

    # ---- VoiceDesign --------------------------------------------------------------------------
    def design(self, instruct: str, text: str, language: str, count: int, seed, runtime: str, params: dict) -> dict:
        if not instruct.strip() or not text.strip():
            raise ValueError(self._t("need_design"))
        count = max(1, min(int(count), 8))

        def run(job):
            worker = self._pool.get(runtime)
            self._pool.release_others(runtime)
            made, size = [], self._batch_size(runtime)
            for start in range(0, count, size):
                job.check()
                ids = [new_id("d") for _ in range(min(size, count - start))]
                chunk_seed = _seed(seed, start)
                job.report(self._t("p_candidates", a=start + 1, b=start + len(ids), n=count))
                results = worker.call("design", {"text": text, "instruct": instruct, "language": language,
                                                 "seed": chunk_seed, "params": params,
                                                 "outs": [str(self._library.draft_path(i)) for i in ids]},
                                      on_progress=lambda p: job.report(self._t("p_candidates_sub", n=count, p=p)))["drafts"]
                for draft_id, result in zip(ids, results):
                    self._library.save_draft_meta(draft_id, {
                        "id": draft_id, "instruct": instruct, "text": text, "language": language, "seed": chunk_seed,
                        "batch_position": result.get("batch_position"), "batch_size": result.get("batch_size"),
                        "params": params, "runtime": runtime, "model": result.get("model"),
                        "duration": result.get("duration"), "seconds": result.get("seconds"),
                        "created": time.strftime("%Y-%m-%d %H:%M:%S")})
                    made.append(draft_id)
            return {"drafts": made}
        return self._jobs.submit("design", self._t("job_design", text=instruct[:40]), run)

    def drafts(self) -> list:
        return self._library.drafts()

    def draft_drop(self, draft_id: str) -> None:
        self._library.drop_draft(draft_id)

    def draft_save(self, draft_id: str, name: str, tags: list) -> dict:
        voice = self._library.promote_draft(draft_id, name.strip() or "New voice")
        return self._library.update_voice(voice["id"], {"tags": tags})

    # ---- generation ---------------------------------------------------------------------------
    def _generate(self, job, runtime: str, lines: list, takes: int, seed, params: dict, presets: list,
                  check_words: bool, batch: str | None) -> dict:
        """lines x takes generations, sent to the model in chunks of the runtime's batch size.

        A chunk is one model call with one seed (the GPU runs 8 lines in about the time of 1-2), so the
        recorded seed of a take is its CHUNK's seed plus its position in the chunk.
        """
        worker = self._pool.get(runtime)
        self._pool.release_others(runtime)
        builtin = {v["id"]: v for v in (self._engines.get(runtime) or {}).get("voices", [])}
        voices = {}
        work = []
        for line in lines:
            # "builtin:<id>" is one of the model's own voices (Kokoro); anything else is a library voice
            key = line["voice"]
            if key.startswith("builtin:"):
                preset = builtin.get(key.split(":", 1)[1])
                if preset is None:
                    raise ValueError(self._t("unknown_voice", voice=key.split(":", 1)[1]))
                voice = voices.setdefault(key, {"id": key, "name": preset.get("name", preset["id"]),
                                                "builtin": preset["id"], "language": preset.get("language")})
            else:
                voice = voices.setdefault(key, self._library.voice(key))
            language = line.get("language") or voice.get("language") or "English"
            work += [(line, voice, language) for _ in range(takes)]
        made, size, chunk_index = [], self._batch_size(runtime), 0
        for start in range(0, len(work), size):
            job.check()
            chunk = work[start:start + size]
            # a line's own seed wins when the whole chunk is that line (a reproducible re-take)
            own = {c[0].get("seed") for c in chunk}
            chunk_seed = _seed(own.pop() if len(own) == 1 and None not in own else seed, chunk_index)
            chunk_index += 1
            ids = [new_id("t") for _ in chunk]
            label = self._t("p_chunk", a=start + 1, b=start + len(chunk), n=len(work))
            job.report(label)
            if all(voice.get("builtin") for _, voice, _ in chunk):
                command = "speak"
                items = [{"text": line["text"], "language": language, "voice": voice["builtin"],
                          "speed": params.get("speed", 1.0),
                          "out": str(self._library.take_folder(take_id) / "take.wav")}
                         for take_id, (line, voice, language) in zip(ids, chunk)]
            else:
                command = "clone"
                items = [{"text": line["text"], "language": language,
                          "out": str(self._library.take_folder(take_id) / "take.wav"),
                          "ref_audio": voice["reference_path"], "ref_text": voice.get("reference_text", "")}
                         for take_id, (line, voice, language) in zip(ids, chunk)]
            results = worker.call(command, {"seed": chunk_seed, "params": params, "items": items},
                                  on_progress=lambda p: job.report(f"{label}: {p}"))["takes"]
            for take_id, (line, voice, language), result in zip(ids, chunk, results):
                folder = self._library.take_folder(take_id)
                take = {"id": take_id, "voice_id": voice["id"], "voice_name": voice.get("name"),
                        "text": line["text"], "language": language, "seed": chunk_seed,
                        "batch_position": result.get("batch_position"), "batch_size": result.get("batch_size"),
                        "params": params, "runtime": runtime, "model": result.get("model"),
                        "duration": result.get("duration"), "gen_seconds": result.get("seconds"),
                        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "starred": False, "fx": [], "batch": batch, "line_id": line.get("line_id")}
                for preset in presets:
                    radio.render(str(folder / "take.wav"), preset, str(folder / f"{preset}.wav"))
                    take["fx"].append(preset)
                if check_words:
                    job.report(f"{label}: {self._t('p_check')}")
                    take["asr"] = self._pool.get("asr").call("check", {"path": str(folder / "take.wav"),
                                                                       "text": line["text"], "language": language})
                self._library.save_take(take)
                made.append(take_id)
        return {"takes": made}

    def _batch_size(self, runtime: str) -> int:
        spec = self._engines.get(runtime)
        if spec is None:
            raise ValueError(self._t("no_engine"))
        return max(1, int(spec.get("batch_size", 4)))

    def generate(self, voice_id: str, text: str, language: str, takes: int, seed, runtime: str, params: dict,
                 presets: list, check_words: bool) -> dict:
        if not text.strip():
            raise ValueError(self._t("empty_text"))
        lines = [{"voice": voice_id, "text": text.strip(), "language": language}]
        takes = max(1, min(int(takes), 10))
        return self._jobs.submit("generate", self._t("job_generate", text=text.strip()[:40]),
                                 lambda job: self._generate(job, runtime, lines, takes, seed, params, presets,
                                                            check_words, None))

    def takes(self, voice_id=None, batch=None, limit: int = 300) -> list:
        return self._library.takes(voice_id or None, batch, limit)

    def take_update(self, take_id: str, changes: dict) -> dict:
        allowed = {k: v for k, v in changes.items() if k in ("starred", "note")}
        return self._library.update_take(take_id, allowed)

    def take_delete(self, take_id: str) -> None:
        self._library.delete_take(take_id)

    def take_fx(self, take_id: str, preset: str) -> dict:
        take = self._library.take(take_id)
        folder = Path(take["path"]).parent
        radio.render(take["path"], preset, str(folder / f"{preset}.wav"))
        if preset not in take.get("fx", []):
            take["fx"] = [*take.get("fx", []), preset]
        return self._library.save_take({k: v for k, v in take.items() if k not in ("path", "fx_paths")})

    def take_check(self, take_id: str) -> dict:
        take = self._library.take(take_id)

        def run(job):
            job.report(self._t("p_check"))
            result = self._pool.get("asr").call("check", {"path": take["path"], "text": take["text"],
                                                          "language": take.get("language", "English")},
                                                on_progress=job.report)
            self._library.update_take(take_id, {"asr": result})
            return result
        return self._jobs.submit("asr", self._t("job_check"), run)

    # ---- batch --------------------------------------------------------------------------------
    def batch_parse(self, text: str) -> list:
        """CSV/TSV with a 'text' column (optional id, voice, language, seed) or one line per row."""
        text = text.lstrip("﻿")
        first = text.splitlines()[0] if text.strip() else ""
        rows = []
        if "text" in [c.strip().lower() for c in first.replace("\t", ",").replace(";", ",").split(",")]:
            delimiter = max(("\t", ";", ","), key=first.count)
            for row in csv.DictReader(io.StringIO(text), delimiter=delimiter):
                row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
                if row.get("text"):
                    rows.append(row)
        else:
            rows = [{"text": line.strip()} for line in text.splitlines() if line.strip()]
        for index, row in enumerate(rows, 1):
            # ids become file names: keep their case (VO_EN_ready_01), drop only unsafe characters
            row["id"] = re.sub(r"[^\w\-.]+", "_", row["id"]).strip("._") if row.get("id") else ""
            row["id"] = row["id"] or f"L{index:03d}"
        return rows

    def batch_run(self, name: str, rows: list, default_voice: str, language: str, takes: int, seed, runtime: str,
                  params: dict, presets: list, check_words: bool) -> dict:
        voices = self._library.voices()
        by_key = {v["id"].lower(): v["id"] for v in voices} | {v.get("name", "").lower(): v["id"] for v in voices}
        for preset in (self._engines.get(runtime) or {}).get("voices", []):  # a built-in voice by id or name
            by_key.setdefault(preset["id"].lower(), f"builtin:{preset['id']}")
            by_key.setdefault(str(preset.get("name", "")).lower(), f"builtin:{preset['id']}")
        name = name.strip() or time.strftime("batch-%Y%m%d-%H%M")
        lines = []
        for row in rows:
            voice = by_key.get((row.get("voice") or "").lower(), default_voice)
            if not voice:
                raise ValueError(self._t("row_no_voice", id=row["id"]))
            line = {"voice": voice, "text": row["text"], "language": row.get("language") or language,
                    "line_id": row["id"]}
            if row.get("seed"):
                line["seed"] = int(row["seed"])
            lines.append(line)
        takes = max(1, min(int(takes), 10))
        return self._jobs.submit("batch", self._t("job_batch", name=name, lines=len(lines), takes=takes),
                                 lambda job: self._generate(job, runtime, lines, takes, seed, params, presets,
                                                            check_words, name))

    def batches(self) -> list:
        return self._library.batches()

    def batch_export(self, name: str, folder: str, variant: str) -> dict:
        """One file per line: the starred take, else the best word score, else the newest."""
        takes = self._library.takes(batch=name, limit=100000)
        by_line: dict[str, list] = {}
        for take in takes:
            by_line.setdefault(take.get("line_id") or take["id"], []).append(take)
        target = Path(folder)
        target.mkdir(parents=True, exist_ok=True)
        manifest = io.StringIO()
        writer = csv.writer(manifest)
        writer.writerow(["id", "file", "text", "voice", "seed", "take", "word_score"])
        exported, missing = 0, []
        for line_id, items in sorted(by_line.items()):
            items.sort(key=lambda t: (not t.get("starred"), -(t.get("asr") or {}).get("score", 0), t["id"]))
            take = items[0]
            source = take["path"] if variant in ("", "dry", None) else take.get("fx_paths", {}).get(variant)
            if not source:
                if variant in radio.PRESETS:
                    source = self.take_fx(take["id"], variant)["fx_paths"][variant]
                else:
                    missing.append(line_id)
                    continue
            file_name = f"{line_id}.wav"
            shutil.copyfile(source, target / file_name)
            writer.writerow([line_id, file_name, take["text"], take.get("voice_name"), take.get("seed"), take["id"],
                             (take.get("asr") or {}).get("score", "")])
            exported += 1
        (target / f"{slug(name)}-manifest.csv").write_bytes(manifest.getvalue().encode("utf-8-sig"))
        return {"exported": exported, "missing": missing, "folder": str(target)}
