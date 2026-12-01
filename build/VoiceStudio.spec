# PyInstaller spec: a windowed one-folder build, dist/VoiceStudio/VoiceStudio.exe.
#   runtimes/app/Scripts/python.exe -m PyInstaller build/VoiceStudio.spec --noconfirm --distpath dist --workpath build/work
# Models and their Python runtimes are NOT bundled: they are packs (studio/packs.py).
from pathlib import Path

ROOT = Path(SPECPATH).parent
block_cipher = None

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    datas=[(str(ROOT / "ui"), "ui"), (str(ROOT / "workers"), "workers"), (str(ROOT / "assets"), "assets"),
           (str(ROOT / "catalog.json"), ".")],  # the offline fallback of the pack catalog
    hiddenimports=["webview.platforms.winforms", "webview.platforms.edgechromium", "clr"],
    excludes=["tkinter", "matplotlib", "PyInstaller", "PIL"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name="VoiceStudio", console=False,
    icon=str(ROOT / "assets" / "icon.ico"), version=str(ROOT / "build" / "version_info.txt"),
)
coll = COLLECT(exe, a.binaries, a.datas, name="VoiceStudio")
