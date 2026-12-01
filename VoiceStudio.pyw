# Double-click launcher (pythonw: no console window). Same as `python main.py`.
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "main.py"), run_name="__main__")
