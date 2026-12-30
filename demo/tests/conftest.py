import sys
from pathlib import Path

# note: demo modules are flat files in demo/src/ (no package); make them
# importable regardless of pytest's cwd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
