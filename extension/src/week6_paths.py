"""Resolve the parent repository from this file, independently of cwd."""
from pathlib import Path
import sys

EXTENSION = Path(__file__).resolve().parents[1]
ROOT = EXTENSION.parent
SOURCE = ROOT / "src"
WEEK5 = ROOT / "results" / "holdem"
RUNS = EXTENSION / "results" / "runs"
PILOT = EXTENSION / "results" / "holdem_pilot"
if not (SOURCE / "holdem_cfr.py").is_file():
    raise ImportError("Place the extension folder beside the original Regret-Raise src folder.")
sys.path.insert(0, str(SOURCE))
