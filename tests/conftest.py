# ./tests/conftest.py
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# bench/, tools/synth/ and tools/label/ are script folders, not packages; make them importable.
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools" / "synth"))
sys.path.insert(0, str(ROOT / "tools" / "label"))
