"""Convenience wrapper for IXI inference.

Run either:

    python infer.py

or:

    python IXI/infer.py
"""

from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parent
IXI_DIR = ROOT / "IXI"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(IXI_DIR))

runpy.run_path(str(IXI_DIR / "infer.py"), run_name="__main__")
