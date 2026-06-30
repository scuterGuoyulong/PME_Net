"""Convenience wrapper for IXI training.

Run either:

    python train.py

or:

    python IXI/train_VLM_JRS_brain_old.py
"""

from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parent
IXI_DIR = ROOT / "IXI"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(IXI_DIR))

runpy.run_path(str(IXI_DIR / "train_VLM_JRS_brain_old.py"), run_name="__main__")
