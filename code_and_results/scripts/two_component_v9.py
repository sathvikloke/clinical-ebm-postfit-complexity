import os
import sys
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(k, "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecg_two_component_v9.cli import main

if __name__ == "__main__":
    sys.exit(main())
