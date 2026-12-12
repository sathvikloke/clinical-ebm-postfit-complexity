#!/usr/bin/env python









import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(_REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO, "src"))
os.environ["PYTHONPATH"] = os.path.join(_REPO, "src") + os.pathsep + os.environ.get("PYTHONPATH", "")

from ecg_smart_interactions.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
