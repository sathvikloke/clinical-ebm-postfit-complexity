
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecg_public.common import DEFAULT_ROOT  # noqa: E402
from ecg_public.registry import generate  # noqa: E402

if __name__ == "__main__":
    print(generate(DEFAULT_ROOT))
