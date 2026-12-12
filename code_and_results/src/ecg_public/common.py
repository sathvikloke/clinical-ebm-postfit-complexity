
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "artifacts" / "public_omi"
CONFIG_PATH = PROJECT_ROOT / "configs" / "public_execution.json"


def digest_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path, algorithm="sha256") -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_json(path):
    return json.loads(Path(path).read_text())


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    with open(path, "a") as stream:
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())


def write_parquet(frame, path):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)
    return sha256_file(path)


def executed_source_files():

    files = sorted(PACKAGE_ROOT.rglob("*.py"))
    files += sorted((PROJECT_ROOT / "scripts").glob("public_omi*.py"))
    files += [PROJECT_ROOT / "configs" / "public_execution.json",
              PROJECT_ROOT / "configs" / "public_omi_recipe.json",
              PROJECT_ROOT / "requirements-tested.txt", PROJECT_ROOT / "pyproject.toml"]
    return [p for p in files if p.is_file()]


TRAINING_FILES = ("src/ecg_public/common.py", "src/ecg_public/data.py", "src/ecg_public/splits.py",
                  "src/ecg_public/model.py", "src/ecg_public/sampling.py", "src/ecg_public/train.py",
                  "configs/public_omi_recipe.json", "requirements-tested.txt")


def training_source_identity():

    per_file = {rel: sha256_file(PROJECT_ROOT / rel) for rel in TRAINING_FILES}
    return {"files": per_file, "training_source_sha256": digest_json(per_file)}


def source_identity():
    files = executed_source_files()
    per_file = {p.relative_to(PROJECT_ROOT).as_posix(): sha256_file(p) for p in files}
    try:
        git = ["git", "-C", str(PROJECT_ROOT)]
        revision = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(git + ["status", "--porcelain", "--", "src/ecg_public",
                                                "scripts", "configs"], text=True,
                                         stderr=subprocess.DEVNULL)
        dirty = bool(status.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision, dirty = None, None
    return {"git_revision": revision, "git_dirty_public_paths": dirty,
            "files": per_file, "source_sha256": digest_json(per_file)}


def runtime_identity(device: str):
    import numpy, scipy, sklearn, torch, pandas, pyarrow
    return {"python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(), "numpy": numpy.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "torch": torch.__version__, "pandas": pandas.__version__,
            "pyarrow": pyarrow.__version__, "device": device,
            "torch_num_threads": torch.get_num_threads(),
            "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "mps_available": bool(torch.backends.mps.is_available()),
            "cuda_available": bool(torch.cuda.is_available())}
