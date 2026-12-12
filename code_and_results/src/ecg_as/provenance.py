
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch


def digest_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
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
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def runtime_identity():

    return {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "torch": str(torch.__version__), "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "torch_default_dtype": str(torch.get_default_dtype()),
            "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark}


def environment():
    source_root = Path(__file__).resolve().parent
    project_root = source_root.parents[1]
    try:


        if not (project_root / "pyproject.toml").is_file():
            raise FileNotFoundError("Installed wheel has no source checkout")
        git = ["git", "-C", str(project_root)]
        revision = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(git + ["status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
        diff = subprocess.check_output(git + ["diff", "HEAD", "--", "src", "configs", "pyproject.toml"], stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision, dirty, diff = None, None, b""

    source = hashlib.sha256()
    for path in sorted(source_root.rglob("*.py")):
        source.update(path.relative_to(source_root).as_posix().encode())
        source.update(path.read_bytes())
    return {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "torch": torch.__version__, "git_revision": revision,
            "git_dirty": dirty, "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
            "source_sha256": source.hexdigest(), "runtime_identity": runtime_identity(),
            "cuda_available": torch.cuda.is_available(),
            "mps_available": torch.backends.mps.is_available()}
