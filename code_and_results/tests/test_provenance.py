import subprocess
from pathlib import Path

from ecg_as.provenance import environment, runtime_identity


def test_environment_uses_package_repository_not_callers_cwd(tmp_path, monkeypatch):
    own_root = Path(__file__).parents[1]
    own_head = subprocess.check_output(["git", "-C", str(own_root), "rev-parse", "HEAD"], text=True).strip()
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    subprocess.run(["git", "init", "-q", str(foreign)], check=True)
    subprocess.run(["git", "-C", str(foreign), "-c", "user.name=Audit fixture", "-c",
                    "user.email=audit@example.invalid", "commit", "--allow-empty", "--no-gpg-sign",
                    "-qm", "unrelated source"], check=True)
    foreign_head = subprocess.check_output(["git", "-C", str(foreign), "rev-parse", "HEAD"], text=True).strip()
    assert own_head != foreign_head
    original = environment()
    monkeypatch.chdir(foreign)
    observed = environment()
    assert observed["git_revision"] == own_head
    assert observed["source_sha256"] == original["source_sha256"]


def test_runtime_identity_records_scientific_and_numeric_dependencies(monkeypatch):
    before = runtime_identity()
    assert {"python", "numpy", "torch", "scipy", "sklearn", "platform",
            "torch_num_threads", "torch_float32_matmul_precision"} <= set(before)
    import scipy
    monkeypatch.setattr(scipy, "__version__", "audit-different-runtime")
    assert runtime_identity() != before
