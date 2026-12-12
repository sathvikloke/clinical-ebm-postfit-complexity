import json

import pytest

from ecg_as.cli import main
from ecg_as.data import make_synthetic_bundle, save_bundle


def test_audit_accepts_unassigned_bundle_and_reports_patient_counts(tmp_path, capsys):
    bundle = make_synthetic_bundle(n_train=16, n_val=12, n_test=12)
    import numpy as np
    bundle.split = np.full(len(bundle.y), "external_unassigned")
    source = save_bundle(bundle, tmp_path / "public.npz")
    output = tmp_path / "audit.json"
    main(["audit-data", "--bundle", str(source), "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["N_records"] == report["N_patients"] == len(bundle.y)
    assert report["N_AS_known_patients"] == report["N_AS_known"]
    assert "subject_id" not in capsys.readouterr().out


def test_bad_bootstrap_rejected_before_loading_or_writing(tmp_path, capsys):
    output = tmp_path / "new_run"
    with pytest.raises(SystemExit) as raised:
        main(["public-pilot", "--bootstrap", "0", "--bundle", str(tmp_path / "absent.npz"),
              "--output", str(output)])
    assert raised.value.code == 2
    assert "--bootstrap" in capsys.readouterr().err
    assert not output.exists()


def test_unavailable_device_rejected_before_artifacts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(SystemExit) as raised:
        main(["compare", "--device", "cuda", "--bundle", str(tmp_path / "absent.npz"),
              "--output", str(tmp_path / "new_run")])
    assert raised.value.code == 2
    assert "CUDA" in capsys.readouterr().err
    assert not (tmp_path / "new_run").exists()
