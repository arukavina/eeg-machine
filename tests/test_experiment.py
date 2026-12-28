import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eeg_machine.classification import experiment, validation
from eeg_machine.cli import experiment as experiment_cli
from eeg_machine.datasets import matrix


@pytest.mark.parametrize("cut", ["half", "two thirds"])
def test_time_splits_keep_recordings_together(cut):
    # 10 interictal and 6 preictal recordings of 2 clips. The names aren't in the order of their numbers
    recordings = np.repeat([f"recording_{number}" for number in range(1, 17)], 2)
    y = np.repeat([0] * 10 + [1] * 6, 2)
    clips = np.array([f"clip_{i}" for i in range(len(y))])
    data = matrix.Matrix(X=None, clips=clips, y=y, recordings=recordings, X_test=None, test_clips=None, groups=None,
                         frames=10)

    n_held_out = {"half": 3, "two thirds": 2}[cut]
    expected = {"forward": range(17 - n_held_out, 17), "first": range(11, 11 + n_held_out)}
    for kind in ("random", "forward", "first"):
        for seed in range(3):
            [(training, held_out)] = validation.split_clips(data, "Dog_1", kind, cut, seed)
            assert sorted([*training, *held_out]) == list(range(len(y)))
            assert not set(recordings[training]) & set(recordings[held_out])
            preictal = set(recordings[held_out][y[held_out] == 1])
            assert len(preictal) == n_held_out
            if kind in expected:
                assert preictal == {f"recording_{number}" for number in expected[kind]}


def test_experiment_from_config(tmp_path, monkeypatch):
    """Runs a config on hills features where the correlations of the preictal clips are higher."""
    rng = np.random.default_rng(0)
    for subject in ("Dog_1", "Dog_2"):
        folder = tmp_path / "output" / "features" / "hills" / subject
        folder.mkdir(parents=True)
        # Recordings of 2 clips. Test clips 1-3 look interictal and 4-6 look preictal
        names = []
        for clip_type, means in {"interictal": [0] * 12, "preictal": [2] * 8, "test": [0] * 3 + [2] * 3}.items():
            for i, mean in enumerate(means, start=1):
                # 5 frames with 12 windows, each with 6 correlations and eigenvalues for 2 channels and then the spectra
                features = rng.normal(0, 1, size=(5, 12, 6 + 2 * 47))
                features[:, :, :6] += mean
                features[0, :, 0] = np.nan if i == 1 else features[0, :, 0]
                names.append(f"{subject}_{clip_type}_segment_{i:04d}")
                np.savetxt(folder / f"{names[-1]}_hills.csv", features.reshape(5, -1), delimiter=",")
        pd.DataFrame({"segment": [f"{name}.mat" for name in names[:20]],
                      "recording": np.repeat(range(1, 11), 2)}).to_csv(folder / "recordings.csv", index=False)

    config = {"features": {"Dog": ["hills"]}, "relative_spectrum": True,
              "model": {"type": "svm", "C": 10, "gamma": 0.3, "group_weights": {"spectra": 0.5}, "time_ratio": 4},
              "validation": {"splits": ["forward", "recording"], "cuts": ["half"], "seeds": 1},
              "variants": {"only spectra": {"model": {"group_weights": {"signal": 0, "spectracorr": 0}}}},
              "submission": {"scale": "match", "file": "uploaded.csv"}}
    Path("test.json").write_text(json.dumps(config))
    monkeypatch.setattr("sys.argv", ["eeg-experiment", "test.json", "--subjects", "Dog_1,Dog_2", "--processes", "2"])
    experiment_cli.main()

    results = Path("output/replication/test_Dog_1_Dog_2")
    submission = pd.read_csv(results / "submission.csv")
    preictal = submission["clip"].str[-8:-4].astype(int) > 3
    assert len(submission) == 12
    assert submission["preictal"][~preictal].max() < submission["preictal"][preictal].min()
    gains = pd.read_csv(results / "gains.csv")
    assert (gains["gain"] < 0).all()  # The spectra are noise

    # Another run only trains what changed, and the check notices it
    parts = set(Path("output/replication/parts").rglob("*.csv"))
    assert len(parts) == 2 * (2 * 2 + 1)
    Path("output/submissions").mkdir()
    submission.to_csv("output/submissions/uploaded.csv", index=False)
    config["expected"] = {"auc": {"base": {"forward": 1, "recording": 1}}}
    assert experiment.check(config, *experiment.run(config, "again", ["Dog_1", "Dog_2"]))
    assert set(Path("output/replication/parts").rglob("*.csv")) == parts
    config["model"]["group_weights"] = {"signal": 0, "spectracorr": 0}
    assert not experiment.check(config, *experiment.run(config, "changed", ["Dog_1", "Dog_2"]))
