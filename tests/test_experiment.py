import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from eeg_machine.classification import experiment, models, network, validation
from eeg_machine.cli import model as model_cli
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
    """Runs a config on fft features where the correlations of the preictal clips are higher."""
    rng = np.random.default_rng(0)
    for subject in ("Dog_1", "Dog_2"):
        folder = tmp_path / "output" / "features" / "fft" / subject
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
                np.savetxt(folder / f"{names[-1]}_fft.csv", features.reshape(5, -1), delimiter=",")
        pd.DataFrame({"segment": [f"{name}.mat" for name in names[:20]],
                      "recording": np.repeat(range(1, 11), 2)}).to_csv(folder / "recordings.csv", index=False)

    config = {"features": {"Dog": ["fft"]}, "relative_spectrum": True,
              "model": {"type": "svm", "C": 10, "gamma": 0.3, "group_weights": {"spectra": 0.5}, "time_ratio": 4},
              "validation": {"splits": ["forward", "recording"], "cuts": ["half"], "seeds": 1},
              "variants": {"only spectra": {"model": {"group_weights": {"signal": 0, "spectracorr": 0}}}},
              "submission": {"scale": "match", "file": "test_submission.csv"}}
    Path("test.json").write_text(json.dumps(config))
    monkeypatch.setattr("sys.argv", ["eeg-model", "test.json", "--subjects", "Dog_1,Dog_2", "--processes", "2"])
    model_cli.main()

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
    again = experiment.run(config, "again", ["Dog_1", "Dog_2"])
    assert not experiment.check(config, *again)  # There is no reference yet
    experiment.record("test.json", *again)
    config = json.loads(Path("test.json").read_text())
    assert config["expected"]["auc"]["base"] == {"forward": 1, "recording": 1}
    assert experiment.check(config, *again)
    assert set(Path("output/replication/parts").rglob("*.csv")) == parts

    # The average of a config with itself, with a learned slope and offset and its own ranks, keeps the order of the scores
    Path("average.json").write_text(json.dumps({
        "members": {"one": "test", "two": {"config": "test", "scale": "median"}},
        "validation": {"splits": ["forward"], "cuts": ["half"], "seeds": 1, "class_shares": "unknown"},
        "variants": {"without the offset": {"submission": {"offset": None}}},
        "submission": {"scale": "none", "offset": "test", "rank_with": {"Dog_1": "test"}, "file": "test_submission.csv"},
        "expected": {"auc": {"base": {"forward": 1}, "without the offset": {"forward": 1}}}}))
    config["submission"]["slope"] = "between"
    Path("test.json").write_text(json.dumps(config))
    average = experiment.load_config("average.json")
    assert experiment.check(average, *experiment.run(average, "average", ["Dog_1", "Dog_2"]))
    [gain] = pd.read_csv("output/replication/average/gains_unknown_shares.csv").to_dict("records")
    assert gain["auc"] == 1 and gain["gain"] == gain["within"] == 0

    config["model"]["group_weights"] = {"signal": 0, "spectracorr": 0}
    assert not experiment.check(config, *experiment.run(config, "changed", ["Dog_1", "Dog_2"]))


def test_variants():
    svm = {"type": "svm", "C": 1, "gamma": 1, "group_weights": {"spectra": 0.5}}
    variants = experiment.list_variants({
        "features": {"Dog": ["fft"], "Patient": ["bands"]}, "model": svm,
        "grid": {"C": [1, 10], "group_weights": {"spectra": [2]}},
        "variants": {"patients": {"features": {"Patient": ["fft"]}},
                     "logistic": {"model": {"type": "logistic", "alpha": 1}},
                     "by species": {"model": {"Dog": svm, "Patient": {"type": "logistic", "alpha": 1}}}}})
    assert list(variants) == ["base", "C 1, spectra 2", "C 10, spectra 2", "patients", "logistic", "by species"]
    assert variants["C 10, spectra 2"]["model"] == {**svm, "C": 10, "group_weights": {"spectra": 2}}
    assert variants["patients"]["features"] == {"Dog": ["fft"], "Patient": ["fft"]}
    assert variants["logistic"]["model"] == {"type": "logistic", "alpha": 1}
    _, settings = experiment.subject_settings(variants["by species"], "Patient_1", None)
    assert settings["model"]["type"] == "logistic"


@pytest.mark.parametrize("model", [
    {"type": "logistic", "alpha": 0.01, "time_ratio": 4}, {"type": "knn", "neighbors": 5},
    {"type": "elastic_net", "time_ratio": 4},
    {"type": "kmeans_svm", "clusters": 4, "C": 10, "gamma": 0.3},
    {"type": "network", "layers": [16, 16], "epochs": 30, "starts": 2, "whiten": ["a"], "neighbors": True},
    {"type": "best_features", "n": 3, "model": {
        "type": "random_halves", "model": {"type": "average", "of": "probabilities", "members": [{"type": "xgboost"}]}}}])
def test_models(model):
    """Every model finds two shifted features among noise, in clips it wasn't trained on."""
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 40)
    X = rng.normal(size=(80, 5, 6)) + y[:, None, None] * np.array([1.5, 0, 0, 1.5, 0, 0])
    X, X_new = X[:40].reshape(200, 6).astype("float32"), X[40:].reshape(200, 6).astype("float32")
    recordings = np.repeat([f"recording_{i // 4}" for i in range(40)], 5)
    training = models.Training(X, np.repeat(y[:40], 5), None, recordings, np.repeat(["a", "b"], 3), frames=5)
    scores = models.fit(training, model)(X_new).reshape(40, 5).mean(axis=1)
    assert roc_auc_score(y[40:], scores) > 0.95


def test_network_gradients():
    """The gradients agree with finite differences."""
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(20, 7)), (rng.random((20, 1)) < 0.4).astype(float)
    sizes = (7, 6, 5, 4, 1)
    weights = [rng.normal(size=shape) for n_in, n_out in zip(sizes, sizes[1:]) for shape in ((n_in, n_out), n_out)]
    masks = [(rng.random((20, n)) < 0.5) * 2.0 for n in sizes[1:-1]]
    for array, gradient in zip(weights, network.loss_and_gradients(weights, X, y, masks)[1]):
        for i in np.ndindex(array.shape):
            losses = []
            for step in (1e-6, -2e-6):
                array[i] += step
                losses.append(network.loss_and_gradients(weights, X, y, masks)[0])
            array[i] += 1e-6
            assert (losses[0] - losses[1]) / 2e-6 == pytest.approx(gradient[i], abs=1e-6)
