import csv

import numpy as np
import pandas as pd
import pytest

from eeg_machine.classification import classification_pipeline, submissions
from eeg_machine.cli import model as model_cli
from eeg_machine.datasets import dataset, features_combined, wavelet_classification
from eeg_machine.features import hills


def test_recordings_are_never_split():
    # Recordings of 6 segments, except for an incomplete preictal one, and with 2 frames per segment
    recordings = ["r1"] * 6 + ["r2"] * 6 + ["r3"] * 6 + ["r4"] * 6 + ["r5"] * 3 + ["r6"] * 6
    index = [(f"s{segment}", frame, r) for segment, r in enumerate(recordings) for frame in range(2)]
    data = pd.DataFrame({"Preictal": [int(r > "r3") for _, _, r in index]},
                        index=pd.MultiIndex.from_tuples(index, names=["segment", "frame", "recording"]))

    splits = [(data.iloc[a], data.iloc[b]) for a, b in dataset.RecordingCrossValidator(data, n_splits=10)]
    assert len(splits) == 3  # Not 10, there are only 3 recordings of each class
    for training, test in [*splits, dataset.split_dataset(data)]:
        assert len(training) + len(test) == len(data)
        assert not set(training.index.get_level_values("recording")) & set(test.index.get_level_values("recording"))
        assert set(training["Preictal"]) == set(test["Preictal"]) == {0, 1}


def test_average_windows_keeps_wavelet_bands_apart(tmp_path):
    # One frame with 7 bands, 12 windows and 3 channel pairs. Every value is the number of its band
    values = np.repeat(np.arange(7), 12 * 3)
    path = tmp_path / "Dog_1_test_segment_0001_wavelet.csv"
    np.savetxt(path, [values], delimiter=",")

    features = wavelet_classification.load_csv(str(path), average_windows=True)
    assert features.values.tolist() == [np.repeat(np.arange(7), 3).tolist()]


def test_relative_spectrum_ignores_amplitude():
    # 2 frames of 2 windows, each with 6 correlations and eigenvalues for 2 channels and then 47 bands per channel
    features = pd.DataFrame(np.random.default_rng(0).normal(size=(2, 2 * (6 + 2 * 47))))
    louder = features.copy()
    louder.iloc[:, 6:6 + 47] += 2  # The first channel of the first window, 100 times louder

    relative = hills.relative_spectrum(features, windows=2)
    np.testing.assert_allclose(hills.relative_spectrum(louder, windows=2), relative)
    np.testing.assert_allclose(relative.iloc[:, :6], features.iloc[:, :6])


def test_relative_spectrum_in_combined_features(tmp_path):
    """Next to other features, only the hills columns change."""
    values = np.random.default_rng(0).normal(size=(2, 12 * (6 + 2 * 47)))
    paths = [str(tmp_path / f"Dog_1_test_segment_0001_{kind}.csv") for kind in ("bands", "hills")]
    for path in paths:
        np.savetxt(path, values, delimiter=",")
    data = features_combined.load(paths, average_windows=True).assign(Preictal=1)

    relative = classification_pipeline.make_spectrum_relative(data, windows=1)
    assert list(relative.columns) == list(data.columns)
    pd.testing.assert_frame_equal(relative.iloc[:, :100], data.iloc[:, :100])
    np.testing.assert_allclose(relative.iloc[:, 100:200], hills.relative_spectrum(data.iloc[:, 100:200]))


def test_match_share_keeps_the_order():
    scores = submissions.match_share({"a": 0.9, "b": 0.5, "c": 0.7}, 0.1)
    assert np.mean(list(scores.values())) == pytest.approx(0.1)
    assert scores["b"] < scores["c"] < scores["a"]


def test_average_scores_keeps_the_mean_of_each_subject():
    first, second = {"Dog_1_a": 0.8, "Dog_1_b": 0.2, "Dog_2_a": 0.3}, {"Dog_1_a": 0.4, "Dog_1_b": 0.2, "Dog_2_a": 0.1}
    scores = submissions.average_scores([first, second])
    assert (scores["Dog_1_a"] + scores["Dog_1_b"]) / 2 == pytest.approx(0.4)
    assert scores["Dog_1_a"] > scores["Dog_1_b"]
    assert scores["Dog_2_a"] == pytest.approx(0.2)


@pytest.mark.parametrize("method", ["logistic", "xgboost", "bagged-ridge", "ensemble --average-windows"])
def test_eeg_model_scores_preictal_segments_higher(tmp_path, monkeypatch, method):
    """
    Runs eeg-model end to end on feature files where the preictal segments have a higher mean. The first segment of each
    type has missing values, as when a channel is dead.
    """
    subject = tmp_path / "features" / "Dog_1"
    subject.mkdir(parents=True)
    rng = np.random.default_rng(0)

    # Test segments 1-3 look interictal and 4-6 look preictal
    means = {"interictal": [0] * 12, "preictal": [2] * 6, "test": [0] * 3 + [2] * 3}
    for segment_type, segment_means in means.items():
        for i, mean in enumerate(segment_means, start=1):
            # 5 frames with 12 windows of 3 features each
            features = rng.normal(mean, 1, size=(5, 12 * 3))
            if i == 1:
                features[0, 0] = np.nan  # Missing in one frame
                features[:, 1] = np.nan  # Missing in the whole segment
            np.savetxt(subject / f"Dog_1_{segment_type}_segment_{i:04d}_hills.csv", features, delimiter=",")

    monkeypatch.setattr("sys.argv", ["eeg-model", "features", "-t", "hills", "--processes", "1",
                                     "--method", *method.split(),
                                     "--submission-file", "submission.csv"])
    model_cli.main()

    with open("submission.csv") as fp:
        scores = [float(row["preictal"]) for row in csv.DictReader(fp)]
    assert len(scores) == 6
    assert max(scores[:3]) < min(scores[3:])
