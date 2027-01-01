import numpy as np
import pandas as pd
import pytest

from eeg_machine.classification import submissions
from eeg_machine.datasets import dataset, feature_files
from eeg_machine.features import fft


def test_recordings_are_never_split():
    # Recordings of 6 segments, except for an incomplete preictal one, and with 2 frames per segment
    recordings = ["r1"] * 6 + ["r2"] * 6 + ["r3"] * 6 + ["r4"] * 6 + ["r5"] * 3 + ["r6"] * 6
    index = [(f"s{segment}", frame, r) for segment, r in enumerate(recordings) for frame in range(2)]
    data = pd.DataFrame({"Preictal": [int(r > "r3") for _, _, r in index]},
                        index=pd.MultiIndex.from_tuples(index, names=["segment", "frame", "recording"]))

    splits = [(data.iloc[a], data.iloc[b]) for a, b in dataset.RecordingCrossValidator(data, n_splits=10)]
    assert len(splits) == 3  # Not 10, there are only 3 recordings of each class
    for training, test in splits:
        assert len(training) + len(test) == len(data)
        assert not set(training.index.get_level_values("recording")) & set(test.index.get_level_values("recording"))
        assert set(training["Preictal"]) == set(test["Preictal"]) == {0, 1}


def test_average_windows_keeps_wavelet_bands_apart(tmp_path):
    # One frame with 7 bands, 12 windows and 3 channel pairs. Every value is the number of its band
    values = np.repeat(np.arange(7), 12 * 3)
    path = tmp_path / "Dog_1_test_segment_0001_wavelet.csv"
    np.savetxt(path, [values], delimiter=",")

    features = feature_files.load_windows(str(path), average_windows=True)
    assert features.values.tolist() == [np.repeat(np.arange(7), 3).tolist()]


def test_relative_spectrum_ignores_amplitude():
    # 2 frames of 2 windows, each with 6 correlations and eigenvalues for 2 channels and then 47 bands per channel
    features = pd.DataFrame(np.random.default_rng(0).normal(size=(2, 2 * (6 + 2 * 47))))
    louder = features.copy()
    louder.iloc[:, 6:6 + 47] += 2  # The first channel of the first window, 100 times louder

    relative = fft.relative_spectrum(features, windows=2)
    np.testing.assert_allclose(fft.relative_spectrum(louder, windows=2), relative)
    np.testing.assert_allclose(relative.iloc[:, :6], features.iloc[:, :6])


def test_match_share_keeps_the_order():
    first, second, third = scores = submissions.match_share([0.9, 0.5, 0.7], 0.1)
    assert np.mean(scores) == pytest.approx(0.1)
    assert second < third < first


def test_average_ranks_keeps_the_values():
    scores = [0.1, 0.2, 0.3, 0.8]
    assert submissions.average_ranks(scores, [2, 4, 1, 3]).tolist() == pytest.approx([0.1, 0.3, 0.2, 0.8])
    assert submissions.average_ranks(scores, [4, 3, 2, 1]).tolist() == pytest.approx([0.25] * 4)  # All ranks are tied


def test_average_scores_keeps_the_mean_of_each_subject():
    first, second = {"Dog_1_a": 0.8, "Dog_1_b": 0.2, "Dog_2_a": 0.3}, {"Dog_1_a": 0.4, "Dog_1_b": 0.2, "Dog_2_a": 0.1}
    scores = submissions.average_scores([first, second])
    assert (scores["Dog_1_a"] + scores["Dog_1_b"]) / 2 == pytest.approx(0.4)
    assert scores["Dog_1_a"] > scores["Dog_1_b"]
    assert scores["Dog_2_a"] == pytest.approx(0.2)
