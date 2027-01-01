import json
import os

import numpy as np
import pytest
import scipy.io

from eeg_machine.cli import features as features_cli
from eeg_machine.datasets import feature_files
from eeg_machine.datasets import segment as sg
from eeg_machine.features import (bands, basic_segment_statistics, cross_correlate, feature_extractor, fft,
                                  minute, wavelets)


def test_segment_loading(segment_paths):
    segment = sg.Segment(segment_paths[0])
    assert segment.get_sampling_frequency() == 400.0
    assert len(segment.get_channels()) == 16
    assert segment.get_n_samples() == 400 * 120


def test_fft_features(segment_paths):
    segment = sg.Segment(segment_paths[0])
    segment.get_data()[0, 2000:4000] = 0  # A channel that drops out for a window must not stop the extraction
    features = fft.extract_fft_features_for_segment(segment, feature_length_seconds=60, window_size=5)
    assert len(features) == 2
    assert len(features[0]) == len(features[1]) > 0  # No window may be missing from the last frame
    # The extraction must leave the segment alone and not write any files
    assert segment.get_sampling_frequency() == 400.0
    assert not os.listdir()


def test_band_features():
    """A 10 Hz wave belongs to the alpha band, whatever its amplitude, and power line noise is left out."""
    seconds = np.arange(2000) / 400
    wave = np.sin(2 * np.pi * 10 * seconds)
    features = bands.band_features(np.stack([wave, 100 * wave, wave + 5 * np.sin(2 * np.pi * 60 * seconds)]), 400)
    assert list(features[:, :len(bands.BANDS)].argmax(axis=1)) == [2, 2, 2]
    np.testing.assert_allclose(features[0], features[1], atol=1e-9)
    np.testing.assert_allclose(features[0, 2], features[2, 2], atol=0.01)


def test_subtract_channel_average(segment_paths, tmp_path):
    """A signal that all channels have in common doesn't change the features."""
    common = scipy.io.loadmat(segment_paths[0], struct_as_record=False, squeeze_me=True)["interictal_segment_1"]
    common.data = common.data + (1000 * np.sin(np.arange(common.data.shape[1]) / 10)).astype("int16")
    scipy.io.savemat(tmp_path / "common.mat", {"interictal_segment_1": common})

    features = [minute.extract_minute_features_for_segment(sg.load_segment(path, subtract_channel_average=True))
                for path in (segment_paths[0], str(tmp_path / "common.mat"))]
    assert len(features[0]) == 2
    np.testing.assert_allclose(list(features[0].values()), list(features[1].values()), atol=1e-6)


@pytest.mark.parametrize(("feature_type", "shape"), [
    ("signal_descriptors", (2, 344)), ("slow_loud_fast", (2, 64)), ("log_power", (3, 112)), ("whole_clip", (1, 307)),
    ("memory", (2, 240)), ("spikes", (2, 66)), ("lags", (2, 256)), ("coupling", (2, 240))])
def test_frame_features(segment_paths, feature_type, shape):
    """The first channel runs 20 ms ahead of the second one, which the lags have to show."""
    segment = sg.Segment(segment_paths[0])
    segment.get_data()[1] = np.roll(segment.get_data()[0], 8)
    features = np.array(list(features_cli.FRAME_FEATURES[feature_type](segment).values()))
    assert features.shape == shape
    assert np.all(np.isfinite(features))
    if feature_type == "lags":
        n_pairs = 16 * 15 // 2
        assert np.all(np.tanh(features[:, 0]) > 0.95)  # The largest correlation of the first pair
        assert np.all(features[:, n_pairs] > 0.8)  # A positive asymmetry: the first channel of the pair is ahead


def test_wavelet_synchrony(segment_paths):
    features = wavelets.calculate_segment_wavelet_synchrony(sg.Segment(segment_paths[0]),
                                                            feature_length_seconds=60, window_size=5)
    assert len(features) == 2
    assert len(features[0]) == len(features[1]) > 0


def test_cross_correlations(segment_paths):
    """The channel pairs have their maximum at different time lags, and one channel drops out in the second window."""
    segment = sg.Segment(segment_paths[0])
    segment.get_data()[0, 24000:] = 0
    config = {("default", "default"): (-0.05, 0.05, 0.025)}
    features = cross_correlate.calculate_cross_correlations(segment, config, window_length=60)
    feature_extractor.write_features(features, segment_paths[0], None, "features", {},
                                     cross_correlate.csv_naming_function)
    loaded = feature_files.load_correlations(
        "features/Dog_1/Dog_1_interictal_segment_0001_cross_correlation.csv")
    n_pairs = 16 * 15 // 2
    assert loaded.shape == (2, n_pairs)
    assert loaded.notna().sum(axis=1).tolist() == [n_pairs, n_pairs - 15]

    signal = np.random.default_rng(0).normal(size=100)
    [(lag, _)] = cross_correlate.maximum_crosscorrelation(signal[:-3], signal[3:], (-5, 5, 1))
    assert lag == 3
    [(lag, _)] = cross_correlate.maximum_crosscorrelation(signal[3:], signal[:-3], (-5, 5, 1))
    assert lag == -3


@pytest.mark.parametrize(("feature_type", "workers"), [("fft", 1), ("xcorr", 2)])
def test_eeg_features_writes_csvs(subject_dir, tmp_path, monkeypatch, feature_type, workers):
    basic_segment_statistics.calculate_statistics(str(subject_dir), "stats")
    settings = {
        "TRAIN_DATA_PATH": [str(subject_dir)], "STATS_FILES": "stats/*.csv",
        "MATLAB_SEGMENT_FORMAT": True, "LOG_PATH": "logs",
        "LOG_LEVEL": 30, "SAMPLE_SIZE": 5,
        "FEATURE_PATH": "features", "FEATURE_TYPE": feature_type, "WORKERS": workers, "ONLY_MISSING_FILES": False,
        "FEATURE_SETTINGS": {"WINDOW_SIZE": 5.0, "FRAME_LENGTH": 12.0, "RESAMPLE_FREQUENCY": None,
                             "NORMALIZE_SIGNAL": True},
    }
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps(settings))
    monkeypatch.setattr("sys.argv", ["eeg-features", str(settings_path)])

    features_cli.main()

    folder = tmp_path / "features" / feature_type / "Dog_1"
    assert len(list(folder.glob("*segment*.csv"))) == 5
    # The two segments of each class are consecutive parts of one recording
    recordings = [line.split(",")[1] for line in (folder / "recordings.csv").read_text().split()[1:]]
    assert recordings == ["1", "1", "2", "2"]

    # A second run must not touch the file, because eeg-model trains everything again if its date changes
    os.utime(folder / "recordings.csv", (0, 0))
    features_cli.main()
    assert os.path.getmtime(folder / "recordings.csv") == 0


def test_segment_normalization_ignores_loudness(segment_paths, tmp_path):
    loud = scipy.io.loadmat(segment_paths[0], struct_as_record=False, squeeze_me=True)["interictal_segment_1"]
    loud.data = loud.data.astype("int32") * 100
    scipy.io.savemat(tmp_path / "loud.mat", {"interictal_segment_1": loud})

    normal, louder = [sg.load_segment(path, normalize_signal="segment").get_data()
                      for path in (segment_paths[0], str(tmp_path / "loud.mat"))]
    np.testing.assert_allclose(normal, louder)
    assert (np.abs(louder) >= 10).mean() < 0.001  # Hardly anything is clipped
