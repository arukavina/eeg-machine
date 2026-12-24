"""Shared fixtures: synthetic segments in the Kaggle .mat format, so the tests need no real data."""
import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest
import scipy.io

N_CHANNELS = 16
SAMPLING_FREQUENCY = 400.0
DURATION_SECONDS = 120


def write_segment(path, segment_type, sequence, rng):
    """Write one segment file with the same struct layout as the Kaggle data."""
    data = (rng.standard_normal((N_CHANNELS, int(SAMPLING_FREQUENCY * DURATION_SECONDS))) * 10).astype("int16")
    struct = {
        "data": data,
        "data_length_sec": DURATION_SECONDS,
        "sampling_frequency": SAMPLING_FREQUENCY,
        "channels": np.array([f"NVC1202_32_002_Ecog_c{c:03d}" for c in range(N_CHANNELS)], dtype=object),
        "sequence": sequence,
    }
    scipy.io.savemat(path, {f"{segment_type}_segment_{sequence}": struct})
    return path


@pytest.fixture(scope="session")
def subject_dir(tmp_path_factory):
    """A ``Dog_1`` folder with two interictal, two preictal and one test segment."""
    folder = tmp_path_factory.mktemp("data") / "Dog_1"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for segment_type in ("interictal", "preictal", "test"):
        for sequence in (1, 2) if segment_type != "test" else (1,):
            write_segment(folder / f"Dog_1_{segment_type}_segment_{sequence:04d}.mat", segment_type, sequence, rng)
    return folder


@pytest.fixture(scope="session")
def segment_paths(subject_dir):
    return sorted(str(p) for p in subject_dir.glob("*.mat"))


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    """Some code writes logs and plots to the current directory; keep that out of the repo."""
    monkeypatch.chdir(tmp_path)
