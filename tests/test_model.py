import csv

import numpy as np
import pytest

from eeg_machine.cli import model as model_cli


@pytest.mark.parametrize("method", ["logistic", "xgboost"])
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
                                     "--method", method,
                                     "--submission-file", "submission.csv"])
    model_cli.main()

    with open("submission.csv") as fp:
        scores = [float(row["preictal"]) for row in csv.DictReader(fp)]
    assert len(scores) == 6
    assert max(scores[:3]) < min(scores[3:])
