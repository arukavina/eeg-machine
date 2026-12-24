import numpy as np
import pandas as pd
import pytest

from eeg_machine.datasets import segment as sg
from eeg_machine.features import basic_segment_statistics as bss


def test_default_metrics_cover_every_segment(subject_dir):
    metrics = bss.get_default_metrics()
    df = bss.load_and_transform_segments(str(subject_dir), metrics=metrics)
    assert set(df.index.get_level_values("metric")) == set(metrics)


def test_mean_absolute_deviation_matches_old_pandas_definition(segment_paths):
    frame = sg.DFSegment.from_mat_file(segment_paths[0]).dataframe
    expected = (frame - frame.mean()).abs().mean()
    np.testing.assert_allclose(bss.get_default_metrics()["mean absolute deviation"](frame), expected)


@pytest.fixture
def stats_frame():
    rng = np.random.default_rng(1)
    columns = pd.MultiIndex.from_product([[f"c{c}" for c in range(4)], ["median", "mean"]])
    return pd.DataFrame(np.abs(rng.standard_normal((3, 8))) + 1, columns=columns)


@pytest.mark.parametrize("aggregator", sorted(bss.AGGREGATORS))
def test_subject_metric_shape(stats_frame, aggregator):
    assert bss.get_subject_metric(stats_frame, "median", aggregator=aggregator, use_cache=False).shape == (4, 1)


@pytest.mark.parametrize("aggregator", ["__import__('os')", "to_pickle", ""])
def test_subject_metric_rejects_unknown_aggregator(stats_frame, aggregator):
    with pytest.raises(ValueError):
        bss.get_subject_metric(stats_frame, "median", aggregator=aggregator, use_cache=False)
