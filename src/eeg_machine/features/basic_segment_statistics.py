"""Statistics of each channel of the segments, for eeg-stats and for normalizing the signal."""

import functools
import glob
import os
import os.path
import logging
from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.stats

from eeg_machine.datasets import segment as sg

eeg_logger = logging.getLogger(__name__)


def get_filenames(feature_folder, glob_pattern):
    return glob.glob(os.path.join(feature_folder, glob_pattern))


def median_absolute_deviation(data):
    """
    The median absolute deviation of each column of a DataFrame, scaled so that it's close to the SD for a normal
    distribution. Unlike the SD, a few extreme samples hardly change it.
    """
    return (data - data.median()).abs().median() / scipy.stats.norm.ppf(3 / 4)


def load_and_transform_segments(feature_folder, glob_suffix='*', metrics=None, subtract_channel_average=False):
    """
    Calculates statistics of each segment in a folder.
    :param glob_suffix: Only use the files that have this pattern after the name of the class.
    :param metrics: A dictionary from the name of a metric to a function. It gets the DataFrame of a segment and returns
                    one value per channel.
    :param subtract_channel_average: Subtract the average of all channels from each channel first.
    :return: A DataFrame with one column per channel and the index levels metric, class and segment.
    """

    class_results = defaultdict(list)

    eeg_logger.info("Folder: {}, Glob Suffix: {}".format(feature_folder, glob_suffix))
    for segment_class in ['preictal', 'interictal', 'test']:
        glob_pattern = "*{}*{}*".format(segment_class, glob_suffix)
        files = get_filenames(feature_folder, glob_pattern)
        transformed = defaultdict(dict)

        eeg_logger.info("Glob Pattern {} | Total: {}".format(glob_pattern, len(files)))

        for f in sorted(files):
            eeg_logger.debug("Processing {}".format(f))
            basename = os.path.basename(f)
            seg = sg.load_segment(f, matlab_segment_format=False, subtract_channel_average=subtract_channel_average)
            for name, metric in metrics.items():
                transformed[name][basename] = metric(seg.dataframe)

        for metric_name, results in transformed.items():
            segment_names, segment_series = zip(*results.items())
            index = pd.MultiIndex.from_product([[segment_class], list(segment_names)])
            method_frame = pd.DataFrame(list(segment_series), index=index)
            class_results[metric_name].append(method_frame)

    return pd.concat(
        [pd.concat(frames) for method, frames in class_results.items()],
        keys=class_results.keys(),
        names=['metric', 'class', 'segment'],
    )


def get_default_metrics(subset=None):
    """
    :param subset: The names of the metrics to use, by default all of them.
    :return: The metrics for load_and_transform_segments.
    """
    metrics = {'max': lambda df: df.max(),
               'min': lambda df: df.min(),
               'median': lambda df: df.median(),
               'mad': median_absolute_deviation,
               'mean': lambda df: df.mean(),
               # DataFrame.mad() was removed in pandas 2.0; this is its definition
               'mean absolute deviation': lambda df: (df - df.mean()).abs().mean(),
               'std': lambda df: df.std(),
               'sem': lambda df: df.sem(),
               'skew': lambda df: df.skew(),
               'kurtosis': lambda df: df.kurtosis(),
               'absolute median': lambda df: df.abs().median(),
               'absolute mean': lambda df: df.abs().mean(),
               'absolute max': lambda df: df.abs().max()}
    if subset is not None:
        metrics = {metric: expr for metric, expr in metrics.items() if metric in subset}
    return metrics


def process_subject(feature_folder,
                    metrics=None,
                    subset=None,
                    glob_suffix='*',
                    subtract_channel_average=False):
    """
    The same as load_and_transform_segments, with the default metrics.
    :param subset: The names of the default metrics to use.
    """

    if metrics is None:
        metrics = get_default_metrics(subset=subset)

    return load_and_transform_segments(
        feature_folder, metrics=metrics, glob_suffix=glob_suffix, subtract_channel_average=subtract_channel_average
    )


def calculate_statistics(feature_folder, csv_directory, glob_suffix='*', subset=None, subtract_channel_average=False):
    """
    Writes the statistics of a folder to a csv file, named after the subject.
    :param subset: See get_default_metrics.
    :param subtract_channel_average: See load_and_transform_segments.
    """
    # This makes sure the path has a trailing '/', so that os.path.dirname will give the whole path
    slashed_path = os.path.join(feature_folder, '')
    dirs = sorted(glob.glob(slashed_path))

    for d in dirs:
        _, subject_folder_name = os.path.split(os.path.dirname(d))
        filename = "{}_segments_statistics.csv".format(subject_folder_name)

        os.makedirs(csv_directory, exist_ok=True)

        csv_path = os.path.join(csv_directory, filename)
        class_results = process_subject(feature_folder=d, glob_suffix=glob_suffix, subset=subset,
                                        subtract_channel_average=subtract_channel_average)
        eeg_logger.info("Writing statistics file {} to disk".format(csv_path))
        class_results.to_csv(csv_path, sep='\t', float_format='%11.8f')


@functools.lru_cache(maxsize=None)
def read_stats(stat_file):
    """
    Reads a statistics file of eeg-stats. It's kept in memory, because every segment of a subject needs it.
    :return: A DataFrame with one row per segment. The columns are pairs (channel, metric).
    """
    return read_stats_csv(stat_file).reset_index().drop('class', axis=1).pivot(index='segment', columns='metric')


AGGREGATORS = frozenset({'median', 'mean', 'min', 'max', 'std', 'sum'})


def get_subject_metric(stats_df, metric_name, aggregator='median'):
    """
    Combines a metric of all segments into one value per channel.
    :param stats_df: See read_stats.
    :param aggregator: One of AGGREGATORS.
    :return: An array of the shape (n_channels, 1).
    """
    if aggregator not in AGGREGATORS:
        raise ValueError(f"Unknown aggregator {aggregator!r}, expected one of {sorted(AGGREGATORS)}")
    segment_metrics = stats_df.loc[:, (slice(None), metric_name)]  # slice(None) stands for every channel
    return getattr(segment_metrics, aggregator)().to_numpy()[:, np.newaxis]


def read_stats_csv(stat_path):
    stats_df = pd.read_csv(stat_path, sep='\t', index_col=['metric', 'class', 'segment'])
    return stats_df.sort_values('metric')
