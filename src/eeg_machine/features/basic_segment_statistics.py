"""Module for getting some basic statistics of segments"""

# Built-in/Generic Imports
import functools
import glob
import os
import os.path
import logging
from collections import defaultdict

# Libs
import numpy as np
import pandas as pd
import scipy.stats

# Own modules
from eeg_machine.datasets import segment as sg

eeg_logger = logging.getLogger(__name__)


def get_filenames(feature_folder, glob_pattern):
    """
    Finds all the files in the given feature folder which matches the glob pattern.
    :param feature_folder: The folder to search for files.
    :param glob_pattern: The glob pattern to use for finding files.
    :return: A list of files matching the glob pattern in the feature folder.
    """
    return glob.glob(os.path.join(feature_folder, glob_pattern))


def median_absolute_deviation(data):
    """
    The median absolute deviation of each column of a DataFrame, scaled so that it's close to the SD for a normal
    distribution. Unlike the SD, a few extreme samples hardly change it.
    """
    return (data - data.median()).abs().median() / scipy.stats.norm.ppf(3 / 4)


def load_and_transform_segments(feature_folder, glob_suffix='*', metrics=None, subtract_channel_average=False):
    """
    Applies each of the functions in *metrics* to each segment in *feature_folder*.

    :param feature_folder: The folder containing the mat signal files to load.
    :param glob_suffix: A glob pattern which is appended to the class name to select files.
    :param metrics: A dictionary mapping a metric name to a function. Each function takes the segment DataFrame and
                    returns the per-channel statistic, for example
                    metrics={'median absolute deviation': median_absolute_deviation}.
    :param subtract_channel_average: If True, the average of all channels is subtracted from each channel first.
    :return: A DataFrame with the segment statistics. The DataFrame has a multi-level index, where the top level is
             given by the metric name (for example 'mad'). The second level is the
             class of the segment ('interictal', 'preictal' or 'test') and the final level is the segment name. The
             columns of the DataFrame correspond to the metric for the channels of the signal.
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
    Returns a metrics dictionary with the default metrics.
    :param subset: If given as a list of strings, only those metrics whose key matches elements in this list will be
                   returned.
    :return: A dictionary of identifier to metric functions as used by load_and_transform_segments.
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
    Calculates summary statistics for the segments in the given feature folder.
    :param feature_folder: The folder holding the matlab segments.
    :param metrics: An optional dictionary of identifier to function mappings which are used to calculate the
                    statistics.
    :param subset: A subset of the default metrics to use.
    :param glob_suffix: The suffix to use for matching segment files.
    :param subtract_channel_average: See load_and_transform_segments.
    :return: A DataFrame with the segment statistics. The DataFrame has a multi-level index, where the top level is
             given by the metric name (for example 'mad'). The second level is the
             class of the segment ('interictal', 'preictal' or 'test') and the final level is the segment name. The
             columns of the DataFrame correspond to the metric for the channels of the signal.
    """

    if metrics is None:
        metrics = get_default_metrics(subset=subset)

    return load_and_transform_segments(
        feature_folder, metrics=metrics, glob_suffix=glob_suffix, subtract_channel_average=subtract_channel_average
    )


def calculate_statistics(feature_folder, csv_directory, glob_suffix='*', subset=None, subtract_channel_average=False):
    """
    Calculates statistics for segments in the given feature folder and saves them to a CSV file in the given csv
    directory.
    :param feature_folder: The folder to load segment files from.
    :param csv_directory: The directory to save the statistics csv file to.
    :param glob_suffix: A suffix to use for globbing files.
    :param subset: A subset of the default metrics to use.
    :param subtract_channel_average: See load_and_transform_segments.
    :return: None. The statistics are saved to a CSV file in *csv_directory* with the same name as the subject name
             derived from feature_folder.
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
    """
    Reads a statistics CSV file as a data frame.
    :param stat_path: The file to read.
    :return: A DataFrame with the given metric.
    """
    stats_df = pd.read_csv(stat_path, sep='\t', index_col=['metric', 'class', 'segment'])
    return stats_df.sort_values('metric')
