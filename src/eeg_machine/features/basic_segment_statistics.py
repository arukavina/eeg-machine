"""Module for getting and plotting some basic statistics of segments"""

# Built-in/Generic Imports
import glob
import math
import os
import os.path
import random
import logging
from collections import defaultdict

# Libs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats

# Own modules
from eeg_machine.datasets import segment as sg

try:
    plt.style.use('ggplot')
except AttributeError:
    pass

eeg_logger = logging.getLogger(__name__)


def get_filenames(feature_folder, glob_pattern, sample_size=None):
    """
    Finds all the files in the given feature folder which matches the glob pattern.
    :param feature_folder: The folder to search for files.
    :param glob_pattern: The glob pattern to use for finding files.
    :param sample_size: If given, restrict the number of files loaded to a sample of this size.
    :return: A list of files matching the glob pattern in the feature folder.
    """
    files = glob.glob(os.path.join(feature_folder, glob_pattern))
    if sample_size is not None and sample_size < len(files):
        files = random.sample(files, sample_size)
    return files


def load_segments(feature_folder, glob_pattern='*.mat', sample_size=None):
    """
    Loads segments from the given folder.

    :param feature_folder: The folder to search in.
    :param glob_pattern: The glob pattern to match files by.
    :param sample_size: If given, a sample of all possible files will be taken.
    :return: A DataFrame where all the given segments have been concatenated.
    """
    files = get_filenames(feature_folder, glob_pattern, sample_size)
    return sg.DFSegment.from_mat_files(files)


def median_absolute_deviation(data, subject_median=None, axis=0):
    """
    Returns the median absolute deviation (MAD) for the given data. It's a robust estimate of the standard deviation.
    :param data: A DataFrame holding the data to calculate the MAD from.
    :param subject_median: If given, these will be used as the medians which the deviation is calculated from. If None
                           The median of the given data is used.
    :param axis: The axis to calculate over.
    :return: A Series object with the median absolute deviations over the given *axis* for the *data*.
    """
    # The scaling factor for estimating the standard deviation from the MAD
    c = scipy.stats.norm.ppf(3 / 4)
    if isinstance(data, pd.DataFrame):
        if subject_median is None:
            subject_median = data.median(axis=axis)
        median_residuals = data - subject_median
        mad = median_residuals.abs().median(axis=axis)
    else:
        if subject_median is None:
            subject_median = np.median(data, axis=axis)
        median_residuals = data - subject_median[:, np.newaxis]  # deviation between median and data
        mad = np.median(np.abs(median_residuals), axis=axis)
    return mad / c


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


def read_stats(stat_file, metrics=None, use_cache=True):
    """
    Reads a previously created statistics CSV file into a DataFrame.
    :param stat_file: The statistics file to load.
    :param metrics: The metrics to read.
    :param use_cache: If True, the metrics will be cached by the function, which speeds up the reading of the same
                      statistics file serially.
    :return: A DataFrame with the statistics from stat_file.
    """
    if metrics is not None:
        # We convert the metrics to a sorted tuple, so that it's hashable
        metrics = tuple(sorted(metrics))
    cache = read_stats.cache
    if use_cache and stat_file in cache and metrics in cache[stat_file]:
        return cache[stat_file][metrics]
    stats_df = read_stats_csv(stat_file)
    if metrics is not None:
        stats_df = stats_df.loc[list(metrics)]
    reshaped = stats_df.reset_index().drop('class', axis=1).pivot(index='segment', columns='metric')
    read_stats.cache[stat_file][metrics] = reshaped
    return reshaped


read_stats.cache = defaultdict(dict)


def read_folder(stats_folder, metrics=None):
    """
    Reads all segment statistics files from the given folder and returns the statistics as a single DataFrame.
    :param stats_folder: The folder to read statistics files from.
    :param metrics: A subset of the metrics to load.
    :return: A DataFrame with all the statistics available in stats_folder.
    """
    if metrics is None:
        metrics = ['absolute mean', 'absolute median', 'kurtosis', 'skew', 'std']
    glob_pattern = os.path.join(stats_folder, '*segments_statistics.csv')
    files = glob.glob(glob_pattern)
    if files:
        return pd.concat([read_stats(stat_file, metrics) for stat_file in files])
    else:
        raise IOError("No segment statistics file in folder {}".format(stats_folder))


AGGREGATORS = frozenset({'median', 'mean', 'min', 'max', 'std', 'sum'})


def get_subject_metric(stats_df, metric_name, aggregator='median', channel_ordering=None, use_cache=True):
    """
    Returns the metric given by stats df as a NDArray-like of shape (n_channels, 1), obtained by aggregating the
    given metric from the dataframe.
    :param stats_df: The statistics dataframe acquired from read_stats.
    :param metric_name: The metric to collect.
    :param aggregator: The name of the DataFrame reduction (one of AGGREGATORS, e.g. 'median') used to aggregate the
                       per segment statistic to a single statistic for the whole subject.
    :param channel_ordering: An optional ordered sequence of channel names, which will ensure that the outputted
    statistics vector has the same order as the segment which the statistic should be applied on.
    :param use_cache: If True, the metrics will be cached by the function so that calling it multiple times for the
                      same subject is fast.
    :return: A NDArray of shape (n_channels, 1) where each element along axis 0 correspond to the aggregated statistic
             that channel.
    """
    cache = get_subject_metric.cache
    assert isinstance(stats_df, pd.DataFrame)
    if use_cache and id(stats_df) in cache and (metric_name, aggregator) in cache[id(stats_df)]:
        return cache[id(stats_df)][(metric_name, aggregator)]

    # The stats dataframes have a 2-level column index, where the first level are the channel names and second
    # the metric name. To get the metric but keep the channels we slice the first level with all the entries using
    # slice(None), this is equivalent to [:] for regular slices.
    if channel_ordering is None:
        segment_metrics = stats_df.loc[:, (slice(None), metric_name)]
    else:
        segment_metrics = stats_df.loc[:, (channel_ordering, metric_name)]
    if aggregator not in AGGREGATORS:
        raise ValueError(f"Unknown aggregator {aggregator!r}, expected one of {sorted(AGGREGATORS)}")
    aggregated_metric = getattr(segment_metrics, aggregator)()
    added_axis = aggregated_metric.to_numpy()[:, np.newaxis]
    cache[id(stats_df)][(metric_name, aggregator)] = added_axis
    return added_axis


get_subject_metric.cache = defaultdict(dict)


def plot_stats(stats_df, title=None, metrics=None):
    """
    Plot the statistics into nice plots.
    :param stats_df: The DataFrame with the statistics to plot.
    :param title: The title of the plot.
    :param metrics: A list of the metrics to include in the plot.
    :return: The matplotlib Figure object for this plot.
    """
    if metrics is None:
        metrics = ['absolute mean',
                   'absolute median',
                   'kurtosis',
                   'mad',
                   'max',
                   'mean',
                   'mean absolute deviation',
                   'median',
                   'min',
                   'sem',
                   'skew',
                   'std']
    rows = int(math.floor(math.sqrt(len(metrics))))
    cols = int(math.ceil(len(metrics) / rows))

    f, a = plt.subplots(rows, cols)
    for metric, ax in zip(metrics, a.flatten()):
        stats_df.xs(metric).plot(kind='bar', colormap='gist_rainbow', ax=ax)
        ax.get_legend().set_visible(False)
        ax.set_title(metric)
    if title is not None:
        f.suptitle(title)
    return f


def boxplot_metric(stats_df, metric):
    """
    Boxplot the given metric by class.
    :param stats_df: The statistics DataFrame to use for plotting.
    :param metric: The metric to plot.
    :return: None. The plot will automatically 'show', since this is a call to the DataFrame.boxplot function.
    """
    stats_df.xs(metric).reset_index('class').boxplot(by='class')


def read_stats_csv(stat_path):
    """
    Reads a statistics CSV file as a data frame.
    :param stat_path: The file to read.
    :return: A DataFrame with the given metric.
    """
    stats_df = pd.read_csv(stat_path, sep='\t', index_col=['metric', 'class', 'segment'])
    return stats_df.sort_values('metric')


def read_subject_stats(stat_path):
    """
    Returns the mean of all statistics grouped by class for the given statistics file.
    :param stat_path: The file to read statistics from.
    :return: A DataFrame with the mean of all the metrics, grouped by class.
    """
    stats_df = read_stats_csv(stat_path)
    return stats_df.groupby(level=('metric', 'class')).mean()
