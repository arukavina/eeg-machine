"""The xcorr features: the largest correlation of each pair of channels when one of them is shifted in time."""

import csv
import os
import datetime
import logging
from collections import defaultdict

import numpy as np

from eeg_machine import setup_logging
from eeg_machine.datasets import segment as sg
from eeg_machine.datasets.feature_files import shorten_channel_name
from eeg_machine.util import file_utils as fu
from eeg_machine.features import feature_extractor

eeg_logger = logging.getLogger(__name__)


def calculate_cross_correlations(s,
                                 time_delta_config,
                                 channels=None,
                                 window_length=None,
                                 segment_start=None,
                                 segment_end=None,
                                 all_time_deltas=False):
    """
    Calculates the correlation of each pair of channels at several time lags.
    :param s: The segment.
    :param time_delta_config: A dictionary from a pair of channels to its lags in seconds, as (first, last, step). The
                              pair ('default', 'default') is used for all others.
    :param channels: Only use these channels.
    :param window_length: The length of the windows in seconds, by default the whole segment.
    :param segment_start: Leave out everything before this time in seconds.
    :param segment_end: Leave out everything after this time in seconds.
    :param all_time_deltas: Keep the correlation at every lag and not just the largest one.
    :return: See rows_per_time_lag.
    """

    eeg_logger.info("Using extraction function: XCORR calculate_cross_correlations")

    if channels is None:
        channels = s.get_channels()

    frequency = s.get_sampling_frequency()

    if segment_start is None:
        segment_start = 0
    if segment_end is None:
        segment_end = s.get_duration()

    results = defaultdict(list)

    for i, channel_i in enumerate(channels[:-1]):
        for channel_j in channels[i + 1:]:
            if (channel_i, channel_j) in time_delta_config:
                time_delta_begin, time_delta_end, time_delta_step = time_delta_config[channel_i, channel_j]
            elif (channel_j, channel_i) in time_delta_config:
                time_delta_begin, time_delta_end, time_delta_step = time_delta_config[channel_j, channel_i]
            else:
                time_delta_begin, time_delta_end, time_delta_step = time_delta_config['default', 'default']

            # In samples from here on. The step has to be at least 1
            time_delta_range = (int(time_delta_begin * frequency),
                                int(time_delta_end * frequency),
                                max(int(time_delta_step * frequency), 1))

            if window_length is not None:
                windows = [(window_start, window_start + window_length)
                           for window_start
                           in np.arange(segment_start, segment_end, window_length)]
            else:
                windows = [(segment_start, segment_end)]

            for window_start, window_end in windows:
                window_i = s.get_channel_data(channel_i, window_start, window_end)
                window_j = s.get_channel_data(channel_j, window_start, window_end)

                # The rest at the end of a segment can be too short
                if len(window_i) > 2:
                    time_deltas = maximum_crosscorrelation(window_i, window_j, time_delta_range, all_time_deltas)
                    for delta_t, correlation in time_deltas:
                        t_offset = delta_t / float(frequency)

                        results[(channel_i, channel_j)].append((window_start,
                                                                window_end,
                                                                t_offset,
                                                                correlation))

    return rows_per_time_lag(results)


def rows_per_time_lag(results):
    """
    The rows of the csv file, with one column for each pair of channels.
    :param results: A dictionary from a pair of channels to a list of (window_start, window_end, t_offset, correlation).
    :return: A list with a dictionary for each window and time lag, from the names of the columns to the values.
    """
    pair_names = []
    correlations = defaultdict(dict)  # From (window_start, window_end, t_offset) to the correlation of each pair
    for (channel_i, channel_j), result_tuples in results.items():
        pair_name = shorten_channel_name(channel_i) + ':' + shorten_channel_name(channel_j)
        pair_names.append(pair_name)
        for window_start, window_end, t_offset, correlation in result_tuples:
            correlations[window_start, window_end, t_offset][pair_name] = correlation

    rows = []
    for (window_start, window_end, t_offset), pair_correlations in sorted(correlations.items()):
        # The names of the columns are wrong, both are in seconds
        row = dict(start_sample=window_start, end_sample=window_end, t_offset=t_offset)
        # The pairs have their maximum at different lags, so most rows don't have a value for every pair
        row.update({name: pair_correlations.get(name, np.nan) for name in pair_names})
        rows.append(row)
    return rows


def maximum_crosscorrelation(x, y, time_delta_range, all_time_deltas=False):
    """
    The absolute correlation of two signals at several lags. Their means aren't subtracted.
    :param time_delta_range: The lags in samples, as (first, last, step). The last one is included.
    :param all_time_deltas: Return every lag and not just the one with the largest correlation.
    :return: A list of pairs (lag, correlation). The correlation is NaN if a signal only has zeros.
    """

    current_max = -1
    best_t = None

    c_xx = np.dot(x, x) / x.size
    c_yy = np.dot(y, y) / y.size

    norm_const = np.sqrt(c_xx * c_yy)

    time_deltas = []
    time_delta_begin, time_delta_end, time_delta_step = time_delta_range
    for t in range(time_delta_begin, 0, time_delta_step):
        # corr only takes positive lags, so swap the signals
        c_yx = corr(y, x, -t)
        c = abs(c_yx / norm_const)
        if all_time_deltas:
            time_deltas.append((t, c))
        if c > current_max:
            current_max = c
            best_t = -t

    for t in range(0, time_delta_end + 1, time_delta_step):
        c_xy = corr(x, y, t)
        c = abs(c_xy / norm_const)
        if all_time_deltas:
            time_deltas.append((t, c))

        if c > current_max:
            current_max = c
            best_t = t

    if all_time_deltas:
        return time_deltas
    elif best_t is None:  # NaN at every lag
        return [(0, np.nan)]
    else:
        return [(best_t, current_max)]


def corr(x, y, t):
    """The mean of x[i + t] * y[i], over the samples where both signals overlap."""
    n = x.size
    if t > 0:
        x_sliced = x[t:]
        y_sliced = y[:n - t]
        sig_corr = np.dot(x_sliced, y_sliced)
    elif t == 0:
        sig_corr = np.dot(x, y)
    else:
        raise ValueError("The time shift has to be greater or equal to 0")
    return sig_corr.take(0) / (n - t)


def csv_naming_function(segment_path, output_dir, window_length=None, **kwargs):
    """The path of the feature file, see naming_function in feature_extractor.extract."""
    if fu.FileHelper.get_subject(output_dir) is None:
        subject = fu.FileHelper.get_subject(segment_path)
        output_dir = os.path.join(output_dir, subject)

    basename, _ = os.path.splitext(os.path.basename(segment_path))
    csv_name = "{}_cross_correlation".format(basename)
    if window_length is not None:
        csv_name += "_{}s".format(window_length)
    return os.path.join(output_dir, csv_name + '.csv')


def setup_time_delta(time_delta_begin, time_delta_end, time_delta_step, time_delta_config_file):
    """
    The lags for each pair of channels, see calculate_cross_correlations. All times are in seconds.
    :param time_delta_config_file: An optional file with other lags for some pairs. It's separated by tabs and has the
                                   columns channel_i, channel_j, begin, end and step.
    """
    time_delta_config = {
        ('default', 'default'): (
            min(time_delta_begin, -time_delta_begin),
            time_delta_end,
            time_delta_step,
        )
    }

    if time_delta_config_file is not None:
        with open(time_delta_config_file) as csv_file:
            csv_reader = csv.DictReader(csv_file, delimiter='\t')
            for row in csv_reader:
                channel_i = row['channel_i']
                channel_j = row['channel_j']
                begin = float(row['begin'])
                end = float(row['end'])
                step = float(row['step'])
                time_delta_config[channel_i, channel_j] = (min(begin, -begin), end, step)

    return time_delta_config


def extract_features(segment_paths,
                     output_dir,
                     workers=1,
                     resample_frequency=None,
                     normalize_signal=False,
                     stats_glob=sg.DEFAULT_STATS_GLOB,
                     subtract_channel_average=False,
                     sample_size=None,
                     window_size=5,
                     only_missing_files=True,
                     time_delta_config=None,
                     time_delta_begin=0,
                     time_delta_end=0,
                     time_delta_step=0,
                     channels=None,
                     segment_start=None,
                     segment_end=None,
                     all_time_deltas=False):
    """
    Extracts the xcorr features of many segments. See feature_extractor.extract and calculate_cross_correlations.
    :param window_size: The length of the windows in seconds, or None for the whole segment.
    :param time_delta_config: See time_delta_config_file in setup_time_delta.
    """

    eeg_logger.info("Starting XCorrelations (XCrorr) extractor")

    time_delta_config = setup_time_delta(time_delta_begin, time_delta_end, time_delta_step, time_delta_config)

    feature_extractor.extract(segment_paths,
                              extractor_function=calculate_cross_correlations,
                              output_dir=output_dir,
                              workers=workers,
                              naming_function=csv_naming_function,
                              normalize_signal=normalize_signal,
                              stats_directory=stats_glob,
                              subtract_channel_average=subtract_channel_average,
                              sample_size=sample_size,
                              only_missing_files=only_missing_files,
                              resample_frequency=resample_frequency,
                              time_delta_config=time_delta_config,
                              window_length=window_size,
                              channels=channels,
                              segment_start=segment_start,
                              segment_end=segment_end,
                              all_time_deltas=all_time_deltas)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description=("Calculates the cross-correlation between the channels in the given segments. "
                     "Saves the results to a csv file per segment file."))

    parser.add_argument("segments",
                        help=("The files to process. This can either be the path to a matlab file holding the "
                              "segment or a directory holding such files."),
                        nargs='+',
                        metavar="SEGMENT_FILE")
    parser.add_argument("--csv-directory",
                        help="Directory to write the csv files to.",
                        default=os.path.join(fu.OUTPUT_DIR, 'features', 'xcorr'))
    parser.add_argument("--time-delta-begin",
                        help=("Time delta in seconds to shift 'left' for the cross-correlations. May be a floating "
                              "point number. Should be a negative number, if not it will be negated."),
                        type=float, default=0)
    parser.add_argument("--time-delta-end",
                        help=("Time delta in seconds to shift 'right' for the cross-correlations. May be a floating "
                              "point number."),
                        type=float, default=0)
    parser.add_argument("--time-delta-step", help="Time delta range step in seconds.", type=float, default=0)
    parser.add_argument("--time-delta-config", help="A file holding time delta values for the different channels.")
    parser.add_argument("--all-time-deltas",
                        help=("Includes the time delta vs correlation for all time deltas, and not just the maximal, "
                              "that is, all the correlations for all time steps in the time delta range. Warning: this "
                              "might use a lot of memory. A factor of (time_delta_begin - time_delta_end)/time_step "
                              "more memory."),
                        action='store_true')
    parser.add_argument("--window-length",
                        help=("If this argument is supplied, the cross correlation will be done on windows of this "
                              "length in seconds. If this argument is omitted, the whole segment will be used."),
                        type=float)
    parser.add_argument("--segment-start",
                        help="If this argument is supplied, only the segment after this time will be used.",
                        type=float)
    parser.add_argument("--segment-end",
                        help="If this argument is supplied, only the segment before this time will be used.",
                        type=float)
    parser.add_argument("--workers", help="The number of worker processes used for calculating the cross-correlations.",
                        type=int, default=1)
    parser.add_argument("--only-missing-files",
                        help="Should the feature extractor only extract features for non-missing files",
                        default=False,
                        action='store_true',
                        dest='only_missing_files')
    parser.add_argument("--resample-frequency", help="The frequency to resample to,",
                        type=float,
                        dest='resample_frequency')
    parser.add_argument("--normalize-signal",
                        help="Setting this flag will normalize the channels based on the subject median and MAD",
                        default=False,
                        action='store_true',
                        dest='normalize_signal')
    parser.add_argument("--log-dir",
                        help="Directory for writing classification log files.",
                        default=fu.LOG_DIR,
                        dest='log_path')
    parser.add_argument("--log-level",
                        help="Logging module verbosity level:"
                             "CRITICAL = 50"
                             "ERROR = 40"
                             "WARNING = 30"
                             "INFO = 20"
                             "DEBUG = 10"
                             "NOTSET = 0",
                        default=20,
                        choices=[50, 40, 30, 20, 10, 0],
                        type=int,
                        dest='log_level')

    args = parser.parse_args()

    timestamp = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")

    setup_logging('eeg-xcorr-features', timestamp, args.log_level, args.log_path)

    # When run with python -m, __name__ is '__main__', which isn't covered by setup_logging
    global eeg_logger
    eeg_logger = logging.getLogger('eeg_machine.features.cross_correlate')

    eeg_logger.info("Calculating Cross-Correlation (XCorr) features")

    extract_features(segment_paths=args.segments,
                     output_dir=args.csv_directory,
                     workers=args.workers,
                     resample_frequency=args.resample_frequency,
                     normalize_signal=args.normalize_signal,
                     window_size=args.window_length,
                     only_missing_files=args.only_missing_files,
                     time_delta_config=args.time_delta_config,
                     time_delta_begin=args.time_delta_begin,
                     time_delta_end=args.time_delta_end,
                     time_delta_step=args.time_delta_step,
                     segment_start=args.segment_start,
                     segment_end=args.segment_end,
                     all_time_deltas=args.all_time_deltas)


if __name__ == '__main__':
    main()
