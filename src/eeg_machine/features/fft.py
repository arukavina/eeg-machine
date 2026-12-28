"""
Module for extracting the fft features: FFT magnitudes and the correlations between channels.
Creates a feature dictionary from a Segment object, according to the provided transformation function.
GPL
"""

# Built-in/Generic Imports
import logging
import datetime
import os.path

# Libs
import mne
import numpy as np
import pandas as pd
from itertools import chain

# Own modules
from eeg_machine import setup_logging
from eeg_machine.datasets import segment as sg
from eeg_machine.features import feature_extractor
from eeg_machine.util.file_utils import LOG_DIR, OUTPUT_DIR
from eeg_machine.features import wavelets
from eeg_machine.features.transforms import FFTWithTimeFreqCorrelation

mne.set_log_level(verbose='WARNING')
eeg_logger = logging.getLogger(__name__)

# The FFT magnitudes are averaged in bands of 1 Hz between these frequencies
FIRST_HZ, LAST_HZ = 1, 48


def extract_fft_features_for_segment(segment, transformation=None, feature_length_seconds=60, window_size=5):
    """
    Creates a feature dictionary from a Segment object, according to the provided
    transformation function.
    :param segment: A Segment object containing the EEG segment from which we want
        to extract the features
    :param transformation: A class that should implement apply(data), which takes
        an ndarray (n_channels x n_samples) and returns a 1d ndarray of features.
    :param feature_length_seconds: The number of seconds each frame should consist
        of, should be exactly divisible by window_size.
    :param window_size: The length of a window in seconds.
    :return: A dict of features, where each keys are the frames indexes in the segment
        and the values are a List of doubles containing all the feature values
        for that frame.
        Ex. For a 10 min segment with feature_length_seconds=60 (sec) we should
        get 10 frames. The length of the lists then depends on the window_size,
        number of channels and number of frequency bands we are examining.
    """
    if transformation is None:
        transformation = FFTWithTimeFreqCorrelation(FIRST_HZ, LAST_HZ, 400, 'usf', segment.get_sampling_frequency())

    eeg_logger.info("Extracting the fft features with the transformation {}".format(transformation))

    # Here we define how many windows we will have to concatenate
    # in order to create the features we want
    windows_in_frame = int(feature_length_seconds / window_size)
    n_frames = int(segment.get_duration() / feature_length_seconds)

    # Split the segment into windows and calculate the features of each one
    epochs = wavelets.epochs_from_segment(segment, window_size)
    window_features = [transformation.apply(epoch).tolist() for epoch in epochs]

    # Concatenate the features of the windows in each frame
    feature_dict = {}
    for i in range(n_frames):
        frame_windows = window_features[i*windows_in_frame:(i+1)*windows_in_frame]
        feature_dict[i] = list(chain.from_iterable(frame_windows))

    if feature_dict:
        eeg_logger.info("Features per frame: {}".format(len(feature_dict[0])))

    return feature_dict


def count_channels(n_features):
    """
    The number of channels, from the number of fft features per window. Each window has c * (c + 1) correlations and
    eigenvalues for c channels, followed by the bands of each channel.
    """
    n_bands = LAST_HZ - FIRST_HZ
    n_channels = round((np.sqrt((n_bands + 1)**2 + 4*n_features) - (n_bands + 1)) / 2)
    if n_channels * (n_channels + 1 + n_bands) != n_features:
        raise ValueError("Not fft features: {} values per window".format(n_features))
    return n_channels


def relative_spectrum(features, windows=1):
    """
    Makes the FFT magnitudes of each channel relative to their sum over all frequencies, so that they describe the shape
    of the spectrum but not the amplitude of the signal. The other features aren't changed.
    :param features: A DataFrame with fft features, with one frame per row.
    :param windows: The number of windows in each frame.
    :return: A new DataFrame with the same rows, columns and precision.
    """
    values = features.to_numpy().reshape(len(features), windows, -1)

    n_bands = LAST_HZ - FIRST_HZ
    n_channels = count_channels(values.shape[2])
    n_correlations = n_channels * (n_channels + 1)

    bands = values[:, :, n_correlations:].reshape(len(features), windows, n_channels, n_bands)
    # cumsum adds one band after another, like when the results of the experiments were recorded. In single precision the
    # order changes the last digit, and XGBoost is sensitive to that
    bands = bands - np.log10(np.cumsum(10**bands, axis=-1)[..., -1:])
    values = np.concatenate((values[:, :, :n_correlations], bands.reshape(len(features), windows, -1)), axis=2)
    return pd.DataFrame(values.reshape(features.shape), index=features.index, columns=features.columns)


def extract_features(segment_paths,
                     output_dir,
                     workers=1,
                     sample_size=None,
                     matlab_segment_format=True,
                     resample_frequency=None,
                     normalize_signal=False,
                     stats_glob=sg.DEFAULT_STATS_GLOB,
                     subtract_channel_average=False,
                     single_precision=False,
                     only_missing_files=True,
                     feature_length_seconds=60,
                     window_size=5):
    """
    Performs feature extraction of the segment files found in *segment_paths*. The features are written to csv
    files in *output_dir*. See feature_extractor.extract for the arguments that aren't listed here.
    :param segment_paths: A list of .mat files, or folders holding such files.
    :param output_dir: The directory the features will be written to, in one folder per subject.
    :param feature_length_seconds: The length of each frame (feature vector) in seconds.
    :param window_size: The length of the windows in seconds.
    """
    eeg_logger.info("Starting the fft extractor")

    feature_extractor.extract(segment_paths,
                              extractor_function=extract_fft_features_for_segment,  # This is defined above
                              # Arguments for feature_extractor.extract
                              output_dir=output_dir,
                              workers=workers,
                              sample_size=sample_size,
                              matlab_segment_format=matlab_segment_format,
                              resample_frequency=resample_frequency,
                              stats_directory=stats_glob,
                              subtract_channel_average=subtract_channel_average,
                              single_precision=single_precision,
                              normalize_signal=normalize_signal,
                              only_missing_files=only_missing_files,
                              # Worker function kwargs:
                              feature_length_seconds=feature_length_seconds,
                              window_size=window_size)


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Extracts the fft features: FFT magnitudes and correlations between channels.")

    parser.add_argument("segments",
                        help=("The files to process. This can either be the path to a matlab file holding "
                              "the segment or a directory holding such files."),
                        nargs='+',
                        metavar="SEGMENT_FILE")
    parser.add_argument("--csv-directory",
                        help="Directory to write the csv files to.",
                        default=os.path.join(OUTPUT_DIR, 'features', 'fft'))
    parser.add_argument("--matlab-segment-format",
                        help="Should the segment object be loaded with the old segment format.",
                        action='store_true',
                        dest='matlab_segment_format',
                        default=False)
    parser.add_argument("--only-missing-files",
                        help="Should process only missing segments",
                        action='store_true',
                        dest='only_missing_files',
                        default=False)
    parser.add_argument("--window-size",
                        help="What length in seconds the epochs should be.",
                        type=float,
                        default=5.0)
    parser.add_argument("--frame-length",
                        help="The number of windows in each feature vector. eeg-model expects a multiple of 12.",
                        type=int,
                        default=12)
    parser.add_argument("--workers",
                        help="The number of worker processes used for calculating the features.",
                        type=int,
                        default=1)
    parser.add_argument("--resample-frequency",
                        help="The frequency to resample to.",
                        type=float,
                        dest='resample_frequency')
    parser.add_argument("--sample-size",
                        help="Optionally sample this many samples from the input files.",
                        type=int,
                        dest='sample_size')
    parser.add_argument("--stats-glob",
                        help="Glob for the statistics CSV files to read.",
                        dest='stats_glob',
                        default=sg.DEFAULT_STATS_GLOB)
    parser.add_argument("--normalize-signal",
                        help="Whether to normalize the signal before performing the feature extraction",
                        action='store_true',
                        dest='normalize_signal',
                        default=False)
    parser.add_argument("--log-dir",
                        help="Directory for writing classification log files.",
                        default=LOG_DIR,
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

    setup_logging('eeg-fft-features', timestamp, args.log_level, args.log_path)

    # When run with python -m, __name__ is '__main__', which isn't covered by setup_logging
    global eeg_logger
    eeg_logger = logging.getLogger('eeg_machine.features.fft')

    eeg_logger.info("Calculating fft features")

    extract_features(segment_paths=args.segments,
                     output_dir=args.csv_directory,
                     workers=args.workers,
                     sample_size=args.sample_size,
                     matlab_segment_format=args.matlab_segment_format,
                     resample_frequency=args.resample_frequency,
                     normalize_signal=args.normalize_signal,
                     stats_glob=args.stats_glob,
                     only_missing_files=args.only_missing_files,
                     feature_length_seconds=args.frame_length * args.window_size,
                     window_size=args.window_size)


if __name__ == '__main__':
    main()
