"""
The wavelets features: how steady the phase difference between two channels is, in each EEG band. This is the SPLV of
[1].

[1] Le Van Quyen, Michel, et al. "Comparison of Hilbert transform and wavelet methods for the analysis of neuronal
synchrony." Journal of neuroscience methods 111.2 (2001): 83-98.
"""
import logging
import datetime
import os.path

import mne
import numpy as np
from itertools import chain

from eeg_machine import setup_logging
from eeg_machine.datasets import segment as sg
from eeg_machine.features import feature_extractor
from eeg_machine.util.file_utils import LOG_DIR, OUTPUT_DIR

mne.set_log_level(verbose='WARNING')
eeg_logger = logging.getLogger(__name__)


def epochs_from_segment(segment, window_size=5.0):
    """
    Cuts a segment into windows, as an mne.Epochs object.
    :param window_size: The length of a window in seconds.
    """

    assert isinstance(segment, sg.Segment) or isinstance(segment, sg.DFSegment)

    sample_rate = segment.get_sampling_frequency()
    info = mne.create_info(list(segment.get_channels()), sample_rate, 'eeg')
    raw = mne.io.RawArray(np.asarray(segment.get_data()), info)

    # Not mne.make_fixed_length_events, because that leaves out a sample between some of the windows
    samples_per_window = int(sample_rate * window_size)
    n_windows = int(int(segment.get_duration()) / window_size)
    starts = np.arange(n_windows) * samples_per_window
    events = np.column_stack([starts, np.zeros_like(starts), np.ones_like(starts)])  # The last column is the event id

    # mne includes the sample at tmax, so stop one earlier. Otherwise the last window doesn't fit and is dropped
    return mne.Epochs(raw, events, event_id=1, tmin=0, tmax=(samples_per_window - 1) / sample_rate,
                      baseline=(0, 0))  # Subtracts the first sample of each window


def calculate_segment_wavelet_synchrony(segment, feature_length_seconds=60, window_size=5):
    """
    Calculates the features of a segment.
    :param feature_length_seconds: The length of a frame, a multiple of *window_size*.
    :param window_size: The length of a window in seconds.
    :return: A dictionary from the number of each frame to its features: all windows of the first band, then all windows
             of the next one and so on. The bands are in alphabetical order.
    """

    eeg_logger.info("Extracting the wavelets features")

    windows_in_frame = int(feature_length_seconds / window_size)
    total_windows = int(segment.get_duration() / window_size)
    n_channels = len(segment.get_channels())
    n_frames = int(segment.get_duration() / feature_length_seconds)

    decomposition_dict = segment_wavelet_synchrony(segment, window_size=window_size)

    feature_dict = {}
    index_upper_1 = np.triu_indices(n_channels, 1)
    for index, offset in enumerate(range(0, total_windows, windows_in_frame)):
        feature_list = []
        for _band_name, array_list in sorted(decomposition_dict.items()):
            for i in range(windows_in_frame):
                try:
                    sync_array = array_list[i + offset]
                    sync_values = sync_array[index_upper_1].tolist()
                    feature_list.append(sync_values)
                # The last frame can have fewer windows
                except IndexError:
                    eeg_logger.warning("Out of index at index:{} offset:{} i:{}".format(index, offset, i))
        feature_dict[index] = list(chain.from_iterable(feature_list))

    if len(feature_dict) != n_frames:
        eeg_logger.warning("Wrong number of frames created, expected {}, got {} instead.".format(n_frames,
                                                                                                 len(feature_dict)))

    return feature_dict


def eeg_rhythms():
    """
    The limits of the EEG bands in Hz, without the upper one. They are from Mirowski, Piotr W., et al. "Comparing SVM
    and convolutional networks for epileptic seizure prediction from intracranial EEG." Machine Learning for Signal
    Processing, 2008. MLSP 2008. IEEE Workshop on. IEEE, 2008.
    """
    return {"delta": (1, 4), "theta": (4, 7), "alpha": (7, 13),
            "low-beta": (13, 15), "high-beta": (15, 30),
            "low-gamma": (30, 45), "high-gamma": (65, 101)}


def segment_wavelet_synchrony(segment, bands=None, window_size=5.0):
    """
    Calculates the synchrony in each band.
    :param bands: A dictionary from the name of a band to its limits in Hz, by default eeg_rhythms.
    :return: A dictionary from the name of each band to the result of band_wavelet_synchrony.
    """

    if bands is None:
        bands = eeg_rhythms()

    epochs = epochs_from_segment(segment, window_size=window_size)

    decomposition_dict = {}

    for band_name, (start_freq, stop_freq) in bands.items():
        eeg_logger.info(f'Wavelet Synchrony for {band_name}([{start_freq},{stop_freq}]hz) band')
        decomposition_dict[band_name] = band_wavelet_synchrony(
            epochs, start_freq, stop_freq)

    return decomposition_dict


def band_wavelet_synchrony(epochs, start_freq, stop_freq):
    """
    The mean synchrony over the frequencies of a band, in steps of 1 Hz.
    :param stop_freq: The upper limit, which isn't included.
    :return: A list with a matrix (channels x channels) for each window. Only the part above the diagonal is filled.
    """

    freqs = list(range(start_freq, stop_freq))
    tf_decompositions = []
    for window in epochs.get_data():
        # The complex output keeps the phase
        [coefficients] = mne.time_frequency.tfr_array_morlet(window[np.newaxis], epochs.info['sfreq'], freqs,
                                                             n_cycles=2, zero_mean=True, use_fft=True,
                                                             output='complex')
        amplitudes, conjugates = np.absolute(coefficients), coefficients.conjugate()
        n_channels, n_frequencies, n_samples = coefficients.shape

        av_phase_sync = np.zeros((n_channels, n_channels))
        for f in range(n_frequencies):
            for i in range(n_channels - 1):
                # The phase difference to each of the next channels at each sample, as a complex number of length 1
                angles = coefficients[i, f] * conjugates[i + 1:, f] / (amplitudes[i, f] * amplitudes[i + 1:, f])
                # The length of their mean is 1 if the phase difference is constant, and close to 0 if it's random
                av_phase_sync[i, i + 1:] += np.absolute(angles.sum(axis=-1) / n_samples)

        tf_decompositions.append(av_phase_sync / n_frequencies)

    return tf_decompositions


def extract_features(segment_paths,
                     output_dir,
                     workers=1,
                     sample_size=None,
                     matlab_segment_format=True,
                     resample_frequency=None,
                     normalize_signal=False,
                     stats_glob=sg.DEFAULT_STATS_GLOB,
                     subtract_channel_average=False,
                     feature_length_seconds=60,
                     window_size=5,
                     only_missing_files=True,
                     queue=None):
    """Extracts the wavelets features of many segments, see feature_extractor.extract."""

    eeg_logger.info("Starting the wavelets extractor")

    feature_extractor.extract(segment_paths,
                              calculate_segment_wavelet_synchrony,
                              output_dir=output_dir,
                              workers=workers,
                              sample_size=sample_size,
                              matlab_segment_format=matlab_segment_format,
                              resample_frequency=resample_frequency,
                              stats_directory=stats_glob,
                              subtract_channel_average=subtract_channel_average,
                              normalize_signal=normalize_signal,
                              only_missing_files=only_missing_files,
                              queue=queue,
                              feature_length_seconds=feature_length_seconds,
                              window_size=window_size)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Calculates the SPLV phase lock between pairwise channels.")

    parser.add_argument("segments",
                        help=("The files to process. This can either be the path to a matlab file holding "
                              "the segment or a directory holding such files."),
                        nargs='+',
                        metavar="SEGMENT_FILE")
    parser.add_argument("--matlab-segment-format",
                        help="Load the segments as Segment instead of DFSegment. --normalize-signal needs it.",
                        action='store_true',
                        dest='matlab_segment_format',
                        default=False)
    parser.add_argument("--only-missing-files",
                        help="Only process the segments that don't have a feature file yet.",
                        action='store_true',
                        dest='only_missing_files',
                        default=False)
    parser.add_argument("--csv-directory",
                        help="Directory to write the csv files to.",
                        default=os.path.join(OUTPUT_DIR, 'features', 'wavelets'))
    parser.add_argument("--window-size",
                        help="The length of the windows in seconds.",
                        type=float,
                        default=5.0)
    parser.add_argument("--feature-length",
                        help=("The length of the feature vectors in seconds, will be produced by concatenating the "
                              "phase lock values from the windows."),
                        type=float,
                        default=60.0)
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
    parser.add_argument("--normalize-signal",
                        help="Whether to normalize the signal before performing the feature extraction",
                        action='store_true',
                        dest='normalize_signal',
                        default=False)
    parser.add_argument("--log-dir",
                        help="Directory for the log files.",
                        default=LOG_DIR,
                        dest='log_path')
    parser.add_argument("--log-level",
                        help="The lowest level to log: 10 is DEBUG, 20 INFO, 30 WARNING, 40 ERROR and 50 CRITICAL.",
                        default=20,
                        choices=[50, 40, 30, 20, 10, 0],
                        type=int,
                        dest='log_level')

    args = parser.parse_args()

    timestamp = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")

    q, ql = setup_logging('eeg-wavelet-features', timestamp, args.log_level, args.log_path)

    # When run with python -m, __name__ is '__main__', which isn't covered by setup_logging
    global eeg_logger
    eeg_logger = logging.getLogger('eeg_machine.features.wavelets')

    eeg_logger.info("Calculating the wavelets features")

    extract_features(args.segments,
                     output_dir=args.csv_directory,
                     workers=args.workers,
                     sample_size=args.sample_size,
                     matlab_segment_format=args.matlab_segment_format,
                     resample_frequency=args.resample_frequency,
                     normalize_signal=args.normalize_signal,
                     feature_length_seconds=args.feature_length,
                     window_size=args.window_size,
                     only_missing_files=args.only_missing_files,
                     queue=q)

    ql.stop()


if __name__ == '__main__':
    main()
