"""
The wavelets features: how steady the phase difference between two channels is, in each EEG band. This is the SPLV of
[1].

[1] Le Van Quyen, Michel, et al. "Comparison of Hilbert transform and wavelet methods for the analysis of neuronal
synchrony." Journal of neuroscience methods 111.2 (2001): 83-98.
"""
import logging
import datetime
import os.path
import random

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

    ch_names = list(segment.get_channels())
    ch_types = ['eeg' for _ in range(len(ch_names))]
    sample_rate = segment.get_sampling_frequency()

    info = mne.create_info(ch_names, sample_rate, ch_types)

    raw = mne.io.RawArray(np.asarray(segment.get_data()), info)

    # Any number works as the event id, if it fits in 32 bits
    random_id = random.randrange(2147483647)
    events = make_fixed_length_events(raw, random_id, window_duration=window_size)
    # mne includes the sample at tmax, so stop one earlier. Otherwise the last window doesn't fit and is dropped
    samples_per_window = int(np.floor(sample_rate * window_size))
    epochs = mne.Epochs(raw, events, event_id=random_id, tmin=0, tmax=(samples_per_window - 1) / sample_rate,
                        baseline=(0, 0))  # Subtracts the first sample of each window

    return epochs


def make_fixed_length_events(raw, event_id, window_duration=5.):
    """
    Marks the start of each window. Unlike the function of mne with the same name, all windows have the same number of
    samples.
    :return: An array of events for mne.Epochs.
    """

    start = raw.time_as_index(0)
    start = start[0] + raw.first_samp
    frequency = raw.info['sfreq']

    if not isinstance(event_id, int):
        raise ValueError('event_id must be an integer')

    total_duration = int(np.floor(raw.n_times / frequency))
    floored_samples_per_window = int(np.floor(frequency * window_duration))
    floored_windows_per_segment = int(np.floor(total_duration /
                                               window_duration))

    stop = floored_windows_per_segment * floored_samples_per_window

    event_samples = np.arange(
        start, stop, np.floor(frequency * window_duration)).astype(int)

    n_events = len(event_samples)
    events = np.c_[event_samples, np.zeros(n_events, dtype=int),
                   event_id * np.ones(n_events, dtype=int)]
    return events


def calculate_segment_wavelet_synchrony(segment, feature_length_seconds=60, window_size=5):
    """
    Calculates the features of a segment.
    :param feature_length_seconds: The length of a frame, a multiple of *window_size*.
    :param window_size: The length of a window in seconds.
    :return: A dictionary from the number of each frame to its features: all windows of the first band, then all windows
             of the next one and so on.
    """

    eeg_logger.info("Using extraction function: WAVELETS calculate_segment_wavelet_synchrony")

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
    for n, _ in enumerate(epochs):
        # The complex output keeps the phase
        tfd = mne.time_frequency.tfr_morlet(epochs[n],
                                            freqs=freqs,
                                            n_cycles=2,
                                            use_fft=True,
                                            output='complex',
                                            average=False,
                                            return_itc=False)

        coefficients = tfd.data[0]  # There is only one epoch in tfd
        n_channels, n_frequencies, n_samples = coefficients.shape

        av_phase_sync = np.zeros((n_channels, n_channels), dtype=np.double)
        for frequency_idx in range(n_frequencies):
            freq_coefficients = coefficients[:, frequency_idx, :]
            freq_phase_sync = np.zeros((n_channels, n_channels), dtype=np.double)
            for ch_i in range(n_channels):
                for ch_j in range(ch_i + 1, n_channels):
                    ch_i_vals = freq_coefficients[ch_i, :]
                    ch_j_vals = freq_coefficients[ch_j, :]
                    # The phase difference at each sample, as a complex number of length 1
                    angles = ((ch_i_vals * ch_j_vals.conjugate()) /
                              (np.absolute(ch_i_vals) * np.absolute(ch_j_vals)))
                    # The length of their mean is 1 if the phase difference is constant, and close to 0 if it's random
                    phase_sync = np.absolute(angles.sum() / n_samples)
                    if (phase_sync > 1.0) or (phase_sync < 0.0):
                        eeg_logger.warning("Invalid phase synchrony: {}".format(phase_sync))
                    freq_phase_sync[ch_i, ch_j] = phase_sync

            av_phase_sync += freq_phase_sync

        av_phase_sync /= n_frequencies

        tf_decompositions.append(av_phase_sync)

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

    eeg_logger.info("Starting Wavelets extractor")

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
                        help="Should the segment object be loaded with the old segment format.",
                        action='store_true',
                        dest='matlab_segment_format',
                        default=False)
    parser.add_argument("--only-missing-files",
                        help="Should process only missing segments",
                        action='store_true',
                        dest='only_missing_files',
                        default=False)
    parser.add_argument("--csv-directory",
                        help="Directory to write the csv files to.",
                        default=os.path.join(OUTPUT_DIR, 'features', 'wavelets'))
    parser.add_argument("--window-size",
                        help="What length in seconds the epochs should be.",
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
                        help="The frequency to resample to,",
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

    q, ql = setup_logging('eeg-wavelet-features', timestamp, args.log_level, args.log_path)

    # When run with python -m, __name__ is '__main__', which isn't covered by setup_logging
    global eeg_logger
    eeg_logger = logging.getLogger('eeg_machine.features.wavelets')

    eeg_logger.info("Calculating Wavelets features")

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
