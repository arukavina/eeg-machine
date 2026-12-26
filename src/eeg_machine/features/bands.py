"""
Module for extracting features of the EEG bands: the relative power of each band and the shape of the spectrum and signal.
None of them depend on the amplitude of the signal, so it doesn't have to be normalized.
"""

# Libs
import numpy as np
import scipy.stats

# Own modules
from eeg_machine.datasets import segment as sg
from eeg_machine.features import feature_extractor

# Lower and upper limit in Hz of each band. The upper limit isn't included
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'low-beta': (13, 20), 'high-beta': (20, 30),
         'low-gamma': (30, 48), 'gamma-48': (48, 70), 'gamma-70': (70, 100), 'gamma-100': (100, 150),
         'gamma-150': (150, 180)}
FEATURE_NAMES = (*BANDS, 'entropy', 'edge-50', 'edge-90', 'mobility', 'complexity', 'skewness', 'kurtosis')

# Power line noise: frequencies closer than MAINS_WIDTH to these are left out
MAINS_HZ = (60, 120, 180)
MAINS_WIDTH = 3


def band_features(windows, sampling_frequency):
    """
    Calculates the features of each window and channel.
    :param windows: An array with the samples on the last axis.
    :param sampling_frequency: The sampling frequency in Hz.
    :return: An array of the same shape, but with the features in the order of FEATURE_NAMES on the last axis. They are
             nan if the signal is constant.
    """
    windows = windows - windows.mean(axis=-1, keepdims=True)
    frequencies = np.fft.rfftfreq(windows.shape[-1], 1 / sampling_frequency)
    used = (frequencies >= 1) & (frequencies < 180)
    for mains in MAINS_HZ:
        used &= np.abs(frequencies - mains) >= MAINS_WIDTH

    power = np.abs(np.fft.rfft(windows * np.hanning(windows.shape[-1])))[..., used]**2
    frequencies = frequencies[used]
    with np.errstate(divide='ignore', invalid='ignore'):
        power = power / power.sum(axis=-1, keepdims=True)  # From here on the amplitude doesn't matter

        features = [np.log10(power[..., (frequencies >= low) & (frequencies < high)].sum(axis=-1))
                    for low, high in BANDS.values()]
        features.append(scipy.stats.entropy(power, axis=-1) / np.log(len(frequencies)))
        cumulative = power.cumsum(axis=-1)
        features.extend(frequencies[(cumulative >= share).argmax(axis=-1)] for share in (0.5, 0.9))

        # The Hjorth parameters, calculated from the spectrum so that power line noise is left out
        second, fourth = (power * frequencies**2).sum(axis=-1), (power * frequencies**4).sum(axis=-1)
        features.extend((np.sqrt(second), np.sqrt(fourth) / second))

        deviation = windows / windows.std(axis=-1, keepdims=True)
        features.extend(((deviation**3).mean(axis=-1), (deviation**4).mean(axis=-1)))

    features = np.stack(features, axis=-1)
    features[np.ptp(windows, axis=-1) == 0] = np.nan
    return features


def extract_band_features_for_segment(segment, feature_length_seconds=60, window_size=5):
    """
    Calculates the band features of a segment.
    :param segment: The Segment object.
    :param feature_length_seconds: The length of each frame in seconds. Should be divisible by *window_size*.
    :param window_size: The length of a window in seconds.
    :return: A dict from the index of each frame to its features: window by window, and channel by channel in each.
    """
    data = np.asarray(segment.get_data(), dtype=float)
    frequency = segment.get_sampling_frequency()
    windows_in_frame = int(feature_length_seconds / window_size)
    n_windows = int(segment.get_duration() / feature_length_seconds) * windows_in_frame
    samples = int(window_size * frequency)

    starts = (np.arange(n_windows) * window_size * frequency).astype(int)
    windows = np.stack([data[:, start:start + samples] for start in starts])
    frames = band_features(windows, frequency).reshape(n_windows // windows_in_frame, -1)
    return {i: frame.tolist() for i, frame in enumerate(frames)}


def extract_features(segment_paths, output_dir, normalize_signal=False, stats_glob=sg.DEFAULT_STATS_GLOB, **kwargs):
    """
    Extracts the band features of the segment files in *segment_paths* to csv files in *output_dir*. The signal is never
    normalized, so *normalize_signal* and *stats_glob* aren't used. See feature_extractor.extract for the other arguments.
    """
    feature_extractor.extract(segment_paths, extractor_function=extract_band_features_for_segment,
                              output_dir=output_dir, normalize_signal=False, **kwargs)
