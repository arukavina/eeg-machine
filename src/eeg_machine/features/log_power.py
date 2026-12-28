"""
Module for extracting the log power of six bands and the eigenvalues of the correlations between the channels, in windows
of 60 s that overlap by half.
"""

# Libs
import numpy as np

# Own modules
from eeg_machine.features.signal_descriptors import correlations

BANDS_HZ = ((0.1, 4), (4, 8), (8, 12), (12, 30), (30, 70), (70, 180))


def log_power_features(window, sampling_frequency):
    """
    Calculates the features of one window.
    :param window: An array of the shape (channels, samples).
    :param sampling_frequency: The sampling frequency in Hz.
    :return: An array with the log of the mean power of each band, with the values of all channels for each band, and the
             eigenvalues from the largest to the smallest one.
    """
    n_samples = window.shape[1]
    n_bins = 2**int(np.log2(n_samples))
    power = np.abs(np.fft.rfft(window * np.hamming(n_samples), 2 * n_bins))**2
    hz_per_bin = sampling_frequency / 2 / n_bins
    band_power = [power[:, int(np.ceil(low / hz_per_bin)):int(np.floor(high / hz_per_bin)) + 1].mean(axis=1)
                  for low, high in BANDS_HZ]
    eigenvalues = np.linalg.eigvalsh(correlations(window))[::-1]
    return np.concatenate([np.log(np.maximum(band_power, 1)).ravel(), eigenvalues])


def extract_log_power_features_for_segment(segment):
    """
    Calculates the features of windows of a minute that start every half minute, 19 for a segment of 10 minutes.
    :return: A dict from the index of each window to its features.
    """
    data = np.asarray(segment.get_data(), dtype=float)
    n_minutes = round(segment.get_duration() / 60)
    samples = data.shape[1] // n_minutes  # Some segments are a little shorter than 10 minutes
    starts = [i * samples // 2 for i in range(2 * n_minutes - 1)]
    return {i: log_power_features(data[:, start:start + samples], segment.get_sampling_frequency()).tolist()
            for i, start in enumerate(starts)}
