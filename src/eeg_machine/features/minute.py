"""
Module for extracting features of whole frames, usually one minute: the band features of bands.py for each channel, and how
the channels relate to each other. They suit linear models, see classification/bagged_ridge.py. It also has features of the
whole clip, which describe how the bands change over the 10 minutes.
"""

# Libs
import numpy as np

# Own modules
from eeg_machine.features import bands

# The limits in Hz of 9 bands, each twice as wide as the one before
OCTAVES = 180 / 2.0**np.arange(9, -1, -1)


def used_magnitudes(windows, sampling_frequency):
    """
    Calculates the FFT magnitudes between 0.3 and 180 Hz without the power line noise.
    :param windows: An array with the samples on the last axis.
    :param sampling_frequency: The sampling frequency in Hz.
    :return: The magnitudes, with the frequencies on the last axis, and the frequency of each in Hz.
    """
    n_samples = windows.shape[-1]
    frequencies = np.fft.rfftfreq(n_samples, 1 / sampling_frequency)
    used = (frequencies >= 0.3) & (frequencies < 180)
    for mains in bands.MAINS_HZ:
        used &= np.abs(frequencies - mains) >= bands.MAINS_WIDTH
    centered = windows - windows.mean(axis=-1, keepdims=True)
    return np.abs(np.fft.rfft(centered * np.hanning(n_samples)))[..., used], frequencies[used]


def minute_features(frame, sampling_frequency):
    """
    Calculates the features of one frame.
    :param frame: An array of the shape (channels, samples).
    :param sampling_frequency: The sampling frequency in Hz.
    :return: An array with, in this order: the band features of each channel, the entropy over the octaves of each
             channel, the log variance of each channel, the correlation between the octave spectra of each pair of
             channels, and the eigenvalues of the correlation between the channels over time.
    """
    n_channels = len(frame)
    magnitude, frequencies = used_magnitudes(frame, sampling_frequency)

    # A constant channel gives nan
    with np.errstate(divide='ignore', invalid='ignore'):
        magnitude = magnitude / magnitude.sum(axis=1, keepdims=True)
        octaves = np.stack([magnitude[:, (frequencies >= low) & (frequencies < high)].sum(axis=1)
                            for low, high in zip(OCTAVES, OCTAVES[1:])], axis=1)
        entropy = -(octaves * np.log(octaves + 1e-12)).sum(axis=1)
        spectrum_correlation = np.corrcoef(octaves)[np.triu_indices(n_channels, 1)]
        time_correlation = np.corrcoef(frame)

    if np.isfinite(time_correlation).all():
        eigenvalues = np.linalg.eigvalsh(time_correlation)
    else:
        eigenvalues = np.full(n_channels, np.nan)

    return np.concatenate([bands.band_features(frame, sampling_frequency).ravel(), entropy,
                           np.log10(frame.var(axis=1) + 1e-3), spectrum_correlation, eigenvalues])


def extract_minute_features_for_segment(segment, feature_length_seconds=60):
    """
    Calculates the features of each frame of a segment.
    :param segment: The Segment object.
    :param feature_length_seconds: The length of each frame in seconds.
    :return: A dict from the index of each frame to its features.
    """
    data = np.asarray(segment.get_data(), dtype=float)
    frequency = segment.get_sampling_frequency()
    samples = int(feature_length_seconds * frequency)
    starts = [int(i * feature_length_seconds * frequency)
              for i in range(int(segment.get_duration() / feature_length_seconds))]
    return {i: minute_features(data[:, start:start + samples], frequency).tolist() for i, start in enumerate(starts)}


def extract_clip_features_for_segment(segment, window_size=15):
    """
    Calculates features of the whole segment from the log power of each band in windows of *window_size* seconds.
    :return: A dict with a single row: the SD over time of each band and of the total power for each channel, the
             correlation of the bands over time for each pair of channels, and the mean of each band and of the total
             power over the channels.
    """
    data = np.asarray(segment.get_data(), dtype=float)
    frequency = segment.get_sampling_frequency()
    samples = int(window_size * frequency)
    starts = [int(i * window_size * frequency) for i in range(round(segment.get_duration() / window_size))]
    windows = np.stack([data[:, start:start + samples] for start in starts])

    magnitude, frequencies = used_magnitudes(windows, frequency)
    power = magnitude**2 / samples
    power = np.stack([power[..., (frequencies >= low) & (frequencies < high)].sum(axis=-1)
                      for low, high in bands.BANDS.values()] + [power.sum(axis=-1)], axis=-1)
    log_power = np.log10(power + 1e-6)  # The shape is (windows, channels, bands and total)

    only_bands = log_power[..., :-1]
    change = (only_bands - only_bands.mean(axis=0)) / (only_bands.std(axis=0) + 1e-9)
    change = change.transpose(1, 0, 2).reshape(len(data), -1)
    with np.errstate(divide='ignore', invalid='ignore'):  # A constant channel gives nan
        correlation = np.corrcoef(change)[np.triu_indices(len(data), 1)]

    return {0: np.concatenate([log_power.std(axis=0).ravel(), correlation,
                               np.log10(power.mean(axis=1) + 1e-6).mean(axis=0)]).tolist()}
