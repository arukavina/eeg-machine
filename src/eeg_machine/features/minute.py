"""
Module for extracting features of whole frames, usually one minute: the band features of bands.py for each channel, and how
the channels relate to each other. They suit linear models, see classification/bagged_ridge.py.
"""

# Libs
import numpy as np

# Own modules
from eeg_machine.datasets import segment as sg
from eeg_machine.features import bands, feature_extractor

# The limits in Hz of 9 bands, each twice as wide as the one before
OCTAVES = 180 / 2.0**np.arange(9, -1, -1)


def minute_features(frame, sampling_frequency):
    """
    Calculates the features of one frame.
    :param frame: An array of the shape (channels, samples).
    :param sampling_frequency: The sampling frequency in Hz.
    :return: An array with, in this order: the band features of each channel, the entropy over the octaves of each
             channel, the log variance of each channel, the correlation between the octave spectra of each pair of
             channels, and the eigenvalues of the correlation between the channels over time.
    """
    n_channels, n_samples = frame.shape
    frequencies = np.fft.rfftfreq(n_samples, 1 / sampling_frequency)
    used = (frequencies >= 0.3) & (frequencies < 180)
    for mains in bands.MAINS_HZ:
        used &= np.abs(frequencies - mains) >= bands.MAINS_WIDTH
    centered = frame - frame.mean(axis=1, keepdims=True)
    magnitude = np.abs(np.fft.rfft(centered * np.hanning(n_samples)))[:, used]
    frequencies = frequencies[used]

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


def extract_features(segment_paths, output_dir, window_size=None, normalize_signal=False,
                     stats_glob=sg.DEFAULT_STATS_GLOB, **kwargs):
    """
    Extracts the features of the segment files in *segment_paths* to csv files in *output_dir*. The frames aren't cut into
    windows and the signal is never normalized, so *window_size*, *normalize_signal* and *stats_glob* aren't used. See
    feature_extractor.extract for the other arguments.
    """
    feature_extractor.extract(segment_paths, extractor_function=extract_minute_features_for_segment,
                              output_dir=output_dir, normalize_signal=False, **kwargs)
