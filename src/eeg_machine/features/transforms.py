"""
The calculations behind the fft features. All of them take an array with one row per channel.
"""
import numpy as np
from sklearn import preprocessing


def fft_and_correlations(data, sampling_frequency, start, end):
    """
    The correlations between the channels, the same between their spectra, and the spectra. The correlations come with the
    eigenvalues of their matrix.
    :param data: The samples of a window. A channel with only zeros is changed in place.
    :param start: The start in Hz of the first band of the spectra.
    :param end: The end in Hz of the last band.
    :return: A 1d array.
    """
    for channel in data:
        if np.all(channel == 0.0):
            channel[-1] += 0.00001  # The correlation of a constant is undefined

    frequencies = np.fft.rfftfreq(data.shape[-1], 1 / sampling_frequency)
    magnitudes = np.absolute(np.fft.rfft(data, axis=-1))
    bands = log10(average_per_hz(magnitudes, frequencies, start, end))
    return np.concatenate((correlation_features(data), correlation_features(bands), bands.ravel()))


def log10(values):
    """The logarithm, where a value of 0 counts as a tenth of the smallest other value."""
    zeros = values <= 0
    values[zeros] = np.max(values)
    values[zeros] = np.min(values) * 0.1
    return np.log10(values)


def correlation_features(data):
    """The correlation of each pair of rows, followed by the eigenvalues of the correlation matrix."""
    correlations = np.corrcoef(preprocessing.scale(data, axis=1))
    return np.concatenate((correlations[np.triu_indices(len(data), 1)], sorted_eigenvalues(correlations)))


def sorted_eigenvalues(matrix):
    """The absolute eigenvalues from the smallest to the largest, because they have no order of their own."""
    if np.isnan(matrix).any():
        return np.full(len(matrix), np.nan)  # A constant channel has no correlation, and eig only takes numbers
    return np.sort(np.absolute(np.linalg.eig(matrix)[0]))


def average_per_hz(magnitudes, frequencies, start, end):
    """
    Averages FFT magnitudes into bands of 1 Hz, so that the number of bands doesn't depend on the length of the window.
    :param magnitudes: An array with the FFT bins on the last axis.
    :param frequencies: The frequency in Hz of each bin.
    :param start: The start in Hz of the first band.
    :param end: The end in Hz of the last band.
    :return: An array with *end* - *start* bands on the last axis.
    """
    band_of_bin = np.floor(np.round(frequencies, 6))  # Without rounding, 2.9999999 Hz would be in the band of 2 Hz
    bands = []
    for hz in range(start, end):
        in_band = band_of_bin == hz
        if not in_band.any():
            raise ValueError("No FFT bins at {} Hz: the window or the sampling frequency is too small".format(hz))
        bands.append(magnitudes[..., in_band].mean(axis=-1))
    return np.stack(bands, axis=-1)
