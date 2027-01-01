"""
Features of whole minutes: the shape of the signal and its spectrum, and how the channels relate to each other. The
slow_loud_fast features are slow waves, the loudness and fast waves, which the bands features leave out.
"""

import numpy as np

from eeg_machine.features import bands

BAND_EDGES_HZ = (0.1, 4, 8, 12, 30, 70, 180)
SPECTRAL_EDGE_HZ = 40

SLOW_BANDS_HZ = ((0.03, 0.1), (0.1, 0.3), (0.3, 1))
FAST_BANDS_HZ = ((180, 300), (300, 500), (500, 1000), (1000, 2000))


def correlations(data):
    """The correlations between the rows of *data*. They are 0 if a row is constant."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.nan_to_num(np.corrcoef(data), nan=0, posinf=0, neginf=0)


def signal_descriptors(frame, sampling_frequency):
    """
    Calculates the descriptors of one frame.
    :param frame: An array of the shape (channels, samples).
    :param sampling_frequency: The sampling frequency in Hz.
    :return: An array with, in this order: the eigenvalues of the correlations between the channels, the skewness, the
             kurtosis and the entropy over the octaves of each channel, the correlation between the octave spectra of
             each pair of channels, the variance, mobility and complexity of each channel, the share of each band for
             each channel, and the spectral edge of each channel.
    """
    n_channels, n_samples = frame.shape
    seconds = n_samples / sampling_frequency
    centered = frame - frame.mean(axis=1, keepdims=True)
    slope = np.diff(frame, axis=1)
    curvature = np.diff(slope, axis=1)

    # The shares of the amplitude. Every frequency except 0 and the highest one stands for two values of the full FFT
    magnitude = np.abs(np.fft.rfft(frame))
    magnitude[:, 0] = 0
    total = 2 * magnitude.sum(axis=1)
    if n_samples % 2 == 0:
        total -= magnitude[:, -1]

    with np.errstate(divide='ignore', invalid='ignore'):  # A constant channel gives nan
        share = magnitude / total[:, None]

        octaves = []
        end = n_samples // 2
        for _ in range(int(np.log2(end))):
            octaves.append(2 * share[:, end // 2:end].sum(axis=1))
            end //= 2
        octaves = np.stack(octaves[::-1], axis=1)
        entropy = -(octaves * np.log(octaves)).sum(axis=1)

        edges = [round(seconds * hz) for hz in BAND_EDGES_HZ]
        band_share = np.stack([2 * share[:, low:high + 1].sum(axis=1) for low, high in zip(edges, edges[1:])], axis=1)

        # The frequency with half of the amplitude below SPECTRAL_EDGE_HZ on each side
        last = round(seconds * SPECTRAL_EDGE_HZ)
        cumulative = share[:, :last + 1].cumsum(axis=1)
        spectral_edge = np.abs(cumulative - cumulative[:, -1:] / 2).argmin(axis=1) / last * SPECTRAL_EDGE_HZ

        deviation = centered.std(axis=1)
        mobility = slope.std(axis=1) / deviation
        complexity = curvature.std(axis=1) / slope.std(axis=1) / mobility
        skewness = (centered**3).mean(axis=1) / deviation**3
        kurtosis = (centered**4).mean(axis=1) / deviation**4

    return np.concatenate([np.linalg.eigvalsh(correlations(frame)), skewness, kurtosis, entropy,
                           correlations(octaves)[np.triu_indices(n_channels, 1)], frame.var(axis=1), mobility,
                           complexity, band_share.ravel(), spectral_edge])


def slow_loud_fast_features(frame, sampling_frequency):
    """
    Calculates what the bands features leave out: slow waves, the loudness and, if the sampling frequency is high enough,
    fast waves.
    :param frame: An array of the shape (channels, samples).
    :param sampling_frequency: The sampling frequency in Hz.
    :return: An array with the log power of the slow bands, the log variance and the log power of the fast bands. The
             powers are relative to the one of 1 to 180 Hz. Each band has the values of all channels.
    """
    centered = frame - frame.mean(axis=1, keepdims=True)
    frequencies = np.fft.rfftfreq(frame.shape[1], 1 / sampling_frequency)
    power = np.abs(np.fft.rfft(centered * np.hanning(frame.shape[1])))**2
    mains = 60 * np.round(frequencies / 60)  # The closest multiple of 60 Hz. Below 30 Hz it's 0, which isn't noise
    used = (np.abs(frequencies - mains) >= bands.MAINS_WIDTH) | (frequencies < 30)

    def band_power(low, high):
        return power[:, (frequencies >= low) & (frequencies < high) & used].sum(axis=1)

    with np.errstate(divide='ignore', invalid='ignore'):
        reference = band_power(1, 180)
        features = [np.log10(band_power(low, high) / reference) for low, high in SLOW_BANDS_HZ]
        features.append(np.log10(centered.var(axis=1) + 1e-3))
        if sampling_frequency > 4000:
            features.extend(np.log10(band_power(low, high) / reference) for low, high in FAST_BANDS_HZ)
    return np.concatenate(features)


def frame_features(segment, function):
    """Calculates *function* for each minute of a segment. Returns a dict from the index of each frame to its features."""
    data = np.asarray(segment.get_data(), dtype=float)
    n_frames = round(segment.get_duration() / 60)
    samples = data.shape[1] // n_frames  # Some segments are a little shorter than 10 minutes
    features = [function(data[:, i * samples:(i + 1) * samples], segment.get_sampling_frequency())
                for i in range(n_frames)]
    return {i: np.where(np.isfinite(values), values, np.nan).tolist() for i, values in enumerate(features)}


def extract_signal_descriptors_for_segment(segment):
    """Calculates signal_descriptors for each minute of a segment."""
    return frame_features(segment, signal_descriptors)


def extract_slow_loud_fast_features_for_segment(segment):
    """Calculates slow_loud_fast_features for each minute of a segment."""
    return frame_features(segment, slow_loud_fast_features)
