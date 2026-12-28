"""
Module for extracting four families of features that look at relations within the signal, one row per minute:
memory:   how long each channel remembers its past
spikes:   how many spikes each channel has, and how many channels have them at the same time
lags:     which channels run ahead of the others
coupling: which bands of a channel become stronger and weaker together
"""

# Libs
import numpy as np
import scipy.signal

MEMORY_LAGS = (1, 2, 4, 8, 16, 32, 64)  # In samples
COUPLING_BANDS_HZ = ((1, 4), (4, 8), (8, 15), (15, 30), (30, 70), (70, 170))
MAINS_HZ = (60, 120, 180)


def load_signal(segment):
    """
    Returns the signal and its sampling frequency. The patients were recorded at 5000 Hz and are resampled to 400 Hz, close
    to the dogs.
    """
    data = np.asarray(segment.get_data(), dtype=float)
    frequency = segment.get_sampling_frequency()
    if frequency > 1000:
        return scipy.signal.resample_poly(data, 2, 25, axis=1), frequency * 2 / 25
    return data, frequency


def minute_starts(n_samples, frequency):
    """The first sample of each minute. The last one starts earlier if the segment is a little too short."""
    n_minutes = round(n_samples / frequency / 60)
    starts = (np.arange(n_minutes) * 60 * frequency).astype(int)
    return np.minimum(starts, n_samples - int(60 * frequency))


def cut_minutes(data, frequency):
    """Cuts the signal into an array of the shape (minutes, channels, samples)."""
    samples = int(60 * frequency)
    return np.stack([data[:, start:start + samples] for start in minute_starts(data.shape[1], frequency)])


def cut_windows(data, length, step):
    """Cuts the last axis into windows. The number of the window becomes the second to last axis."""
    return np.lib.stride_tricks.sliding_window_view(data, length, axis=-1)[..., ::step, :]


def to_rows(features):
    """Flattens the features of each minute. Returns a dict from the index of each minute to its features."""
    features = np.reshape(features, (len(features), -1))
    return {i: np.where(np.isfinite(row), row, np.nan).tolist() for i, row in enumerate(features)}


def slope(y, x):
    """The slope of a line fitted to *y*, along the last axis."""
    x = x - x.mean()
    return ((y - y.mean(axis=-1, keepdims=True)) * x).sum(axis=-1) / (x**2).sum()


def fisher(correlations):
    """Fisher's transformation, which spreads out the correlations close to 1 and -1."""
    return np.arctanh(np.clip(correlations, -0.999, 0.999))


def log_width(autocorrelation):
    """The log of the lag at which the autocorrelation falls to half, interpolated between two samples."""
    below = autocorrelation < 0.5
    after = np.where(below.any(axis=-1), below.argmax(axis=-1), autocorrelation.shape[-1] - 1)[..., None]
    value_before = np.take_along_axis(autocorrelation, after - 1, axis=-1)
    value_after = np.take_along_axis(autocorrelation, after, axis=-1)
    part = np.clip((value_before - 0.5) / (value_before - value_after + 1e-12), 0, 1)
    return np.log10(np.maximum(after - 1 + part, 0.1))[..., 0]


def prediction_errors(autocorrelation, orders=(1, 5, 9)):
    """
    The log error of predicting each sample from the previous ones, relative to the variance. One value for each number of
    previous samples in *orders*, calculated with the Levinson-Durbin recursion.
    """
    error = np.ones(autocorrelation.shape[:-1])
    coefficients = np.zeros((*error.shape, max(orders) + 1))
    coefficients[..., 0] = 1
    errors = []
    for order in range(1, max(orders) + 1):
        reflection = -(coefficients[..., :order] * autocorrelation[..., order:0:-1]).sum(axis=-1) / error
        updated = coefficients.copy()
        updated[..., 1:order + 1] += reflection[..., None] * coefficients[..., order - 1::-1]
        coefficients = updated
        error = error * (1 - reflection**2)
        if order in orders:
            errors.append(np.log10(np.maximum(error, 1e-9)))
    return errors


def memory_features(data, frequency):
    """
    Calculates how each channel depends on its own past.
    :param data: An array with the samples on the last axis.
    :param frequency: The sampling frequency in Hz.
    :return: An array with 15 features on the last axis: the autocorrelation at each of MEMORY_LAGS, the log width of the
             autocorrelation, three prediction errors, the Hurst exponent, the Higuchi fractal dimension, the log rate of
             changes of direction and the SD of the log power of windows of 1 s.
    """
    data = data - data.mean(axis=-1, keepdims=True)
    # Twice the length, so that the end of the signal isn't compared with its start
    power = np.abs(np.fft.rfft(data, 2 * data.shape[-1]))**2
    autocorrelation = np.fft.irfft(power)[..., :2000]
    autocorrelation = autocorrelation / autocorrelation[..., :1]

    features = [autocorrelation[..., lag] for lag in MEMORY_LAGS]
    features.append(log_width(autocorrelation))
    features.extend(prediction_errors(autocorrelation))

    walk = data.cumsum(axis=-1)
    steps = 2**np.arange(3, 11)
    spread = np.stack([(walk[..., step:] - walk[..., :-step]).std(axis=-1) for step in steps], axis=-1)
    features.append(slope(np.log(spread), np.log(steps)))

    steps = np.arange(1, 9)
    length = np.stack([np.abs(data[..., step:] - data[..., :-step]).mean(axis=-1) / step**2 for step in steps], axis=-1)
    features.append(-slope(np.log(length), np.log(steps)))

    changes = np.diff(data)
    features.append(np.log10((changes[..., 1:] * changes[..., :-1] < 0).mean(axis=-1) + 1e-4))
    seconds = cut_windows(data, int(frequency), int(frequency))
    features.append(np.log(seconds.var(axis=-1) + 1e-12).std(axis=-1))
    return np.stack(features, axis=-1)


def spike_features(data, frequency):
    """
    Counts the spikes: peaks between 10 and 60 Hz of at least 6 times the median amplitude of the channel.
    :param data: The whole signal, an array of the shape (channels, samples).
    :param frequency: The sampling frequency in Hz.
    :return: An array with one row per minute. It has 4 features of each channel (log number of spikes, log number of
             spikes above 10 times the median, mean log height and the share of spikes less than 1 s after the one
             before), the mean share of channels in the moments with a spike, and the log number of moments in which at
             least a quarter of the channels have one. A moment is 0.1 s long.
    """
    n_channels = len(data)
    samples = int(60 * frequency)
    starts = minute_starts(data.shape[1], frequency)
    band = scipy.signal.butter(3, (10, 60), 'bandpass', fs=frequency, output='sos')
    amplitude = np.abs(scipy.signal.sosfiltfilt(band, data))
    amplitude = amplitude / np.median(amplitude, axis=-1, keepdims=True)

    features = np.zeros((len(starts), n_channels, 4))
    has_spike = np.zeros((len(starts), n_channels, 600), dtype=bool)
    for channel in range(n_channels):
        peaks, properties = scipy.signal.find_peaks(amplitude[channel], height=6, distance=max(int(0.1 * frequency), 1))
        heights = properties['peak_heights']
        seconds_since_last = np.diff(peaks, prepend=-np.inf) / frequency
        minute_of_peak = np.searchsorted(starts, peaks, side='right') - 1
        in_minute = peaks - starts[minute_of_peak] < samples
        for minute, start in enumerate(starts):
            used = (minute_of_peak == minute) & in_minute
            if used.any():
                features[minute, channel] = (np.log1p(used.sum()), np.log1p((heights[used] > 10).sum()),
                                             np.log10(heights[used]).mean(), (seconds_since_last[used] < 1).mean())
            else:
                features[minute, channel] = (0, 0, np.log10(6), 0)
            moments = ((peaks[used] - start) / frequency * 10).astype(int)
            has_spike[minute, channel, np.minimum(moments, 599)] = True

    n_together = has_spike.sum(axis=1)
    mean_together = n_together.sum(axis=1) / np.maximum((n_together > 0).sum(axis=1), 1)
    return np.column_stack([features.reshape(len(starts), -1), mean_together / n_channels,
                            np.log1p((n_together >= n_channels / 4).sum(axis=1))])


def lag_features(minute, frequency):
    """
    Compares each pair of channels at lags up to 0.25 s, between 1 and 50 Hz.
    :param minute: An array of the shape (channels, samples).
    :param frequency: The sampling frequency in Hz.
    :return: An array with the largest correlation of each pair, the asymmetry between positive and negative lags of each
             pair, and the mean asymmetry of each channel, that is how much it runs ahead of the others.
    """
    n_channels = len(minute)
    samples = int(5 * frequency)
    windows = cut_windows(minute, samples, samples)
    windows = (windows - windows.mean(axis=-1, keepdims=True)) * np.hanning(samples)
    spectra = np.fft.rfft(windows, 2 * samples)
    frequencies = np.fft.rfftfreq(2 * samples, 1 / frequency)
    spectra[..., (frequencies < 1) | (frequencies > 50)] = 0

    cross_spectra = np.einsum('iwf,jwf->ijf', spectra, spectra.conj(), optimize=True)
    power = np.einsum('iif->i', cross_spectra).real
    first, second = np.triu_indices(n_channels, 1)
    # The power has only half of the spectrum, irfft uses both halves
    scale = samples / np.sqrt(power[first] * power[second])
    correlation = np.fft.irfft(cross_spectra[first, second], 2 * samples) * scale[:, None]

    last_lag = int(0.25 * frequency)
    positive, negative = correlation[:, 1:last_lag + 1], correlation[:, -last_lag:]
    largest = np.abs(np.column_stack([correlation[:, 0], positive, negative])).max(axis=1)
    positive, negative = (positive**2).sum(axis=1), (negative**2).sum(axis=1)
    asymmetry = (negative - positive) / (positive + negative + 1e-12)

    lead = np.zeros((n_channels, n_channels))
    lead[first, second] = asymmetry
    lead[second, first] = -asymmetry
    return np.concatenate([fisher(largest), asymmetry, lead.sum(axis=1) / (n_channels - 1)])


def coupling_features(data, frequency):
    """
    Calculates the correlation over time between the log powers of each pair of bands, within each channel.
    :param data: An array with the samples on the last axis.
    :param frequency: The sampling frequency in Hz.
    :return: An array with the 15 pairs of bands on the last axis.
    """
    samples = int(2 * frequency)
    windows = cut_windows(data, samples, samples // 2)
    windows = (windows - windows.mean(axis=-1, keepdims=True)) * np.hanning(samples)
    power = np.abs(np.fft.rfft(windows))**2
    frequencies = np.fft.rfftfreq(samples, 1 / frequency)
    used = np.all([np.abs(frequencies - mains) >= 3 for mains in MAINS_HZ], axis=0)

    log_power = np.log(np.stack([power[..., (frequencies >= low) & (frequencies < high) & used].sum(axis=-1)
                                 for low, high in COUPLING_BANDS_HZ], axis=-2) + 1e-9)
    log_power = log_power - log_power.mean(axis=-1, keepdims=True)
    log_power = log_power / (np.sqrt((log_power**2).sum(axis=-1, keepdims=True)) + 1e-12)
    correlation = log_power @ log_power.swapaxes(-1, -2)
    return fisher(correlation[..., *np.triu_indices(len(COUPLING_BANDS_HZ), 1)])


def half_rate_minutes(segment):
    """Returns the minutes of a segment at half the sampling frequency, and that frequency."""
    data, frequency = load_signal(segment)
    return scipy.signal.resample_poly(cut_minutes(data, frequency), 1, 2, axis=-1), frequency / 2


def extract_memory_features_for_segment(segment):
    """Calculates memory_features for each minute and channel of a segment."""
    with np.errstate(divide='ignore', invalid='ignore'):  # A constant channel gives nan
        return to_rows(memory_features(*half_rate_minutes(segment)))


def extract_spike_features_for_segment(segment):
    """Calculates spike_features of a segment."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return to_rows(spike_features(*load_signal(segment)))


def extract_lag_features_for_segment(segment):
    """Calculates lag_features for each minute of a segment."""
    minutes, frequency = half_rate_minutes(segment)
    with np.errstate(divide='ignore', invalid='ignore'):
        return to_rows([lag_features(minute, frequency) for minute in minutes])


def extract_coupling_features_for_segment(segment):
    """Calculates coupling_features for each minute and channel of a segment."""
    data, frequency = load_signal(segment)
    return to_rows(coupling_features(cut_minutes(data, frequency), frequency))
