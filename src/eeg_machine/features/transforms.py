# Original Author: Michael Hills, https://github.com/MichaelHills

import numpy as np
import logging

from scipy import signal
from scipy.signal import resample, filtfilt, iirfilter, lfilter, butter

from sklearn import preprocessing

transforms_logger = logging.getLogger(__name__)


# NOTE(ar): All transforms take in data of the shape (NUM_CHANNELS, NUM_FEATURES)
# Although some have been written work on the last axis and may work on any-dimension data.

class Filter:
    """
    Apply pre-processing filters
    """

    def __init__(self, sample_rate):
        self.sample_rate = sample_rate
        self.nyq = 0.5 * sample_rate

    def apply_ellip_filter(self, data, order, cutoff, btype):
        ripple = 3
        attenuation = 50
        cutoff /= self.nyq
        b, a = iirfilter(N=order, Wn=cutoff, rp=ripple, rs=attenuation, btype=btype, ftype='ellip')
        return lfilter(b, a, data, axis=0)

    def apply_butter_filter(self, data, order, cutoff, btype):
        cutoff /= self.nyq
        b, a = butter(N=order, Wn=cutoff, btype=btype)
        return filtfilt(b, a, data, axis=1)

    def apply(self, data):
        # 49-51Hz 12th order bandstop filter to remove power line noise
        band_low = 49.0
        band_high = 51.0
        data = self.apply_ellip_filter(
            data, order=12, cutoff=np.array([band_low, band_high]),
            btype='bandstop')

        # 120Hz 1st order low-pass filter
        low = 120.0
        data = self.apply_ellip_filter(
            data, order=1, cutoff=low, btype='lowpass')

        # 0.5Hz 5th-order high-pass filter to remove dc component
        high = 0.5
        data = self.apply_ellip_filter(
            data, order=5, cutoff=high, btype='highpass')

        return data


class FFT:
    """
    Apply Fast Fourier Transform to the last axis.
    """

    def get_name(self):
        return "fft"

    def apply(self, data):
        axis = data.ndim - 1
        return np.fft.rfft(data, axis=axis)


class Slice:
    """
    Take a slice of the data on the last axis.
    e.g. Slice(1, 48) works like a normal Python slice, that is 1-47 will be taken
    """

    def __init__(self, start, end):
        self.start = start
        self.end = end

    def get_name(self):
        return "slice%d-%d" % (self.start, self.end)

    def apply(self, data):
        s = [slice(None), ] * data.ndim
        s[-1] = slice(self.start, self.end)
        return data[tuple(s)]


class Magnitude:
    """
    Take magnitudes of Complex data
    """

    def get_name(self):
        return "mag"

    def apply(self, data):
        return np.absolute(data)


class MagnitudeAndPhase:
    """
    Take the magnitudes and phases of complex data and append them together.
    """

    def get_name(self):
        return "magphase"

    def apply(self, data):
        magnitudes = np.absolute(data)
        phases = np.angle(data)
        return np.concatenate((magnitudes, phases), axis=1)


class Log10:
    """
    Apply Log10
    """

    def get_name(self):
        return "log10"

    def apply(self, data):
        # 10.0 * log10(re * re + im * im)
        indices = np.where(data <= 0)
        data[indices] = np.max(data)
        data[indices] = (np.min(data) * 0.1)
        return np.log10(data)


class Stats:
    """
    Subtract the mean, then take (min, max, standard_deviation) for each channel.
    """

    def get_name(self):
        return "stats"

    def apply(self, data):
        # data[ch][dim]
        shape = data.shape
        out = np.empty((shape[0], 3))
        for i in range(len(data)):
            ch_data = data[i]
            ch_data = data[i] - np.mean(ch_data)
            outi = out[i]
            outi[0] = np.std(ch_data)
            outi[1] = np.min(ch_data)
            outi[2] = np.max(ch_data)

        return out


class Resample:
    """
    Resample time-series data.
    """

    def __init__(self, sample_rate):
        self.f = sample_rate

    def get_name(self):
        return "resample%d" % self.f

    def apply(self, data):
        axis = data.ndim - 1
        if data.shape[-1] > self.f:
            return resample(data, self.f, axis=axis)
        return data


class ResampleHanning:
    """
    Resample time-series data using a Hanning window
    """

    def __init__(self, sample_rate):
        self.f = sample_rate

    def get_name(self):
        return "resample%dhanning" % self.f

    def apply(self, data):
        axis = data.ndim - 1
        out = resample(data, self.f, axis=axis, window=signal.windows.hann(M=data.shape[axis]))
        return out


class UnitScale:
    """
    Scale across the last axis.
    """

    def __init__(self):
        pass

    @staticmethod
    def get_name():
        return 'unit-scale'

    @staticmethod
    def apply(data):
        return preprocessing.scale(data, axis=data.ndim - 1)


class UnitScaleFeat:
    """
    Scale across the second axis. For data of the shape (channels, features) this is the same as UnitScale.
    """

    def __init__(self):
        pass

    @staticmethod
    def get_name():
        return 'unit-scale-feat'

    @staticmethod
    def apply(data):
        return preprocessing.scale(data, axis=1)


class CorrelationMatrix:
    """
    Calculate correlation coefficients matrix across all EEG channels.
    """

    def __init__(self):
        pass

    @staticmethod
    def get_name():
        return 'corr-mat'

    @staticmethod
    def apply(data):
        return np.corrcoef(data)


class Eigenvalues:
    """
    Take eigenvalues of a matrix, and sort them by magnitude in order to
    make them useful as features (as they have no inherent order).
    """

    def __init__(self):
        pass

    @staticmethod
    def get_name():
        return 'eigenvalues'

    @staticmethod
    def apply(data):
        if np.isnan(data).any():
            return np.full(len(data), np.nan)  # A channel without variation has no correlation, and eig needs numbers
        w, v = np.linalg.eig(data)
        w = np.absolute(w)
        w.sort()
        return w


def upper_right_triangle(matrix):
    """Returns the values above the diagonal of a matrix, row by row."""
    return matrix[np.triu_indices(matrix.shape[0], 1)]


def correlation_features(data, scale_option, with_corr, with_eigen):
    """
    Calculates the correlation coefficients between the channels and the eigenvalues of the correlation matrix.
    :param data: An array of the shape (channels, values).
    :param scale_option: 'usf' or 'us' to scale each channel first, or 'none'.
    :param with_corr: If True, the correlation coefficients are included.
    :param with_eigen: If True, the eigenvalues are included.
    :return: A 1d array with the selected features.
    """
    if scale_option == 'usf':
        data = UnitScaleFeat().apply(data)
    elif scale_option == 'us':
        data = UnitScale().apply(data)

    correlations = CorrelationMatrix().apply(data)

    features = []
    if with_corr:
        features.append(upper_right_triangle(correlations))
    if with_eigen:
        features.append(Eigenvalues().apply(correlations))
    return np.concatenate(features)


def average_per_hz(magnitudes, frequencies, start, end):
    """
    Averages FFT magnitudes into bands of 1 Hz, so that the bands don't depend on the length of the window.
    :param magnitudes: An array with the FFT bins on the last axis.
    :param frequencies: The frequency in Hz of each FFT bin.
    :param start: The start in Hz of the first band.
    :param end: The end in Hz of the last band.
    :return: An array with *end* - *start* bands on the last axis.
    """
    band_of_bin = np.floor(np.round(frequencies, 6))  # Rounding keeps e.g. 2.9999999 Hz out of the 2 Hz band
    bands = []
    for hz in range(start, end):
        in_band = band_of_bin == hz
        if not in_band.any():
            raise ValueError("No FFT bins at {} Hz: the window or the sampling frequency is too small".format(hz))
        bands.append(magnitudes[..., in_band].mean(axis=-1))
    return np.stack(bands, axis=-1)


class FreqCorrelation:
    """
    Correlation in the frequency domain. First take the FFT magnitudes from start to end Hz in bands of 1 Hz,
    then calculate correlation co-efficients on the FFT output, followed by calculating
    eigenvalues on the correlation co-efficients matrix.

    The output features are (upper_right_diagonal(correlation_coefficients), eigenvalues, fft)

    Features can be selected/omitted using the constructor arguments.
    """

    def __init__(self, start, end, scale_option, sample_rate, with_fft=False, with_corr=True, with_eigen=True):
        self.start = start
        self.end = end
        self.scale_option = scale_option
        self.sample_rate = sample_rate
        self.with_fft = with_fft
        self.with_corr = with_corr
        self.with_eigen = with_eigen
        assert scale_option in ('us', 'usf', 'none')
        assert with_corr or with_eigen

        transforms_logger.debug(self.get_name())

    def get_name(self):
        selections = []
        if not self.with_corr:
            selections.append('nocorr')
        if not self.with_eigen:
            selections.append('noeig')
        if len(selections) > 0:
            selection_str = '-' + '-'.join(selections)
        else:
            selection_str = ''
        return 'freq-correlation-%d-%d-%s-%s%s' % (self.start, self.end, 'withfft' if self.with_fft else 'nofft',
                                                   self.scale_option, selection_str)

    def apply(self, data):
        frequencies = np.fft.rfftfreq(data.shape[-1], 1 / self.sample_rate)
        magnitudes = Magnitude().apply(FFT().apply(data))
        bands = Log10().apply(average_per_hz(magnitudes, frequencies, self.start, self.end))

        features = correlation_features(bands, self.scale_option, self.with_corr, self.with_eigen)
        if self.with_fft:
            features = np.concatenate((features, bands.ravel()))
        return features


class TimeCorrelation:
    """
    Correlation in the time domain. Calculate correlation co-efficients followed by calculating eigenvalues on the
    correlation co-efficients matrix. The data isn't downsampled: max_hz is only used in the name.

    The output features are (upper_right_diagonal(correlation_coefficients), eigenvalues)

    Features can be selected/omitted using the constructor arguments.
    """

    def __init__(self, max_hz, scale_option, with_corr=True, with_eigen=True):
        self.max_hz = max_hz
        self.scale_option = scale_option
        self.with_corr = with_corr
        self.with_eigen = with_eigen
        assert scale_option in ('us', 'usf', 'none')
        assert with_corr or with_eigen

        transforms_logger.debug(self.get_name())

    def get_name(self):
        selections = []
        if not self.with_corr:
            selections.append('nocorr')
        if not self.with_eigen:
            selections.append('noeig')
        if len(selections) > 0:
            selection_str = '-' + '-'.join(selections)
        else:
            selection_str = ''
        return 'time-correlation-r%d-%s%s' % (self.max_hz, self.scale_option, selection_str)

    def apply(self, data):
        # So that correlation matrix calculation doesn't crash
        for ch in data:
            if np.all(ch == 0.0):
                ch[-1] += 0.00001

        return correlation_features(data, self.scale_option, self.with_corr, self.with_eigen)


class TimeFreqCorrelation:
    """
    Combines time and frequency correlation, taking both correlation coefficients and eigenvalues.
    """

    def __init__(self, start, end, max_hz, scale_option, sample_rate):
        self.start = start
        self.end = end
        self.max_hz = max_hz
        self.scale_option = scale_option
        self.sample_rate = sample_rate
        assert scale_option in ('us', 'usf', 'none')

    def get_name(self):
        return 'time-freq-correlation-%d-%d-r%d-%s' % (self.start, self.end, self.max_hz, self.scale_option)

    def apply(self, data):
        data1 = TimeCorrelation(self.max_hz, self.scale_option).apply(data)
        data2 = FreqCorrelation(self.start, self.end, self.scale_option, self.sample_rate).apply(data)
        assert data1.ndim == data2.ndim
        return np.concatenate((data1, data2), axis=data1.ndim - 1)


class FFTWithTimeFreqCorrelation(object):
    """
    Combines FFT with time and frequency correlation, taking both correlation coefficients and eigenvalues.
    """

    def __init__(self, start, end, max_hz, scale_option, sample_rate):
        self.start = start
        self.end = end
        self.max_hz = max_hz
        self.scale_option = scale_option
        self.sample_rate = sample_rate

    def get_name(self):
        return 'fft-with-time-freq-corr-%d-%d-r%d-%s' % (self.start, self.end, self.max_hz, self.scale_option)

    def apply(self, data):
        data1 = TimeCorrelation(self.max_hz, self.scale_option).apply(data)
        data2 = FreqCorrelation(self.start, self.end, self.scale_option, self.sample_rate, with_fft=True).apply(data)
        assert data1.ndim == data2.ndim
        return np.concatenate((data1, data2), axis=data1.ndim - 1)


class FilteredFFTWithTFCorrelation(FFTWithTimeFreqCorrelation):
    """Applies the filters in Filter before FFTWithTimeFreqCorrelation."""

    def __init__(self, start, end, max_hz, scale_option, sample_rate):
        super(FilteredFFTWithTFCorrelation, self).__init__(start, end, max_hz, scale_option, sample_rate)

    def apply(self, data):
        data = Filter(self.sample_rate).apply(data)
        return super(FilteredFFTWithTFCorrelation, self).apply(data)
