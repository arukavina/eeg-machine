"""Loads and normalizes the .mat files."""

import glob
import os.path

import numpy as np
import pandas as pd
import scipy.io
import scipy.signal
import scipy.stats
import logging

from eeg_machine.util import file_utils as fu

segment_logger = logging.getLogger(__name__)

# Where eeg-stats writes its files, relative to the current directory
DEFAULT_STATS_GLOB = os.path.join(fu.OUTPUT_DIR, 'statistics', '*.csv')


def load_segment(segment_path,
                 matlab_segment_format=True,
                 normalize_signal=False,
                 stats_directory=DEFAULT_STATS_GLOB,
                 resample_frequency=None,
                 subtract_channel_average=False):
    """
    Loads a segment and prepares its signal.
    :param matlab_segment_format: Whether to return a Segment or a DFSegment.
    :param normalize_signal: True uses the median and the median absolute deviation (MAD) of the subject, 'segment'
                             those of the segment itself.
    :param stats_directory: The statistics files of eeg-stats, as a glob pattern.
    :param resample_frequency: The new sampling frequency in Hz, or None to keep it.
    :param subtract_channel_average: Subtract the average of all channels from each channel first. Then the statistics
                                     must come from eeg-stats --subtract-channel-average.
    """
    segment_logger.info("Starting Load Segment")

    if normalize_signal not in (True, False, 'segment'):
        raise ValueError("normalize_signal must be True, False or 'segment', not {!r}".format(normalize_signal))

    if normalize_signal:
        segment = load_and_standardize(segment_path,
                                       stats_glob=None if normalize_signal == 'segment' else stats_directory,
                                       matlab_segment_format=matlab_segment_format,
                                       subtract_channel_average=subtract_channel_average)
    elif matlab_segment_format:
        segment_logger.info("Using Matlab Segment format")
        segment = Segment(segment_path)
    else:
        segment = DFSegment.from_mat_file(segment_path)

    if subtract_channel_average and not normalize_signal:
        segment.subtract_channel_average()
    if resample_frequency:
        segment.resample_frequency(resample_frequency)
    return segment


def load_and_standardize(mat_filename, stats_glob=DEFAULT_STATS_GLOB,
                         center_name='median', scale_name='mad', matlab_segment_format=True,
                         k=10, subtract_channel_average=False):
    """
    Loads a segment, centers and scales each channel and cuts off extreme values.
    :param stats_glob: The statistics files of eeg-stats. Exactly one must have the name of the subject in its path.
                       With None, the segment is normalized by its own median and MAD. That suits recordings that are
                       much louder than the rest, because the statistics of the subject would cut off almost everything.
    :param center_name: The metric in the statistics to subtract.
    :param scale_name: The metric to divide by.
    :param k: Values are cut off at this many times the scale.
    """
    if not matlab_segment_format:
        raise ValueError("Normalization is only supported with the matlab segment format")

    segment = Segment(mat_filename)
    if subtract_channel_average:
        segment.subtract_channel_average()
    if stats_glob is None:
        center = segment.median()
        scale = segment.mad(center)
    else:
        center, scale = load_subject_center_and_scale(mat_filename, stats_glob, center_name, scale_name)

    segment.center(center)
    segment.winsorize(scale, k=k)  # Before scaling, because the limit is a multiple of the scale
    segment.scale(scale)
    return segment


def load_subject_center_and_scale(mat_filename, stats_glob, center_name, scale_name):
    """
    Reads the center and the scale of each channel from the statistics of the subject, see load_and_standardize.
    :return: Two arrays of the shape (n_channels, 1).
    """
    from eeg_machine.features import basic_segment_statistics

    subject = fu.FileHelper.get_subject(mat_filename)
    stats_files = [filename for filename
                   in glob.glob(stats_glob)
                   if subject == fu.FileHelper.get_subject(filename)]
    if len(stats_files) != 1:
        raise ValueError("Can't determine which stats file to use"
                         " with the glob {} and the subject {}".format(stats_glob, subject))
    stats = basic_segment_statistics.read_stats(stats_files[0])
    center = basic_segment_statistics.get_subject_metric(stats, center_name)
    scale = basic_segment_statistics.get_subject_metric(stats, scale_name)
    return center, scale


def resample(data, frequency, new_frequency, axis):
    n_samples = int(data.shape[axis] * new_frequency / frequency)
    return scipy.signal.resample(data, n_samples, axis=axis)


class Segment:
    """A segment with the signal in a numpy array of the shape (channels, samples)."""

    def __init__(self, mat_filename):
        try:
            [(struct_name, shape, dtype)] = scipy.io.whosmat(mat_filename)
            if dtype != 'struct':
                raise ValueError("File {} does not contain a struct".format(mat_filename))

            self.filename = os.path.basename(mat_filename)
            self.dir_name = os.path.dirname(os.path.abspath(mat_filename))
            self.name = struct_name

            self.mat_struct = scipy.io.loadmat(mat_filename, struct_as_record=False, squeeze_me=True)[self.name]
            self.mat_struct.data = self.mat_struct.data.astype('float64')

            segment_logger.debug("Mat struct data example for struct: {} ({}):".format(self.name, self.filename))
            segment_logger.debug("Duration: {}".format(self.get_duration()))
            segment_logger.debug("Length Seconds: {}".format(self.get_length_sec()))
            segment_logger.debug("Samples: {}".format(self.get_n_samples()))
            segment_logger.debug("Sampling Frequency: {} Hz".format(self.get_sampling_frequency()))
            segment_logger.debug("Channel 0 data: {}".format(self.get_channel_data(0)))
            segment_logger.debug("Channels: {}".format(self.get_channels()))

        except ValueError as exception:
            segment_logger.info("Error when loading {}".format(mat_filename))
            raise exception

    def get_name(self):
        return self.name

    def get_filename(self):
        return self.filename

    def get_channels(self):
        """
        The last 15 characters of each name. The start is the same for all channels, only the end tells them apart.
        """
        return [channel[-15:] for channel in self.mat_struct.channels]

    def get_n_samples(self):
        return self.mat_struct.data.shape[1]

    def get_duration(self):
        """The length in seconds, calculated from the number of samples."""
        return self.get_n_samples() / self.get_sampling_frequency()

    def get_channel_data(self, channel, start_time=None, end_time=None):
        """
        The samples of a channel.
        :param channel: The name or the index of the channel.
        :param start_time: In seconds, by default the start of the segment.
        :param end_time: In seconds, by default the end of the segment.
        """
        if isinstance(channel, int):
            index = channel
        else:
            index = list(self.get_channels()).index(str(channel))

        if start_time is not None or end_time is not None:
            if start_time is None:
                start_index = 0
            else:
                start_index = int(np.floor(start_time * self.get_sampling_frequency()))

            if end_time is None:
                end_index = self.mat_struct.data.shape[1]
            else:
                end_index = int(np.ceil(end_time * self.get_sampling_frequency()))

            return self.get_data()[index][start_index:end_index]
        else:
            return self.get_data()[index]

    def get_data(self):
        return self.mat_struct.data

    def get_length_sec(self):
        return self.mat_struct.data_length_sec

    def get_sampling_frequency(self):
        return self.mat_struct.sampling_frequency

    def get_sequence(self):
        return self.mat_struct.sequence

    def resample_frequency(self, new_frequency):
        """Resamples the signal in place."""
        self.mat_struct.data = resample(self.mat_struct.data, self.get_sampling_frequency(), new_frequency, axis=1)
        self.mat_struct.sampling_frequency = new_frequency

    def winsorize(self, scale, k=5):
        """
        Cuts off the values that are more than *k* times the scale away from 0. The signal has to be centered already.
        :param scale: An array of the shape (n_channels, 1).
        """

        limits = k * scale
        outliers = np.abs(self.mat_struct.data) > limits
        limited = np.sign(self.mat_struct.data) * limits
        assert isinstance(limited, np.ndarray)
        self.mat_struct.data[outliers] = limited[outliers]

    def subtract_channel_average(self):
        """Removes what all channels have in common."""
        self.mat_struct.data = self.mat_struct.data - self.mat_struct.data.mean(axis=0)

    def center(self, center):
        self.mat_struct.data = self.mat_struct.data - center

    def scale(self, scale):
        if (scale <= 0).any():
            segment_logger.error("Scale vector contains 0s, scaling is not possible. {}".format(scale))
            raise ZeroDivisionError("0 or NAs found in Scale vector. Check statistics or change scale metric")

        self.mat_struct.data = self.mat_struct.data / scale

    def mean(self):
        return np.mean(self.mat_struct.data, axis=1)[:, np.newaxis]

    def median(self):
        return np.median(self.mat_struct.data, axis=1)[:, np.newaxis]

    def mad(self, median=None):
        """
        The median absolute deviation of each channel, scaled so that it's close to the SD for a normal distribution.
        """

        c = scipy.stats.norm.ppf(3 / 4)
        if median is None:
            subject_median = self.median()
        else:
            subject_median = median
        median_residuals = self.mat_struct.data - subject_median
        mad = np.median(np.abs(median_residuals), axis=1)[:, np.newaxis]
        return mad / c

class DFSegment(object):
    """A segment with the signal in a DataFrame, one column per channel. eeg-stats uses it."""
    def __init__(self, sampling_frequency, dataframe):
        self.sampling_frequency = sampling_frequency
        self.dataframe = dataframe

    def get_channels(self):
        return self.dataframe.columns

    def get_n_samples(self):
        return len(self.dataframe)

    def get_duration(self):
        """The length in seconds."""
        return self.get_n_samples() / self.get_sampling_frequency()

    def get_channel_data(self, channel, start_time=None, end_time=None):
        """See Segment.get_channel_data."""
        if isinstance(channel, int):
            channel_index = self.get_channels()[channel]
        else:
            channel_index = channel

        if start_time is None and end_time is None:
            return self.dataframe.loc[:, channel_index]
        else:
            if start_time is None:
                start_index = 0
            else:
                start_index = int(np.floor(start_time * self.get_sampling_frequency()))

            if end_time is None:
                end_index = self.get_n_samples()
            else:
                end_index = int(np.ceil(end_time * self.get_sampling_frequency()))
            return self.dataframe[channel_index].iloc[start_index:end_index]

    def get_data(self, start_time=None, end_time=None):
        if start_time is None and end_time is None:
            return self.dataframe.transpose()
        else:
            if start_time is None:
                start_index = 0
            else:
                start_index = int(np.floor(start_time * self.get_sampling_frequency()))

            if end_time is None:
                end_index = self.get_n_samples()
            else:
                end_index = int(np.ceil(end_time * self.get_sampling_frequency()))
            return self.dataframe.iloc[start_index:end_index].transpose()

    def get_length_sec(self):
        return self.get_duration()

    def get_sampling_frequency(self):
        return self.sampling_frequency

    def subtract_channel_average(self):
        """Removes what all channels have in common."""
        self.dataframe = self.dataframe.sub(self.dataframe.mean(axis=1), axis=0)

    def resample_frequency(self, new_frequency):
        """Resamples the signal in place. The index with the file name and the sequence isn't kept."""
        resampled = resample(self.dataframe, self.sampling_frequency, new_frequency, axis=0)
        self.dataframe = pd.DataFrame(resampled, columns=self.dataframe.columns)
        self.sampling_frequency = new_frequency

    @classmethod
    def from_mat_file(cls, mat_filename):
        try:
            [(struct_name, shape, dtype)] = scipy.io.whosmat(mat_filename)
            if dtype != 'struct':
                raise ValueError("File {} does not contain a struct".format(mat_filename))

            filename = os.path.basename(mat_filename)

            mat_struct = scipy.io.loadmat(mat_filename, struct_as_record=False, squeeze_me=True)[struct_name]
            sampling_frequency = mat_struct.sampling_frequency

            try:
                sequence = mat_struct.sequence
            except AttributeError:
                sequence = 0

            index = pd.MultiIndex.from_product([[filename], [sequence], np.arange(mat_struct.data.shape[1])],
                                               names=['filename', 'sequence', 'index'])
            dataframe = pd.DataFrame(data=mat_struct.data.transpose().astype('float64'), columns=mat_struct.channels,
                                     index=index)

            return cls(sampling_frequency, dataframe)

        except ValueError as exception:
            segment_logger.error("Error when loading {}".format(mat_filename))
            raise exception
