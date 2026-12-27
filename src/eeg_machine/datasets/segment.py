"""
Module for loading and manipulating EEG segments.
"""

# Built-in/Generic Imports
import copy
import glob
import os.path

# Libs
import numpy as np
import pandas as pd
import scipy.io
import scipy.signal
import scipy.stats
import logging

# Own modules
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
    Convenience function for loading segments
    :param segment_path: Path to the segment file to load.
    :param matlab_segment_format: If True, the matlab format will be used. If False, the format backed by a pandas
                               dataframe will be used.
    :param normalize_signal: If True, the signal will be normalized using the subject median and median absolute
                             deviation. If 'segment', the segment's own median and deviation are used.
    :param stats_directory: Glob for the statistics CSV files produced by eeg-stats, used when normalizing
    :param resample_frequency: If this is set to a number, the signal will be resampled to that frequency.
    :param subtract_channel_average: If True, the average of all channels is subtracted from each channel first. The
                                     statistics must have been calculated in the same way.
    :return: A Segment or DFSegment object with the data from the segment in *segment_path*.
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
        segment.resample_frequency(resample_frequency, inplace=True)
    return segment


def load_and_standardize(mat_filename, stats_glob=DEFAULT_STATS_GLOB,
                         center_name='median', scale_name='mad', matlab_segment_format=True,
                         k=10, subtract_channel_average=False):
    """
    Loads the segment given by *mat_filename* and returns a standardized version. The values for standardization (
    scaling factor and center values) should be in a segment statistics file in *stats_glob* and must have been
    produced earlier.
    :param mat_filename: A path to the segment to load. Must contain the name of the subject in the file.
    :param stats_glob: Glob for the statistics files produced by the module basic_segment_statistics. The file to use
                       will be inferred from the subject name in mat_filename, and exactly one of the files should have
                       the same subject name in its path. If None, the median and median absolute deviation of the
                       segment itself are used. That suits recordings which are much louder than the rest of the
                       subject, because those would be clipped almost everywhere.
    :param center_name: The name of the metric to use as a centering vector (one value for each channel).
    Must correspond to a metric present in stats file.
    :param scale_name: The name of the metric to use as a scaling vector (one value for each channel).
    Must correspond to a metric present in stats file.
    :param matlab_segment_format: If True, use the old segment format.
    :param k: For winsorizing this is the number of standard deviations the signal can be before it's clipped.
    :param subtract_channel_average: See load_segment.
    :return: A segment object scaled, centered and trimmed using the values loaded from the file in *stats_glob* whose
    name contains the same subject as mat_filename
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
    segment.winsorize(scale, k=k)  # We have to winsorize before scaling
    segment.scale(scale)
    return segment


def load_subject_center_and_scale(mat_filename, stats_glob, center_name, scale_name):
    """
    Loads the center and scale of each channel from the statistics file of the subject. See load_and_standardize for the
    arguments.
    :return: A pair of arrays of the shape (n_channels, 1).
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


class Segment:
    """Wrapper class for EEG segments backed by a multidimensional numpy array."""

    def __init__(self, mat_filename):
        """Creates a new segment object from the file named *mat_filename*"""
        # First extract the variable name of the struct, there should be exactly one struct in the file
        try:
            [(struct_name, shape, dtype)] = scipy.io.whosmat(mat_filename)
            if dtype != 'struct':
                raise ValueError("File {} does not contain a struct".format(mat_filename))

            self.filename = os.path.basename(mat_filename)
            self.dir_name = os.path.dirname(os.path.abspath(mat_filename))
            self.name = struct_name

            # The matlab struct contains the variable mappings, we're only interested in the variable *self.name*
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

    def get_dir_name(self):
        return self.dir_name

    def get_channels(self):
        """
        Returns the last 15 characters of each channel name. Old MNE versions cut longer names to their first 15
        characters, but it's the end of the name that identifies the channel.
        """
        return [channel[-15:] for channel in self.mat_struct.channels]

    def get_n_samples(self):
        """Returns the number of samples in this segment"""
        return self.mat_struct.data.shape[1]

    def get_duration(self):
        """Returns the length of this segment in seconds"""
        return self.get_n_samples() / self.get_sampling_frequency()

    def get_channel_data(self, channel, start_time=None, end_time=None):
        """
        Returns all data of the given channel as a numpy array.

        :param channel: Either the name of the channel or the index of the channel.
        :param start_time: Start time in seconds from when to the data should be returned. Defaults to the start of
                           the segment.
        :param end_time: End time in seconds from when the data should be returned. Defaults to the end of the segment.
        :return:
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

    def resample_frequency(self, new_frequency, method='resample', inplace=True, **method_kwargs):
        """
        Resample the signal to a new frequency.

        :param new_frequency: The frequency to downsample to. For *method* = 'decimate', it should be lower than
        the current frequency.
        :param method: The method to use for resampling, should be either of 'resample' or 'decimate', corresponding to
        *scipy.signal.resample* and *scipy.signal.decimate* respectively.
        :param inplace: Whether the resampled segment values should replace the current one. If False, a new DFSegment
        object will be returned.
        :param method_kwargs: Key-word arguments to pass to the resampling method, see *scipy.signal.resample* and
        *scipy.signal.decimate* for details.
        :return: A DFSegment with the new frequency. If inplace=True, the calling object will be returned, otherwise a
        newly constructed segment is returned.
        """

        if not inplace:
            raise ValueError("Resample on Segment only supports inplace")
        data = self.mat_struct.data
        if method == 'resample':
            segment_logger.info("Using scipy.signal.resample with new frequency of: {}".format(new_frequency))
            # Use scipy.signal.resample
            n_samples = int(self.get_n_samples() * new_frequency / self.mat_struct.sampling_frequency)
            resampled_signal = scipy.signal.resample(data, n_samples, axis=1, **method_kwargs)
        elif method == 'decimate':
            segment_logger.info("Using scipy.signal.decimate")
            # Use scipy.signal.decimate
            decimation_factor = int(round(self.mat_struct.sampling_frequency / new_frequency))
            # Since the decimate factor has to be an int, the actual new frequency isn't necessarily the in-argument
            adjusted_new_frequency = self.mat_struct.sampling_frequency / decimation_factor
            if adjusted_new_frequency != new_frequency:
                segment_logger.info("Because of rounding, the actual new frequency is {}".format(adjusted_new_frequency))
            new_frequency = adjusted_new_frequency
            resampled_signal = scipy.signal.decimate(data,
                                                     decimation_factor,
                                                     axis=1,
                                                     **method_kwargs)
        else:
            raise ValueError("Resampling method {} is unknown.".format(method))
        self.mat_struct.data = resampled_signal
        self.mat_struct.sampling_frequency = new_frequency

    def winsorize(self, scale, k=5):
        """Makes any sample which is more than *k* scale units (std or mad) away from the centers, be exactly *k* scale
        units from the center.
        :param scale: A (n_channels, 1) NDArray-like with scale-estimates (like standard deviation) for the channels.
        :param k: The maximum number of standard deviations a value is allowed to have to not be clipped
        :return: None. The winsorizing is done inplace
        """

        limits = k * scale
        outliers = np.abs(self.mat_struct.data) > limits
        limited = np.sign(self.mat_struct.data) * limits
        assert isinstance(limited, np.ndarray)
        self.mat_struct.data[outliers] = limited[outliers]

    def subtract_channel_average(self):
        """Subtracts the average of all channels from each channel, which removes what they have in common."""
        self.mat_struct.data = self.mat_struct.data - self.mat_struct.data.mean(axis=0)

    def center(self, center):
        """
        Centers the data at the given centers.
        :param center: A NDArray-like of shape (n_channels, 1) with a center for each of the channels.
        :return: None, the centering is done inplace
        """
        self.mat_struct.data = self.mat_struct.data - center

    def scale(self, scale):
        """
        Divides the signal by the given scale.
        :param scale: A (n_channels, 1) NDArray-like with scale-estimates (like standard deviation or median absolute
                      deviations) for the channels.
        :return: None, the scaling is done in-place.
        """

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
        Return the median absolute deviation for this segment only,
        scaled by phi-1(3/4) to approximate the standard deviation.
        :param median: If this is not None, it will be used as the median from which the deviation is calculated.
        :return: A NDarray of shape (n_channels, 1) with the MAD for the channels of this segment.
        """

        c = scipy.stats.norm.ppf(3 / 4)
        if median is None:
            subject_median = self.median()
        else:
            subject_median = median
        median_residuals = self.mat_struct.data - subject_median  # deviation between median and data
        mad = np.median(np.abs(median_residuals), axis=1)[:, np.newaxis]
        return mad / c

    def raw_plot(self):
        """Saves a plot of channels 1 to 3 at 20 Hz as a PNG in the current directory. The segment isn't changed."""
        import matplotlib.pyplot as plt
        import seaborn as sns

        plt.rc('xtick', labelsize=10)
        plt.rc('ytick', labelsize=10)
        plt.rc('axes', labelsize=10)

        # Resampling is done in place, so plot a copy
        segment = copy.deepcopy(self)
        segment.resample_frequency(20.0)

        x_limits = [0, segment.get_duration()]

        # Creating the time axis for the plot
        t_index = np.arange(0, segment.get_duration(), 1 / segment.get_sampling_frequency())

        width = 20
        height = width / 1.618
        sns.set_style('white')

        fig = plt.figure()
        fig.subplots_adjust(left=.05, bottom=.05, right=.99, top=.97)
        fig.set_size_inches(width, height)

        ax1 = plt.subplot(311)
        plt.plot(t_index, segment.get_channel_data(1))
        plt.setp(ax1.get_xticklabels(), visible=False)
        plt.title('Segmento: {}\nCanal: {}'.format(self.get_filename(), 1), size=10)

        ax2 = plt.subplot(312, sharex=ax1, sharey=ax1)
        plt.plot(t_index, segment.get_channel_data(2))
        plt.setp(ax2.get_xticklabels(), visible=False)
        plt.title('Canal: {}'.format(2), size=10)
        plt.ylabel(u'Voltage (µV)', size=10)

        ax3 = plt.subplot(313, sharex=ax1, sharey=ax1)
        plt.plot(t_index, segment.get_channel_data(3))
        plt.setp(ax3.get_xticklabels(), fontsize=10)
        plt.title('Canal: {}'.format(3), size=10)
        plt.xlabel(u'Tiempo (seg)', size=10)

        sns.despine()

        plt.xlim(x_limits)
        plt.savefig('{}_segment.png'.format(self.get_name()))
        plt.close(fig)


class DFSegment(object):
    """
    A representation of the segment using a pandas DataFrame.
    """
    def __init__(self, sampling_frequency, dataframe, do_downsample=False, downsample_frequency=200):
        """
        Construct a new signal DataFrame wrapper.
        :param sampling_frequency: The frequency of the signal.
        :param dataframe: The signal data as a pandas DataFrame
        :param do_downsample: if True, the signal will be resampled to the downsample_frequency.
        :param downsample_frequency: The frequency to which the signal should be downsampled.
        :return: A DFSegment.
        """
        self.sampling_frequency = sampling_frequency
        self.dataframe = dataframe
        if do_downsample:
            self.resample_frequency(downsample_frequency, inplace=True)

    def get_channels(self):
        return self.dataframe.columns

    def get_n_samples(self):
        """Returns the number of samples in this segment"""
        return len(self.dataframe)

    def get_duration(self):
        """Returns the length of this segment in seconds"""
        return self.get_n_samples() / self.get_sampling_frequency()

    def get_channel_data(self, channel, start_time=None, end_time=None):
        """
        Returns all data of the given channel as a numpy array.

        :param channel: Either the name of the channel or the index of the channel.
        :param start_time: Start time in seconds from when to the data should be returned. Defaults to the start of
                           the segment.
        :param end_time: End time in seconds from when the data should be returned. Defaults to the end of the segment.
        :return:
        """
        if isinstance(channel, int):
            channel_index = self.get_channels()[channel]
        else:
            channel_index = channel

        if start_time is None and end_time is None:
            # Return the whole channel
            return self.dataframe.loc[:, channel_index]
        else:
            if start_time is None:
                start_index = 0
            else:
                # Calculate which index is the first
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
                # Calculate which index is the first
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
        """Subtracts the average of all channels from each channel, which removes what they have in common."""
        self.dataframe = self.dataframe.sub(self.dataframe.mean(axis=1), axis=0)

    def get_dataframe(self):
        return self.dataframe

    def resample_frequency(self, new_frequency, method='resample', inplace=False, **method_kwargs):
        # TODO Code duplication with the other resample_frequency function here
        """
        Resample the signal to a new frequency.

        :param new_frequency: The frequency to downsample to. For *method* = 'decimate', it should be lower than
        the current frequency.
        :param method: The method to use for resampling, should be either of 'resample' or 'decimate', corresponding to
        *scipy.signal.resample* and *scipy.signal.decimate* respectively.
        :param inplace: Whether the resampled segment values should replace the current one. If False, a new DFSegment
        object will be returned.
        :param method_kwargs: Key-word arguments to pass to the resampling method, see *scipy.signal.resample* and
        *scipy.signal.decimate* for details.
        :return: A DFSegment with the new frequency. If inplace=True, the calling object will be returned, otherwise a
        newly constructed segment is returned.
        """

        if method == 'resample':
            segment_logger.info("Using scipy.signal.resample")
            # Use scipy.signal.resample
            n_samples = int(len(self.dataframe) * new_frequency / self.sampling_frequency)
            resampled_signal = scipy.signal.resample(self.dataframe, n_samples, **method_kwargs)
        elif method == 'decimate':
            segment_logger.info("Using scipy.signal.decimate")
            # Use scipy.signal.decimate
            decimation_factor = int(self.sampling_frequency / new_frequency)
            # Since the decimate factor has to be an int, the actual new frequency isn't necessarily the in-argument
            adjusted_new_frequency = self.sampling_frequency / decimation_factor
            if adjusted_new_frequency != new_frequency:
                segment_logger.info("Because of rounding, the actual new frequency is {}".format(adjusted_new_frequency))
            new_frequency = adjusted_new_frequency
            resampled_signal = scipy.signal.decimate(self.dataframe,
                                                     decimation_factor,
                                                     axis=0,
                                                     **method_kwargs)
        else:
            raise ValueError("Resampling method {} is unknown.".format(method))

        # The index with the filename and sequence isn't kept
        resampled_dataframe = pd.DataFrame(data=resampled_signal, columns=self.dataframe.columns)
        if inplace:
            self.sampling_frequency = new_frequency
            self.dataframe = resampled_dataframe
            return self
        else:
            return DFSegment(new_frequency, resampled_dataframe)

    def get_windowed(self, window_length, start_time=None, end_time=None):
        """
        Returns an iterator with windows of this segment. If *segment_start* or *segment_end* is supplied,
        only windows within this interval will be returned.

        :param window_length: The length in seconds for the windows.
        :param start_time: The start time in seconds of the segment from when windows are generated.
        :param end_time: The end time in seconds of the segment for when windows should not be generated. The window
                         overlapping the end time _will_ be included.
        :return: An iterator which yields windows of the signal.
        """

        if start_time is None:
            start_index = 0
        else:
            start_index = int(np.floor(start_time * self.get_sampling_frequency()))

        if end_time is None:
            end_index = self.get_n_samples()
        else:
            end_index = int(np.ceil(end_time * self.get_sampling_frequency()))

        window_sample_length = int(np.floor(window_length * self.get_sampling_frequency()))

        for window_start in np.arange(start_index, end_index - window_sample_length, window_sample_length):
            yield self.dataframe.iloc[window_start: window_start + window_sample_length]

    @classmethod
    def from_mat_file(cls, mat_filename):
        """
        Creates a DFSegment from the given matlab segment file.
        :param mat_filename: The segment file to read.
        :return: A DFSegment object with the data from the segment file.
        """
        try:
            # Return a list of variables inside a mat file.
            [(struct_name, shape, dtype)] = scipy.io.whosmat(mat_filename)
            if dtype != 'struct':
                raise ValueError("File {} does not contain a struct".format(mat_filename))

            filename = os.path.basename(mat_filename)

            # The matlab struct contains the variable mappings, we're only interested in the variable *name*
            mat_struct = scipy.io.loadmat(mat_filename, struct_as_record=False, squeeze_me=True)[struct_name]
            sampling_frequency = mat_struct.sampling_frequency

            try:
                sequence = mat_struct.sequence
            except AttributeError:
                sequence = 0

            index = pd.MultiIndex.from_product([[filename], [sequence], np.arange(mat_struct.data.shape[1])],
                                               names=['filename', 'sequence', 'index'])
            # Most operations we do on dataframes are optimized for float64
            dataframe = pd.DataFrame(data=mat_struct.data.transpose().astype('float64'), columns=mat_struct.channels,
                                     index=index)

            return cls(sampling_frequency, dataframe)

        except ValueError as exception:
            segment_logger.error("Error when loading {}".format(mat_filename))
            raise exception

    @classmethod
    def from_mat_files(cls, file_names):
        """
        Loads the given segment files into a single DFSegment.
        :param file_names: The matlab segment files to read.
        :return: A DFSegment with the segment data from the file names.
        """
        return concat([cls.from_mat_file(file_name) for file_name in file_names])


def concat(segments):
    """
    Concatenates DFSegments.
    :param segments: The DFSegments to concatenate.
    :return: A large DFSegment with all the segments concatenated.
    """

    new_df = pd.concat([s.dataframe for s in segments]).sort_index()
    sampling_frequency = segments[0].get_sampling_frequency()
    return DFSegment(sampling_frequency, new_df)
