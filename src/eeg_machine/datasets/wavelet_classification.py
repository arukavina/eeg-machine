"""
Module for loading wavelet, hills, bands and minute features, which share the same file format.
"""

# Built-in/Generic Imports
import os.path

# Libs
import numpy as np
import pandas as pd

# Own modules
from eeg_machine.util import file_utils
from eeg_machine.datasets import dataset
from eeg_machine.features.wavelets import eeg_rhythms


def load_csv(filename, frame_length=12, sliding_frames=False, average_windows=False):
    """
    Loads the wavelet or hills features from the given filename.
    :param filename: The filename to load features from.
    :param frame_length: The desired frame length in windows to use.
    :param sliding_frames: If True, the data will be extended by using sliding frames of the feature windows.
    :param average_windows: If True, each frame has the mean of its windows instead of all of them.
    :return: A DataFrame with the loaded features.
    """

    # Read the csv file with pandas and extract the values into an numpy array
    from_file_array = pd.read_table(filename, sep=',', dtype=np.float64, header=None).values

    # The minute features have no windows, each row already is a frame
    if '_minute_' in os.path.basename(filename):
        return pd.DataFrame(from_file_array)

    # Assert that the csv file contains frames consisting of 12 windows.
    assert_msg = 'file: "{}" does not have a column count divisible by 12 since it is: {}.'
    assert (from_file_array.shape[1] % 12) == 0, assert_msg.format(filename, from_file_array.shape[1])

    # Number of features in each window
    window_size = from_file_array.shape[1] // 12
    # Total number of windows in the csv file
    n_windows = from_file_array.shape[0]*12

    # The wavelet files have all the windows of the first band, then all the windows of the next band and so on.
    # Put the bands of each window together, like the hills files
    if 'wavelet' in os.path.basename(filename):
        by_band = from_file_array.reshape(len(from_file_array), len(eeg_rhythms()), 12, -1)
        from_file_array = by_band.swapaxes(1, 2).reshape(from_file_array.shape)

    # Reshape to an array with one window per row
    reshaped_array = from_file_array.reshape(n_windows, window_size)

    if average_windows:
        return dataset.average_frames(pd.DataFrame(reshaped_array), frame_length)

    if sliding_frames:
        return pd.DataFrame(data=dataset.extend_data_with_sliding_frames(reshaped_array, frame_length))

    n_frames = reshaped_array.shape[0] // frame_length
    frame_size = window_size*frame_length
    return pd.DataFrame(data=reshaped_array.reshape(n_frames, frame_size))


def load_data_frames(feature_folder,
                     rebuild_data=False,
                     processes=4,
                     frame_length=12,
                     sliding_frames=False,
                     average_windows=False,
                     cache_folder=None):
    return dataset.load_data_frames(feature_folder,
                                    load_function=load_csv,
                                    find_features_function=file_utils.find_feature_files,
                                    rebuild_data=rebuild_data,
                                    processes=processes,
                                    frame_length=frame_length,
                                    sliding_frames=sliding_frames,
                                    average_windows=average_windows,
                                    cache_folder=cache_folder)
