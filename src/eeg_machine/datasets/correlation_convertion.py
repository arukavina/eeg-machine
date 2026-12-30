"""
Module for loading cross-correlation features.
"""

# Built-in/Generic Imports
import re

# Libs
import pandas as pd

# Own modules
from eeg_machine.datasets import dataset

channel_pattern = re.compile(r'(?:[a-zA-Z0-9]*_)*(c[0-9]*|[A-Z]*_[0-9]*)$')


def convert_channel_name(name):
    """
    Converts channel names to more compact versions, especially useful for the dogs since their channels have
    really long names.
    :param name: The name to convert.
    :return: A shortened version of the name if possible, otherwise the original name.
    """
    match = re.match(channel_pattern, name)
    return match.group(1) if match else name


def load_and_pivot(filename, frame_length=1, average_windows=False):
    """
    Loads the cross correlation features from the given filename.
    :param filename: The filename to load features from.
    :param frame_length: The desired frame length in windows to use.
    :param average_windows: If True, each frame has the mean of its windows instead of all of them.
    :return: A DataFrame with the loaded features.
    """
    dataframe = pd.read_csv(filename, sep="\t").drop(['end_sample', 't_offset'], axis=1)
    windows = dataframe.groupby('start_sample').max()  # Every time lag has a row of its own
    if frame_length == 1:
        return windows
    if average_windows:
        return dataset.average_frames(windows, frame_length)
    return dataset.reshape_frames(windows, frame_length)
