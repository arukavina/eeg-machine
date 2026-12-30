"""
Loads the csv files of the features that are cut into windows. Each file has one clip.
"""
import os
import re

import numpy as np
import pandas as pd

from eeg_machine.features.wavelets import eeg_rhythms

CHANNEL_PATTERN = re.compile(r'(?:[a-zA-Z0-9]*_)*(c[0-9]*|[A-Z]*_[0-9]*)$')


def shorten_channel_name(name):
    """The last part of a channel name, for example 'c001' for 'NVC1202_26_001_Ecog_c001'."""
    match = CHANNEL_PATTERN.match(name)
    return match.group(1) if match else name


def load_windows(filename, frame_length=12, average_windows=False):
    """
    Loads an fft, bands or wavelets file. Each row of the file is a frame of 12 windows.
    :param frame_length: The number of windows in each row of the result.
    :param average_windows: If True, a row has the mean of its windows. Otherwise they are side by side.
    """
    frames = pd.read_csv(filename, header=None, dtype=float).to_numpy()
    if frames.shape[1] % 12:
        raise ValueError("{} has {} columns, which can't be divided into 12 windows".format(filename, frames.shape[1]))

    # The wavelet files have all windows of the first band, then all windows of the next one and so on. In the other
    # files, everything from a window is together, so bring these into the same order
    if 'wavelet' in os.path.basename(filename):
        by_band = frames.reshape(len(frames), len(eeg_rhythms()), 12, -1)
        frames = by_band.swapaxes(1, 2).reshape(frames.shape)

    windows = pd.DataFrame(frames.reshape(len(frames) * 12, -1))
    return average_frames(windows, frame_length) if average_windows else join_windows(windows, frame_length)


def load_correlations(filename, frame_length=1, average_windows=False):
    """Loads an xcorr file, which has a row for each window and time lag. See load_windows for the arguments."""
    table = pd.read_csv(filename, sep='\t').drop(['end_sample', 't_offset'], axis=1)
    windows = table.groupby('start_sample').max()
    if frame_length == 1:
        return windows
    return average_frames(windows, frame_length) if average_windows else join_windows(windows, frame_length)


def average_frames(windows, frame_length):
    """The mean of every *frame_length* rows. Missing values don't count."""
    return windows.groupby(np.arange(len(windows)) // frame_length).mean()


def join_windows(windows, frame_length):
    """Puts every *frame_length* rows side by side."""
    if len(windows) % frame_length:
        raise ValueError("{} windows can't be divided into frames of {}".format(len(windows), frame_length))
    return pd.DataFrame(windows.to_numpy().reshape(len(windows) // frame_length, -1))
