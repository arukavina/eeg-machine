"""
Module for dealing with combined features
"""

# Libs
import pandas as pd

# Own modules
from eeg_machine.datasets import correlation_convertion
from eeg_machine.datasets import wavelet_classification


HILLS_COLUMN = ':hills:'


def load(segment_files, **kwargs):
    """
    Loads the multiple features from segment_files and concatenates them to a single dataframe. The feature loader
    to use is based on the path. If the path contains 'wavelet', 'hills', 'bands' or 'minute', the wavelet feature loader is
    used. If it contains 'corr' the cross-correlation feature loader will be used. The names of the hills columns contain
    HILLS_COLUMN, because --relative-spectrum only applies to them.
    """

    dataframes = []
    for segment_file in segment_files:
        if any(name in segment_file for name in ('wavelet', 'hills', 'bands', 'minute')):
            dataframe = wavelet_classification.load_csv(segment_file, **kwargs)
        elif 'corr' in segment_file:
            dataframe = correlation_convertion.load_and_pivot(segment_file, **kwargs)
        else:
            raise NotImplementedError("Don't know which feature loading function to use for {}.".format(segment_file))
        # Number the rows by frame and make the column names unique, so the feature types line up side by side
        dataframe = dataframe.reset_index(drop=True)
        separator = HILLS_COLUMN if 'hills' in segment_file else ':'
        dataframe.columns = ["{}{}{}".format(len(dataframes), separator, column) for column in dataframe.columns]
        dataframes.append(dataframe)
    return pd.concat(dataframes, axis=1)
