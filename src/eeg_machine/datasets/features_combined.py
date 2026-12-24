"""
Module for dealing with combined features
"""

# Libs
import pandas as pd

# Own modules
from eeg_machine.datasets import correlation_convertion
from eeg_machine.datasets import wavelet_classification


def load(segment_files, **kwargs):
    """
    Loads the multiple features from segment_files and concatenate them to a single dataframe. The feature loader
    to use is based on the file name. If the path contains 'wavelet' or 'hills', the wavelet feature loader will be used.
    If it contains 'corr' the cross-correlation feature loader will be used.
    """

    dataframes = []
    for segment_file in segment_files:
        if 'wavelet' in segment_file or 'hills' in segment_file:
            dataframe = wavelet_classification.load_csv(segment_file, **kwargs)
        elif 'corr' in segment_file:
            dataframe = correlation_convertion.load_and_pivot(segment_file, **kwargs)
        else:
            raise NotImplementedError("Don't know which feature loading function to use for {}.".format(segment_file))
        # Number the rows by frame and make the column names unique, so the feature types line up side by side
        dataframe = dataframe.reset_index(drop=True)
        dataframe.columns = ["{}:{}".format(len(dataframes), column) for column in dataframe.columns]
        dataframes.append(dataframe)
    return pd.concat(dataframes, axis=1)
