"""
------------------------------------------------------------------------------------------------------
Script:    Python module for manipulating datasets
------------------------------------------------------------------------------------------------------
"""

# Built-in/Generic Imports
import os

# Libs
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold

# Own modules
from eeg_machine.util import file_utils as fu

class RecordingCrossValidator:
    """
    Wrapper for the scikit-learn CV generators which keeps all the segments of a recording in the same fold. Segments of
    the same recording are much alike, so a model is only tested fairly on recordings it hasn't seen.
    """
    def __init__(self, dataframe, n_splits, base_cv=StratifiedKFold, **cv_kwargs):
        """

        :param dataframe: A dataframe with a 'recording' index level and a 'Preictal' column.
        :param n_splits: The number of folds. There will be fewer if there aren't enough recordings of each class.
        :param base_cv: The scikit-learn splitter class used to split the recordings.
        :param cv_kwargs: More arguments for *base_cv*.
        """
        self.row_recordings = dataframe.index.get_level_values('recording')
        self.labels = dataframe['Preictal'].groupby(level='recording').first().sort_values(kind='stable')

        # Every fold needs at least one recording of each class
        n_recordings = self.labels.value_counts().min()
        if n_recordings < 2:
            raise ValueError("Can't split the data, there is only one recording of one of the classes")
        self.cv = base_cv(n_splits=min(n_splits, n_recordings), **cv_kwargs)

    def __iter__(self):
        """Yields a pair of arrays with the row numbers of the training and test data for every fold."""
        for folds in self.cv.split(self.labels, self.labels):
            yield tuple(np.flatnonzero(self.row_recordings.isin(self.labels.index[fold])) for fold in folds)

    def __len__(self):
        return self.cv.get_n_splits()


def load_recordings(feature_folder):
    """
    Loads the recording of each training segment, written by the feature extraction.
    :param feature_folder: A feature folder, or a list of feature folders of the same subject.
    :return: A dictionary from segment name to recording. It's empty if there is no file with recordings.
    """
    recordings = {}
    for folder in [feature_folder] if isinstance(feature_folder, str) else feature_folder:
        path = os.path.join(folder, fu.RECORDINGS_FILE)
        if os.path.exists(path):
            table = pd.read_csv(path)
            recordings.update(zip(table['segment'], 'recording_' + table['recording'].astype(str)))
    return recordings


def recording_number(name):
    """
    The number in the name of a recording. It tells the order in time of the preictal recordings of a subject, but not
    of the interictal ones.
    """
    return int(name.split('_')[1])
