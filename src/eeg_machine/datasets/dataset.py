"""The recordings that the clips belong to, and folds that keep each recording together."""

import os

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold

from eeg_machine.util import file_utils as fu


class RecordingCrossValidator:
    """
    A scikit-learn splitter that puts all clips of a recording in the same fold. Clips of one recording are much alike,
    so only recordings that the model hasn't seen are a fair test.
    """
    def __init__(self, dataframe, n_splits, base_cv=StratifiedKFold, **cv_kwargs):
        """
        :param dataframe: Has the index level 'recording' and the column 'Preictal'.
        :param n_splits: The number of folds. There are fewer if a class doesn't have enough recordings.
        :param base_cv: The scikit-learn splitter for the recordings, which gets *cv_kwargs*.
        """
        self.row_recordings = dataframe.index.get_level_values('recording')
        self.labels = dataframe['Preictal'].groupby(level='recording').first().sort_values(kind='stable')

        # Every fold needs at least one recording of each class
        n_recordings = self.labels.value_counts().min()
        if n_recordings < 2:
            raise ValueError("Can't split the data, there is only one recording of one of the classes")
        self.cv = base_cv(n_splits=min(n_splits, n_recordings), **cv_kwargs)

    def __iter__(self):
        """Yields the row numbers of the training and the test data of each fold."""
        for folds in self.cv.split(self.labels, self.labels):
            yield tuple(np.flatnonzero(self.row_recordings.isin(self.labels.index[fold])) for fold in folds)

    def __len__(self):
        return self.cv.get_n_splits()


def load_recordings(feature_folder):
    """
    Reads which recording each training segment is from.
    :param feature_folder: A feature folder, or several of the same subject.
    :return: A dictionary from segment to recording, empty if the folders don't have the file.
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
    The number of a recording. The preictal recordings of a subject are numbered in time order, the interictal ones
    aren't.
    """
    return int(name.split('_')[1])
