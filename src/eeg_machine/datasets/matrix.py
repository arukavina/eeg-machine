"""
Module for loading the features of one subject into a single matrix, with the feature folders side by side in the given
order. Experiments use it, see classification/experiment.py.
"""

# Built-in/Generic Imports
import functools
import hashlib
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

# Libs
import numpy as np
import pandas as pd

# Own modules
from eeg_machine.datasets import correlation_convertion, dataset, wavelet_classification
from eeg_machine.features import hills
from eeg_machine.util import file_utils as fu

matrix_logger = logging.getLogger(__name__)

FEATURES_DIR = os.path.join(fu.OUTPUT_DIR, 'features')
CACHE_DIR = os.path.join(fu.OUTPUT_DIR, 'replication', 'cache')


def load_frames(filename):
    """Loads a feature file that already has one row per frame, without a header."""
    return pd.read_csv(filename, header=None, dtype=float)


def load_hills(filename):
    """
    Loads the hills features with the mean of the windows of each frame. If a channel is clipped for a whole window, its
    spectrum is flat, and its correlations with the other spectra are undefined. The extraction usually writes them as
    missing, but rounding can turn them into random numbers, so they are removed here.
    """
    windows = wavelet_classification.load_csv(filename, frame_length=1).to_numpy(copy=True)
    n_channels = hills.count_channels(windows.shape[1])
    first, second = np.triu_indices(n_channels, 1)
    start = n_channels * (n_channels + 1) // 2  # The correlations of the spectra, and then their eigenvalues
    spectra = windows[:, 2*start:].reshape(len(windows), n_channels, -1)
    for window, channel in np.argwhere(np.ptp(spectra, axis=2) < 1e-9):
        pairs = np.flatnonzero((first == channel) | (second == channel))
        windows[window, start + pairs] = np.nan
        windows[window, start + len(first):2*start] = np.nan
    return dataset.average_frames(pd.DataFrame(windows), 12)


# How to read the files of each feature type, the last part of the folder name. Other types are read with load_frames
load_windows = functools.partial(wavelet_classification.load_csv, average_windows=True)
LOADERS = {
    'hills': load_hills,
    'bands': load_windows,
    'wavelets': load_windows,
    'xcorr': functools.partial(correlation_convertion.load_and_pivot, frame_length=12, average_windows=True),
}


@dataclass
class Matrix:
    """
    The features of one subject. The rows are frames, and each clip has *frames* consecutive rows. *clips*, *y* and
    *recordings* have one value per training clip, and *groups* has the name of the group of each column.
    """
    X: np.ndarray
    clips: np.ndarray
    y: np.ndarray
    recordings: np.ndarray
    X_test: np.ndarray
    test_clips: np.ndarray
    groups: np.ndarray
    frames: int

    def rows(self, clips):
        """The row numbers of the given clip numbers."""
        return (np.asarray(clips)[:, None] * self.frames + np.arange(self.frames)).ravel()


def column_groups(feature_type, n_columns):
    """
    The group of each column. The hills features have three: the correlations and eigenvalues of the signal, the same
    for the spectra, and the spectra. Every other feature type is a group with its own name.
    """
    if feature_type != 'hills':
        return np.repeat(feature_type, n_columns)
    n_channels = hills.count_channels(n_columns)
    n_correlations = n_channels * (n_channels + 1) // 2
    return np.repeat(['signal', 'spectracorr', 'spectra'],
                     [n_correlations, n_correlations, n_columns - 2*n_correlations])


def fingerprint(folder):
    """A text that changes when any of the csv files in *folder* does."""
    files = sorted((entry.name, entry.stat().st_size, entry.stat().st_mtime_ns)
                   for entry in os.scandir(folder) if entry.name.endswith('.csv'))
    if not files:
        raise FileNotFoundError("No feature files in {}".format(folder))
    return hashlib.sha256(repr(files).encode()).hexdigest()


def load_folder(feature_set, subject, processes=1):
    """
    Loads the features of a subject from one folder, without filling in missing values. They are kept in CACHE_DIR until
    the files in the folder change.
    :param feature_set: The folder below FEATURES_DIR, for example 'hills' or 'channel_average/hills'.
    :return: A dictionary with 'X' (frames x features), 'clips' (one name per clip) and 'fingerprint'.
    """
    folder = os.path.join(FEATURES_DIR, feature_set, subject)
    cache_file = os.path.join(CACHE_DIR, feature_set, subject + '.npz')
    current = fingerprint(folder)
    if os.path.exists(cache_file):
        with np.load(cache_file) as cache:
            if cache['fingerprint'] == current:
                return dict(cache)

    matrix_logger.info("Reading the files in {}".format(folder))
    files = [file for kind in ('interictal', 'preictal', 'test') for file in fu.find_feature_files(folder, kind)]
    loader = LOADERS.get(os.path.basename(feature_set), load_frames)
    with ProcessPoolExecutor(processes) as executor:
        clips = list(executor.map(loader, [file['files'] for file in files], chunksize=8))
    if len({clip.shape for clip in clips}) != 1:
        raise ValueError("The files in {} don't all have the same number of rows and columns".format(folder))

    data = {'X': np.concatenate([clip.to_numpy(dtype=float) for clip in clips]),
            'clips': np.array([file['segment'] for file in files]), 'fingerprint': np.array(current)}
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    temporary = '{}.{}.npz'.format(cache_file, os.getpid())  # Another run may be reading or writing the same file
    np.savez(temporary, **data)
    os.replace(temporary, cache_file)
    return data


def load_matrix(subject, feature_sets, relative_spectrum=False, fill_missing='median', processes=1):
    """
    Loads the matrix of a subject.
    :param subject: The name of the subject.
    :param feature_sets: The folders below FEATURES_DIR, in the order the columns should have.
    :param relative_spectrum: If True, hills.relative_spectrum is applied to the hills features.
    :param fill_missing: 'median' or 'interpolate', see fill_missing_values.
    :param processes: The number of processes for reading files which aren't in the cache.
    :return: A Matrix.
    """
    folders = [load_folder(feature_set, subject, processes) for feature_set in feature_sets]
    clips = folders[0]['clips']
    if any(not np.array_equal(folder['clips'], clips) for folder in folders):
        raise ValueError("The folders {} don't have the same clips of {}".format(feature_sets, subject))
    if len({len(folder['X']) for folder in folders}) != 1:
        raise ValueError("The folders {} don't have the same number of frames per clip".format(feature_sets))
    is_test = np.array(['_test_' in clip for clip in clips])
    frames = len(folders[0]['X']) // len(clips)
    test_rows = np.repeat(is_test, frames)

    blocks, groups = [], []
    for feature_set, folder in zip(feature_sets, folders):
        feature_type = os.path.basename(feature_set)
        X = fill_missing_values(folder['X'], ~test_rows, frames, fill_missing)
        if relative_spectrum and feature_type == 'hills':
            X = hills.relative_spectrum(pd.DataFrame(X)).to_numpy()
        blocks.append(X.astype('float32'))
        groups.append(column_groups(feature_type, X.shape[1]))
    X = np.hstack(blocks)

    names = dataset.load_recordings([os.path.join(FEATURES_DIR, feature_set, subject) for feature_set in feature_sets])
    clips, test_clips = clips[~is_test], clips[is_test]
    return Matrix(X=X[~test_rows], clips=clips, y=np.array(['_preictal_' in clip for clip in clips]).astype(int),
                  recordings=np.array([names[clip] for clip in clips]), X_test=X[test_rows], test_clips=test_clips,
                  groups=np.concatenate(groups), frames=frames)


def fill_missing_values(X, training_rows, frames, method):
    """
    Fills in the values of frames without a usable window, for example because a channel was flat.
    :param method: 'median' uses the median of all training rows, or 0 if there is none. 'interpolate' first uses the
                   other frames of the same clip, like eeg-model does, and the median if the whole clip is missing.
    :return: A new array.
    """
    if method not in ('median', 'interpolate'):
        raise ValueError("Unknown way to fill in missing values: {}".format(method))
    X = np.where(np.isfinite(X), X, np.nan)
    if method == 'interpolate':
        for clip in X.reshape(-1, frames, X.shape[1]):  # A view, so this changes X
            if np.isnan(clip).any():
                clip[:] = pd.DataFrame(clip).interpolate(method='linear', limit_direction='both')

    missing = np.isnan(X).any(axis=0)
    medians = pd.DataFrame(X[training_rows][:, missing]).median().fillna(0).to_numpy()
    X[:, missing] = np.where(np.isnan(X[:, missing]), medians, X[:, missing])
    return X
