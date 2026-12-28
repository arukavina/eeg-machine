"""
Module for loading the features of one subject into a single matrix, with the feature folders side by side in the given
order. Experiments use it, see classification/experiment.py.
"""

# Built-in/Generic Imports
import functools
import hashlib
import logging
import os
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

# Libs
import numpy as np
import pandas as pd

# Own modules
from eeg_machine.datasets import correlation_convertion, dataset, wavelet_classification
from eeg_machine.features import bands, fft
from eeg_machine.util import file_utils as fu

matrix_logger = logging.getLogger(__name__)

FEATURES_DIR = os.path.join(fu.OUTPUT_DIR, 'features')
NEW_FEATURES_DIR = os.path.join(fu.OUTPUT_DIR, 'replication', 'features')
CACHE_DIR = os.path.join(fu.OUTPUT_DIR, 'replication', 'cache')

FRAMES_PER_CLIP = 10  # Frames of a minute
SUMMARY = 'summary'


def load_frames(filename):
    """Loads a feature file that already has one row per frame, without a header."""
    return pd.read_csv(filename, header=None, dtype=float)


def load_clip(filename):
    """Loads a feature file with a single row for the whole clip, and repeats it for each frame."""
    return pd.DataFrame(np.repeat(load_frames(filename).to_numpy(), FRAMES_PER_CLIP, axis=0))


def remove_flat_spectra(windows):
    """
    Removes undefined values from the fft features, one window per row. If a channel is clipped for a whole window, its
    spectrum is flat, and its correlations with the other spectra are undefined. The extraction usually writes them as
    missing, but rounding can turn them into random numbers.
    """
    n_channels = fft.count_channels(windows.shape[1])
    first, second = np.triu_indices(n_channels, 1)
    start = n_channels * (n_channels + 1) // 2  # The correlations of the spectra, and then their eigenvalues
    spectra = windows[:, 2*start:].reshape(len(windows), n_channels, -1)
    for window, channel in np.argwhere(np.ptp(spectra, axis=2) < 1e-9):
        pairs = np.flatnonzero((first == channel) | (second == channel))
        windows[window, start + pairs] = np.nan
        windows[window, start + len(first):2*start] = np.nan


def load_windows(filename, feature_type, windows_in_frame=12, combine='mean', precision='float64'):
    """
    Loads the fft or bands features and combines the windows of each frame.
    :param feature_type: 'fft' or 'bands'.
    :param windows_in_frame: The number of windows in each row of the file.
    :param combine: 'mean', 'sd', 'max', 'first' (only the first window) or 'overlap' (the mean of frames that start every
                    half minute). With 'max', the spectra of fft are made relative in each window before.
    :param precision: The precision for 'mean' and 'sd'. The result is rounded to float32 later, but not to the same number.
    :return: A DataFrame with one frame per row.
    """
    rows = load_frames(filename).to_numpy()
    windows = rows.reshape(len(rows) * windows_in_frame, -1).copy()
    if feature_type == 'fft':
        remove_flat_spectra(windows)
    windows = pd.DataFrame(np.where(np.isfinite(windows), windows, np.nan))

    if combine == 'overlap':
        half = windows_in_frame // 2
        return pd.DataFrame([windows.iloc[start:start + windows_in_frame].mean()
                             for start in range(0, len(windows) - half, half)])
    if combine == 'max' and feature_type == 'fft':
        windows = fft.relative_spectrum(windows)
    if combine == 'first':
        return windows.iloc[::windows_in_frame]
    if precision == 'float32' and combine in ('mean', 'sd'):
        # The order in memory decides the order of the additions, and so the last digit
        frames = np.array(windows, dtype=precision, order='C').reshape(len(rows), windows_in_frame, -1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # A frame without a usable window stays missing
            return pd.DataFrame({'mean': np.nanmean, 'sd': np.nanstd}[combine](frames, axis=1))
    frames = windows.groupby(np.arange(len(windows)) // windows_in_frame)
    if combine == 'sd':
        return frames.std(ddof=0)
    return frames.max() if combine == 'max' else frames.mean()


def load_band_powers(filename):
    """Loads the bands features, but only the powers of the bands and not the shape of the spectrum and the signal."""
    frames = load_windows(filename, 'bands', precision='float32')
    n_features = len(bands.FEATURE_NAMES)
    return frames.loc[:, np.arange(frames.shape[1]) % n_features < len(bands.BANDS)]


# How to read the files of each feature type, the last part of the folder name. Other types are read with load_frames
LOADERS = {
    'wavelets': functools.partial(wavelet_classification.load_csv, average_windows=True),
    'xcorr': functools.partial(correlation_convertion.load_and_pivot, frame_length=12, average_windows=True),
    'whole_clip': load_clip,
    'bands_power': load_band_powers,
    'bands_sd': functools.partial(load_windows, feature_type='bands', combine='sd', precision='float32'),
}
for name in ('fft', 'bands'):
    LOADERS[name] = functools.partial(load_windows, feature_type=name)
    LOADERS[name + '_20s'] = functools.partial(load_windows, feature_type=name, windows_in_frame=3)
    LOADERS[name + '_60s'] = functools.partial(load_windows, feature_type=name, windows_in_frame=1)
    LOADERS[name + '_max'] = functools.partial(load_windows, feature_type=name, combine='max')
    LOADERS[name + '_overlap'] = functools.partial(load_windows, feature_type=name, combine='overlap')
    LOADERS[name + '_one_window'] = functools.partial(load_windows, feature_type=name, combine='first')

# The experiments averaged the bands without normalization in single precision and the other sets in double precision. The
# difference is only the last digit, but XGBoost is sensitive to it
LOADERS['channel_average/bands'] = LOADERS['bands']
LOADERS['bands'] = functools.partial(load_windows, feature_type='bands', precision='float32')

# The same for the windows of each frame side by side, like the first pipeline
SIDE_BY_SIDE_LOADERS = {
    'fft': wavelet_classification.load_csv,
    'bands': wavelet_classification.load_csv,
    'wavelets': wavelet_classification.load_csv,
    'xcorr': functools.partial(correlation_convertion.load_and_pivot, frame_length=12, sliding_frames=False),
}


def feature_folder(feature_set, subject):
    """
    The folder with the files of a subject, below FEATURES_DIR or else NEW_FEATURES_DIR. The feature sets that are
    calculated while loading, like 'fft_max', use the files of 'fft' or 'bands'. For 'summary' it's the one of fft.
    """
    source = re.sub('(fft|bands)_(max|overlap|one_window|power|sd)$', r'\1', feature_set)
    source = re.sub(SUMMARY + '$', 'fft', source)
    folders = [os.path.join(directory, source, subject) for directory in (FEATURES_DIR, NEW_FEATURES_DIR)]
    return folders[1] if os.path.isdir(folders[1]) and not os.path.isdir(folders[0]) else folders[0]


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


def base_type(feature_set):
    """The feature type without the way its windows were cut or combined, for example 'fft' for 'fft_20s'."""
    return re.sub('^(fft|bands)_.*', r'\1', os.path.basename(feature_set))


def column_groups(feature_set, n_columns, subject):
    """
    The group of each column. The fft features have three: the correlations and eigenvalues of the signal, the same
    for the spectra, and the spectra. The features log_power and slow_loud_fast are also divided. Every other feature type is
    a group with its own name.
    """
    feature_type = base_type(feature_set)
    if feature_type == 'fft':
        n_channels = fft.count_channels(n_columns)
        n_correlations = n_channels * (n_channels + 1) // 2
        return np.repeat(['signal', 'spectracorr', 'spectra'],
                         [n_correlations, n_correlations, n_columns - 2*n_correlations])
    if feature_type == 'log_power':
        return np.repeat(['log_power', 'eigenvalues'], [n_columns // 7 * 6, n_columns // 7])
    if feature_type == 'slow_loud_fast':
        # Only the patients were recorded with a frequency that is high enough for the four fast bands
        n_fast = 4 if subject.startswith('Patient') else 0
        n_channels = n_columns // (4 + n_fast)
        return np.repeat(['slow', 'loud', 'fast'], np.array([3, 1, n_fast]) * n_channels)
    return np.repeat(feature_type, n_columns)


def fingerprint(folder):
    """A text that changes when any of the csv files in *folder* does."""
    files = sorted((entry.name, entry.stat().st_size, entry.stat().st_mtime_ns)
                   for entry in os.scandir(folder) if entry.name.endswith('.csv'))
    if not files:
        raise FileNotFoundError("No feature files in {}".format(folder))
    return hashlib.sha256(repr(files).encode()).hexdigest()


def load_folder(feature_set, subject, processes=1, average_windows=True, double_precision=False):
    """
    Loads the features of a subject from one folder, without filling in missing values. They are kept in CACHE_DIR until
    the files in the folder change.
    :param feature_set: The folder below FEATURES_DIR, for example 'fft' or 'channel_average/fft', or one of the
                        sets that are calculated from it, see feature_folder.
    :param average_windows: If False, the windows of a frame are side by side instead of combined.
    :param double_precision: Average the bands without normalization in double precision, see LOADERS.
    :return: A dictionary with 'X' (frames x features), 'clips' (one name per clip) and 'fingerprint'.
    """
    if os.path.basename(feature_set) == SUMMARY:
        return load_summary(feature_set, subject, processes)
    folder = feature_folder(feature_set, subject)
    cache_name = feature_set if average_windows else feature_set + '_side_by_side'
    in_double = double_precision and average_windows and feature_set == 'bands'
    if in_double:
        cache_name += '_double'
    cache_file = os.path.join(CACHE_DIR, cache_name, subject + '.npz')
    current = fingerprint(folder)
    if os.path.exists(cache_file):
        with np.load(cache_file) as cache:
            if cache['fingerprint'] == current:
                return dict(cache)

    matrix_logger.info("Reading the files in {}".format(folder))
    files = [file for kind in ('interictal', 'preictal', 'test') for file in fu.find_feature_files(folder, kind)]
    feature_type = os.path.basename(feature_set)
    if in_double:
        loader = functools.partial(load_windows, feature_type='bands')
    elif average_windows:
        loader = LOADERS.get(feature_set, LOADERS.get(feature_type, load_frames))
    else:
        loader = SIDE_BY_SIDE_LOADERS[feature_type]
    with ProcessPoolExecutor(processes) as executor:
        clips = list(executor.map(loader, [file['files'] for file in files], chunksize=8))
    if len({clip.shape for clip in clips}) != 1:
        raise ValueError("The files in {} don't all have the same number of rows and columns".format(folder))

    precision = 'float64' if average_windows else 'float32'  # The windows side by side take 12 times the space
    data = {'X': np.concatenate([clip.to_numpy(dtype=precision) for clip in clips]),
            'clips': np.array([file['segment'] for file in files]), 'fingerprint': np.array(current)}
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    temporary = '{}.{}.npz'.format(cache_file, os.getpid())  # Another run may be reading or writing the same file
    np.savez(temporary, **data)
    os.replace(temporary, cache_file)
    return data


def load_summary(feature_set, subject, processes=1):
    """
    Summarizes the fft and bands features over the channels, so that every subject has the same columns: the mean, SD,
    smallest and largest value of each band of the relative spectra, of each bands feature and of the correlations of the
    signal and of the spectra, and then four eigenvalues of each kind of correlation, divided by the number of channels.
    See load_folder.
    """
    parent = os.path.dirname(feature_set)
    bands_set = os.path.join(parent, 'bands')
    if not os.path.isdir(feature_folder(bands_set, subject)):
        bands_set = 'bands'  # They don't depend on the normalization, so subject_norm has none
    folders = [load_folder(name, subject, processes) for name in (os.path.join(parent, 'fft'), bands_set)]
    if not np.array_equal(folders[0]['clips'], folders[1]['clips']):
        raise ValueError("The fft and bands features don't have the same clips of {}".format(subject))
    is_test = np.repeat(['_test_' in clip for clip in folders[0]['clips']], FRAMES_PER_CLIP)
    X, X_bands = (fill_missing_values(folder['X'], ~is_test, FRAMES_PER_CLIP, method).astype('float32')
                  for folder, method in zip(folders, ('interpolate', 'median')))
    X = fft.relative_spectrum(pd.DataFrame(X)).to_numpy()

    n_channels = fft.count_channels(X.shape[1])
    n_pairs = n_channels * (n_channels - 1) // 2
    signal, signal_eigenvalues, spectra, spectra_eigenvalues, bands_hz = np.split(
        X, np.cumsum([n_pairs, n_channels, n_pairs, n_channels]), axis=1)
    blocks = [bands_hz.reshape(len(X), n_channels, -1), X_bands.reshape(len(X), n_channels, -1),
              signal[:, :, None], spectra[:, :, None]]
    summaries = [function(block, axis=1) for block in blocks for function in (np.mean, np.std, np.min, np.max)]
    # The smallest and the three largest
    summaries += [values[:, [0, -3, -2, -1]] / n_channels for values in (signal_eigenvalues, spectra_eigenvalues)]
    return {'X': np.hstack(summaries), 'clips': folders[0]['clips'],
            'fingerprint': np.array('-'.join(str(folder['fingerprint']) for folder in folders))}


def load_matrix(subject, feature_sets, relative_spectrum=False, fill_missing='median', processes=1,
                average_windows=True, double_precision=False):
    """
    Loads the matrix of a subject.
    :param subject: The name of the subject.
    :param feature_sets: The feature sets in the order the columns should have, see load_folder.
    :param relative_spectrum: If True, fft.relative_spectrum is applied to the fft features. 'fft_max' already has
                              relative spectra.
    :param fill_missing: 'median' or 'interpolate', see fill_missing_values. 'interpolate windows' does the same with the
                         windows of the frames, before they are averaged.
    :param processes: The number of processes for reading files which aren't in the cache.
    :param average_windows: If False, the windows of a frame are side by side instead of combined.
    :param double_precision: Round to single precision at the end, like eeg-model does, and not before the spectra are
                             made relative. Only the last digit changes, but some models are sensitive to it.
    :return: A Matrix.
    """
    average_later = average_windows and fill_missing == 'interpolate windows'
    folders = [load_folder(feature_set, subject, processes, average_windows and not average_later,
                           double_precision)
               for feature_set in feature_sets]
    clips = folders[0]['clips']
    if any(not np.array_equal(folder['clips'], clips) for folder in folders):
        raise ValueError("The folders {} don't have the same clips of {}".format(feature_sets, subject))
    if len({len(folder['X']) for folder in folders}) != 1:
        raise ValueError("The folders {} don't have the same number of frames per clip".format(feature_sets))
    is_test = np.array(['_test_' in clip for clip in clips])
    frames = len(folders[0]['X']) // len(clips)
    test_rows = np.repeat(is_test, frames)
    windows = 1 if average_windows else 12

    blocks, groups = [], []
    for feature_set, folder in zip(feature_sets, folders):
        X = fill_missing_values(folder['X'], ~test_rows, frames, fill_missing.removesuffix(' windows'))
        if average_later:
            X = X.reshape(len(X), 12, -1).mean(axis=1)
        if not double_precision:
            X = X.astype('float32')
        if relative_spectrum and base_type(feature_set) == 'fft' and not feature_set.endswith('_max'):
            X = fft.relative_spectrum(pd.DataFrame(X), windows).to_numpy()
        blocks.append(X.astype('float32'))
        groups.append(np.tile(column_groups(feature_set, X.shape[1] // windows, subject), windows))
    X = np.hstack(blocks)

    names = dataset.load_recordings([feature_folder(feature_set, subject) for feature_set in feature_sets])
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
