"""
Module for training the models of an experiment on one subject and scoring the clips that were held out, or the test clips.

The result is a part: a csv file in output/replication/parts with one row per clip. The name of the file depends on the
settings, the feature files and the code that decides the scores, so a finished part is only used again if all of them are the
same. Changes of comments and docstrings don't count.
"""

# Built-in/Generic Imports
import ast
import functools
import hashlib
import inspect
import json
import os
import random
import sys

# Libs
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import ks_2samp, rankdata

# Own modules
from eeg_machine.classification import bagged_ridge, models, network, validation
from eeg_machine.datasets import dataset
from eeg_machine.datasets import matrix as mx
from eeg_machine.features import fft
from eeg_machine.util import file_utils as fu

PARTS_DIR = os.path.join(fu.OUTPUT_DIR, 'replication', 'parts')

# The settings of a config that decide the training data, with their defaults. All of them can be different per subject
DATA_SETTINGS = {'features': None,
                 'average_windows': True,
                 'relative_spectrum': False,
                 'fill_missing': 'median',
                 'double_precision': False,
                 'leave_out': [],  # Groups of columns
                 'leave_out_recordings': [],
                 'drop_most_shifted': 0,  # A share of the columns
                 'frames': {},  # 'training' and 'scoring': 'all' or 'every second'
                 'interictal_per_preictal': None,
                 'standardize_by': 'training',  # Or 'own', 'joint'
                 'train_on': None}  # A list of pairs (subject, its features). By default only the subject itself
MODEL_SETTINGS = {'model': None, 'clip_score': 'mean'}

# The seed for the choice of interictal clips when training for the test clips, the same as in eeg-model
TEST_SEED = 2806


def clip_probability(p):
    return np.clip(p, 1e-6, 1 - 1e-6)


# How the scores of the frames become the score of a clip. Each one takes an array clips x frames
CLIP_SCORES = {'mean': lambda p: p.mean(axis=1),
               'median': lambda p: np.median(p, axis=1),
               'max': lambda p: p.max(axis=1),
               'rms': lambda p: np.sqrt((p**2).mean(axis=1)),
               'p-norm 6': lambda p: (p**6).mean(axis=1)**(1 / 6),
               'noisy or': lambda p: 1 - np.exp(np.log(np.clip(1 - p, 1e-9, 1)).mean(axis=1)),
               'log-odds': lambda p: expit(logit(clip_probability(p)).mean(axis=1))}

# How the scores of several models are averaged. Each one takes an array models x clips
AVERAGES = {'scores': lambda scores: np.mean(scores, axis=0),
            'log-odds': lambda scores: expit(logit(clip_probability(np.asarray(scores))).mean(axis=0)),
            'ranks': lambda scores: rankdata(scores, axis=1).mean(axis=0) / np.shape(scores)[1]}


def score_clips(training, X, frames, model, clip_score='mean'):
    """
    Trains a model and scores clips.
    :param training: The models.Training data.
    :param X: The features of the clips, with *frames* rows for each.
    :param model: The settings of the model. An average has 'members' and what is averaged: the 'probabilities' of the
                  frames, or the 'log-odds' or 'ranks' of the clips. Its members can have 'leave_out' and 'clip_score'.
    :param clip_score: A key of CLIP_SCORES, or 'decision' for a logistic regression. That is the same as 'log-odds', but
                       without cutting the probabilities of the frames before.
    :return: One score per clip.
    """
    model = dict(model)
    clip_score = model.pop('clip_score', clip_score)
    if clip_score == 'decision':
        return expit(score_clips(training, X, frames, {**model, 'decision': True}, 'mean'))
    leave_out = model.pop('leave_out', [])
    if leave_out:
        keep = kept_columns(training.groups, leave_out)
        training, X = training.columns(keep), X[:, keep]
    of = model.get('of', 'probabilities')
    if of != 'probabilities':
        return AVERAGES[of]([score_clips(training, X, frames, member, clip_score) for member in model['members']])
    return CLIP_SCORES[clip_score](models.fit(training, model)(X).reshape(-1, frames))


def kept_columns(groups, leave_out):
    unknown = set(leave_out) - set(groups)
    if unknown:
        raise ValueError("Unknown groups in leave_out: {}".format(sorted(unknown)))
    return ~np.isin(groups, leave_out)


@functools.lru_cache(maxsize=1)
def load_matrix(subject, settings):
    """
    Keeps the last matrix, because a worker often trains several parts of a subject in a row.
    :param settings: The DATA_SETTINGS of the subject as json, because the cache needs a text.
    """
    settings = json.loads(settings)
    matrix = mx.load_matrix(subject, settings['features'], settings['relative_spectrum'], settings['fill_missing'],
                            average_windows=settings['average_windows'],
                            double_precision=settings['double_precision'])
    keep = kept_columns(matrix.groups, settings['leave_out'])
    if settings['drop_most_shifted']:
        shift = shift_to_test(matrix)
        keep &= shift < np.quantile(shift[keep], 1 - settings['drop_most_shifted'])
    if not keep.all():
        matrix.X, matrix.X_test, matrix.groups = matrix.X[:, keep], matrix.X_test[:, keep], matrix.groups[keep]
    if settings['leave_out_recordings']:
        matrix = select_clips(matrix, np.flatnonzero(~np.isin(matrix.recordings, settings['leave_out_recordings'])))
    return matrix


def shift_to_test(matrix):
    """How much each feature differs between the training and the test clips. 0 is no difference, 1 is no overlap."""
    training, test = (X.reshape(-1, matrix.frames, X.shape[1]).mean(axis=1, dtype=float)
                      for X in (matrix.X, matrix.X_test))
    return ks_2samp(training, test, axis=0).statistic


def train_part(subject, settings, split, model_files):
    """
    Trains models on the training clips of a split and saves the scores of the held-out clips.
    :param settings: The DATA_SETTINGS of the subject.
    :param split: A tuple (kind, cut, seed), or None for the scores of the test clips. With a fourth element 'inner', the
                  training clips are split again, see validation.inner_folds.
    :param model_files: A list of pairs with the MODEL_SETTINGS and the file for the scores.
    """
    matrix = load_matrix(subject, json.dumps(settings))
    if is_drawn_before_split(settings):
        matrix = select_clips(matrix, draw_clips(matrix, np.arange(len(matrix.clips)), settings, seed_of(split)))

    tables = [[] for _ in model_files]
    for fold, (training, held_out) in enumerate(list_folds(matrix, subject, split)):
        if held_out is None:
            table = pd.DataFrame({'clip': matrix.test_clips})
            X = matrix.X_test
        else:
            table = pd.DataFrame({'fold': fold, 'clip': matrix.clips[held_out],
                                  'recording': matrix.recordings[held_out], 'y': matrix.y[held_out]})
            X = matrix.X[matrix.rows(held_out)]
        table['share'] = matrix.y[training].mean()
        data, X, frames = prepare(matrix, settings, split, training, X, len(model_files) > 1)
        for (model_settings, _), scores in zip(model_files, tables):
            scores.append(table.assign(score=score_clips(data, X, frames, **model_settings)))

    for (_, file), scores in zip(model_files, tables):
        os.makedirs(os.path.dirname(file), exist_ok=True)
        temporary = '{}.{}'.format(file, os.getpid())
        scores = pd.concat(scores) if scores else pd.DataFrame(columns=['clip', 'y', 'score'])
        scores.to_csv(temporary, index=False)
        os.replace(temporary, file)


def seed_of(split):
    return split[2] if split else TEST_SEED


def list_folds(matrix, subject, split):
    """Pairs (training clips, held-out clips) with the numbers of the clips. For the test clips, the second is None."""
    everything = np.arange(len(matrix.clips))
    if split is None:
        return [(everything, None)]
    if split[-1] != 'inner':
        return validation.split_clips(matrix, subject, *split)
    kind, cut, seed, _ = split
    training = everything if kind == 'test' else validation.split_clips(matrix, subject, kind, cut, seed)[0][0]
    return validation.inner_folds(matrix, training, seed)


def prepare(matrix, settings, split, training, X, keep_distances):
    """
    The data for the models.
    :param training: The numbers of the training clips.
    :param X: The features of the clips to score.
    :return: The models.Training data, the features of the clips to score and the number of their frames.
    """
    if settings['train_on']:
        center, scale = interictal_center_and_scale(matrix, training)
        return combine_subjects(settings, split), (X - center) / scale, matrix.frames

    if settings['interictal_per_preictal'] and not is_drawn_before_split(settings):
        training = draw_clips(matrix, training, settings, seed_of(split))
    training_frames, scored_frames = (select_frames(matrix.frames, settings['frames'].get(use, 'all'))
                                      for use in ('training', 'scoring'))
    A = matrix.X[(training[:, None] * matrix.frames + training_frames).ravel()]
    X = X.reshape(-1, matrix.frames, X.shape[1])[:, scored_frames].reshape(-1, X.shape[1])

    reference = None
    if settings['standardize_by'] == 'joint':
        reference = np.vstack([A, X])
    elif settings['standardize_by'] == 'own':
        # Gives the scored clips the mean and SD of the training data
        (center, scale), (own_center, own_scale) = center_and_scale(A, 1e-8), center_and_scale(X, 1e-8)
        X = ((X - own_center) / own_scale * scale + center).astype('float32')
    elif settings['standardize_by'] != 'training':
        raise ValueError("Unknown value of standardize_by: {}".format(settings['standardize_by']))

    n = len(training_frames)
    data = models.Training(A, np.repeat(matrix.y[training], n), np.repeat(matrix.clips[training], n),
                           np.repeat(matrix.recordings[training], n), matrix.groups, n, reference=reference,
                           keep_distances=keep_distances)
    return data, X, len(scored_frames)


def select_frames(frames, which):
    return np.arange(frames)[::{'all': 1, 'every second': 2}[which]]


def center_and_scale(X, smallest):
    scale = X.std(axis=0, dtype=float)
    return X.mean(axis=0, dtype=float), np.where(scale < smallest, 1, scale)


def interictal_center_and_scale(matrix, training):
    return center_and_scale(matrix.X[matrix.rows(training[matrix.y[training] == 0])], 1e-6)


load_other_matrix = functools.lru_cache(maxsize=len(fu.SUBJECTS))(load_matrix.__wrapped__)


def combine_subjects(settings, split):
    """The training clips of several subjects, each one standardized by itself and with the same total weight."""
    parts = []
    for subject, features in settings['train_on']:
        matrix = load_other_matrix(subject, json.dumps(settings | {'features': features}))
        [(training, _)] = list_folds(matrix, subject, split)
        center, scale = interictal_center_and_scale(matrix, training)
        parts.append(((matrix.X[matrix.rows(training)] - center) / scale, matrix.y[training], matrix.clips[training],
                      matrix.recordings[training]))
    X, y, clips, recordings = (np.concatenate(columns) for columns in zip(*parts))
    weights = np.concatenate([np.full(len(part[0]), len(X) / len(parts) / len(part[0])) for part in parts])
    y, clips, recordings = (np.repeat(values, matrix.frames) for values in (y, clips, recordings))
    return models.Training(X, y, clips, recordings, matrix.groups, matrix.frames, weights=weights, standardized=True)


def is_drawn_before_split(settings):
    ratio = settings['interictal_per_preictal']
    return isinstance(ratio, dict) and ratio.get('draw') == 'before split'


def draw_clips(matrix, clips, settings, seed):
    """
    Draws interictal clips at random, so that there are only a few for each preictal one.

    The experiments drew them in three ways, which give other clips with the same seed: 'permutation' takes the first ones
    after shuffling, 'choice' uses choice of numpy, and 'before split' uses sample of Python on all clips, held-out ones too.
    :param clips: The numbers of the clips to choose from.
    :return: The numbers of the preictal and the chosen interictal clips.
    """
    ratio = settings['interictal_per_preictal']
    n, draw = (ratio['clips'], ratio.get('draw', 'permutation')) if isinstance(ratio, dict) else (ratio, 'permutation')
    preictal, interictal = (clips[matrix.y[clips] == label] for label in (1, 0))
    n = min(int(n * len(preictal)), len(interictal))
    if draw == 'permutation':
        chosen = np.random.default_rng(seed).permutation(interictal)[:n]
    elif draw == 'choice':
        chosen = np.random.default_rng(seed).choice(interictal, n, replace=False)
    elif draw == 'before split':
        # In the order they were drawn, because the order of the rows changes the trees of XGBoost a little
        if n < len(interictal):
            interictal = random.Random(seed).sample(interictal.tolist(), n)
        return np.array([*interictal, *preictal])
    else:
        raise ValueError("Unknown way to draw clips: {}".format(draw))
    return np.sort(np.concatenate([preictal, chosen]))


def select_clips(matrix, clips):
    """The matrix with only some of the training clips."""
    return mx.Matrix(matrix.X[matrix.rows(clips)], matrix.clips[clips], matrix.y[clips], matrix.recordings[clips],
                     matrix.X_test, matrix.test_clips, matrix.groups, matrix.frames)


def part_file(subject, settings, model_settings, split):
    """The file for the scores of a part, see train_part. The name has a hash of everything that decides them."""
    folders = [(name, folder) for name, features in [(subject, settings['features']), *(settings['train_on'] or [])]
               for folder in features]
    if split and split[0] == 'testlike':
        folders += [(name, folder) for name in {name for name, _ in folders}
                    for folder in validation.test_likeness_sets(name)]
    fingerprints = sorted(folder_fingerprint(folder, name) for name, folder in set(folders))
    content = json.dumps([subject, settings, model_settings, split, fingerprints, code_fingerprint()], sort_keys=True)
    name = '_'.join(str(x) for x in split or ['test']).replace(' ', '-')
    return os.path.join(PARTS_DIR, subject,
                        '{}-{}.csv'.format(name, hashlib.sha256(content.encode()).hexdigest()[:16]))


@functools.lru_cache(maxsize=None)
def folder_fingerprint(feature_set, subject):
    return mx.fingerprint(mx.feature_folder(feature_set, subject))


@functools.lru_cache(maxsize=None)
def code_fingerprint():
    """A text that changes with the code that decides the scores, but not with its comments and docstrings."""
    code = [sys.modules[__name__], models, network, bagged_ridge, mx, fft.relative_spectrum,
            dataset.RecordingCrossValidator, validation.split_clips, validation.recordings_by_class,
            validation.split_blocks, validation.inner_folds, validation.calculate_test_likeness]
    text = ''
    for part in code:
        tree = ast.parse(inspect.getsource(part))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node):
                del node.body[0]
        text += ast.dump(tree)
    return hashlib.sha256(text.encode()).hexdigest()
