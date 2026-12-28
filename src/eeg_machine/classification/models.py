"""
Module with the models of the experiments. MODELS has the function of each model 'type' in a config.

Such a function gets the Training data and the other settings of the model as keyword arguments. It returns a function
that takes a matrix of features and returns the probability that each row is preictal. A model never gets the held-out
data while it's trained.
"""

# Built-in/Generic Imports
from dataclasses import dataclass

# Libs
import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Own modules
from eeg_machine.datasets.dataset import recording_number


@dataclass
class Training:
    """
    The training data. *y*, *clips* and *recordings* have one value per row of *X*, and *groups* has the name of the
    group of each column, see matrix.column_groups.
    """
    X: np.ndarray
    y: np.ndarray
    clips: np.ndarray
    recordings: np.ndarray
    groups: np.ndarray


def group_scale(groups, group_weights):
    """
    The factor for each standardized column that gives the squared distance between two rows the weights of the groups.
    The weights are divided by their sum, so the distance doesn't grow with the number of columns. Groups that aren't in
    *group_weights* have a weight of 1, and a weight of 0 leaves a group out.
    """
    unknown = set(group_weights) - set(groups)
    if unknown:
        raise ValueError("Unknown groups in group_weights: {}".format(sorted(unknown)))
    weights = np.array([group_weights.get(group, 1) for group in groups], dtype=float)
    return np.sqrt(weights / weights.sum())


def time_weights(recordings, y, time_ratio):
    """
    The weight of each row. It rises in equal ratios from the first to the last preictal recording, which counts
    *time_ratio* times as much as the first. The mean over the preictal rows is 1. Interictal rows have a weight of 1,
    because their order in time isn't known.
    """
    weights = np.ones(len(y))
    preictal = y == 1
    names = sorted(set(recordings[preictal]), key=recording_number)
    ramp = dict(zip(names, time_ratio ** np.linspace(0, 1, len(names))))
    weights[preictal] = [ramp[name] for name in recordings[preictal]]
    weights[preictal] /= weights[preictal].mean()
    return weights


def svm(training, C, gamma, group_weights=None, time_ratio=1):
    """
    A support vector machine with an RBF kernel on standardized features.
    :param gamma: The gamma of the kernel, for the mean squared difference of the features instead of the sum.
    :param group_weights: A dictionary from the name of a group of features to its weight, see group_scale.
    :param time_ratio: How much more the last preictal recording counts than the first, see time_weights.
    """
    scaler = StandardScaler().fit(training.X.astype(float))
    scale = group_scale(training.groups, group_weights or {})

    def prepare(X):
        return scaler.transform(X.astype(float)) * scale

    model = SVC(C=C, gamma=gamma, cache_size=1000)
    model.fit(prepare(training.X), training.y,
              sample_weight=time_weights(training.recordings, training.y, time_ratio))
    return lambda X: expit(2 * model.decision_function(prepare(X)))


MODELS = {'svm': svm}


def fit(training, settings):
    """Trains the model described by *settings*, a dictionary with the 'type' of the model and its other settings."""
    settings = dict(settings)
    model_type = settings.pop('type')
    if model_type not in MODELS:
        raise ValueError("Unknown type of model {!r}, use one of {}".format(model_type, sorted(MODELS)))
    return MODELS[model_type](training, **settings)
