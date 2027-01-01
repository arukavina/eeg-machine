"""
The models. MODELS has the function for each 'type' of model in a config.

Such a function gets the Training data and the other settings of the model. It returns a function that takes a matrix of
features and returns the probability that each row is preictal. A model never learns from the held-out clips. But with
'joint' as standardize_by, their features count for the mean and SD that all features are standardized with.
"""

import functools

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier

from eeg_machine.classification import network
from eeg_machine.classification.bagged_ridge import BaggedRidge
from eeg_machine.datasets.dataset import recording_number


class Training:
    """
    The training data. *y*, *clips* and *recordings* have one value per row of *X*, and *groups* has the name of the
    group of each column, see matrix.column_groups. Each clip has *frames* consecutive rows.

    Several models can be trained on the same data. It keeps what they have in common, so that it's calculated once.
    """

    def __init__(self, X, y, clips, recordings, groups, frames, weights=None, reference=None, standardized=False,
                 keep_distances=False):
        """
        :param weights: The weight of each row, only used by logistic, xgboost and averages of them.
        :param reference: The rows that give the mean and SD for the standardization, *X* by default.
        :param standardized: If True, the features are standardized already and the models use them as they are.
        :param keep_distances: Keep the squared distances between the rows for the next SVM. They need several GB.
        """
        self.X, self.y, self.clips, self.recordings, self.groups = X, y, clips, recordings, groups
        self.frames, self.weights, self.standardized = frames, weights, standardized
        self.reference = X if reference is None else reference
        self.keep_distances = keep_distances
        self.distances = {}

    def columns(self, columns):
        """The same data with only some of the columns."""
        return Training(self.X[:, columns], self.y, self.clips, self.recordings, self.groups[columns], self.frames,
                        self.weights, self.reference[:, columns], self.standardized)

    @functools.cached_property
    def center_and_scale(self):
        if self.standardized:
            return 0, 1
        scale = self.reference.std(axis=0, dtype=float)
        return self.reference.mean(axis=0, dtype=float), np.where(scale < 1e-8, 1, scale)

    def standardize(self, X, limit=np.inf):
        """Standardizes the columns of *X* with the mean and SD of the training data and cuts them at +-*limit*."""
        center, scale = self.center_and_scale
        return np.clip((X - center) / scale, -limit, limit).astype('float32')

    def squared_distances(self, X, group, limit):
        """The squared distances from the rows of *X* to the training rows, for the standardized columns of a group."""
        key = id(X), group, limit
        if key in self.distances:
            return self.distances[key][1]
        columns = self.groups == group
        distances = squared_distances(self.standardize(X, limit)[:, columns],
                                      self.standardize(self.X, limit)[:, columns])
        if self.keep_distances:
            self.distances[key] = X, distances  # With X, because the id of a deleted array can be used again
        return distances

    @functools.cached_property
    def basis(self):
        """The training rows in the coordinates described in logistic, and the function that converts other rows to them."""
        root = np.sqrt(self.X.shape[1])
        P = self.standardize(self.X) / root
        if len(P) < P.shape[1]:
            sizes, vectors = eigh((P @ P.T).astype(float))
            used = sizes > sizes[-1] * 1e-7
            vectors, lengths = vectors[:, used], np.sqrt(sizes[used])
            return vectors * lengths, lambda X: (self.standardize(X) / root @ P.T) @ vectors / lengths
        sizes, vectors = eigh((P.T @ P).astype(float))
        vectors = vectors[:, sizes > sizes[-1] * 1e-7].astype('float32')
        return P @ vectors, lambda X: self.standardize(X) / root @ vectors


def squared_distances(A, B):
    """The squared distance from each row of *A* to each row of *B*."""
    return np.maximum((A**2).sum(axis=1)[:, None] + (B**2).sum(axis=1) - 2 * A @ B.T, 0)


def share_of_groups(groups, group_weights=None):
    """
    The weight of the squared differences of each group of columns. The weights are divided by their sum over all columns,
    so the distance doesn't grow with the number of columns. Groups that aren't in *group_weights* have a weight of 1, and a
    weight of 0 leaves a group out.
    """
    group_weights = group_weights or {}
    names, counts = np.unique(groups, return_counts=True)
    unknown = set(group_weights) - set(names)
    if unknown:
        raise ValueError("Unknown groups in group_weights: {}".format(sorted(unknown)))
    weights = np.array([group_weights.get(name, 1) for name in names], dtype=float)
    return dict(zip(names.tolist(), weights / (weights @ counts)))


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


def row_weights(training, time_ratio):
    """The weights of the training data, multiplied by those of time_weights. None if all rows count the same."""
    if time_ratio == 1:
        return training.weights
    weights = time_weights(training.recordings, training.y, time_ratio)
    return weights if training.weights is None else weights * training.weights


def fit_svm(training, distances, C, gamma, time_ratio):
    """
    Trains an SVM with an RBF kernel. The kernel is calculated here, which is much faster than in scikit-learn.
    :param distances: A function that returns the squared distances from the rows of a matrix to the training rows.
    """
    def kernel(X):
        return np.exp(-gamma * distances(X).astype(float))

    model = SVC(C=C, kernel='precomputed', cache_size=200)
    model.fit(kernel(training.X), training.y,
              sample_weight=time_weights(training.recordings, training.y, time_ratio))
    return lambda X: expit(2 * model.decision_function(kernel(X)))


def weighted_distances(training, X, group_weights, limit=np.inf):
    return sum(np.float32(share) * training.squared_distances(X, group, limit)
               for group, share in share_of_groups(training.groups, group_weights).items() if share)


def svm(training, C, gamma, group_weights=None, time_ratio=1, limit=np.inf):
    """
    A support vector machine with an RBF kernel on standardized features.
    :param gamma: The gamma of the kernel, for the mean squared difference of the features instead of the sum.
    :param group_weights: A dictionary from the name of a group of features to its weight, see share_of_groups.
    :param time_ratio: How much more the last preictal recording counts than the first, see time_weights.
    :param limit: The standardized features are cut at +- this value.
    """
    return fit_svm(training, lambda X: weighted_distances(training, X, group_weights, limit), C, gamma, time_ratio)


def kmeans_svm(training, clusters, C, gamma, group_weights=None, time_ratio=1, share=0.25):
    """
    The SVM with more features: the distances of a row to the centers of clusters of the training rows.
    :param clusters: The number of clusters, at most a quarter of the training rows.
    :param share: The weight of all these distances together in the kernel. The other features have the rest.
    """
    P = scale_groups(training, training.X, group_weights)
    n_clusters = min(clusters, len(P) // 4)
    kmeans = KMeans(n_clusters, n_init=3, max_iter=50, random_state=0).fit(P)
    to_centers = kmeans.transform(P)
    centers = Training(to_centers, training.y, training.clips, training.recordings,
                       np.repeat('clusters', n_clusters), training.frames)

    def distances(X):
        new = kmeans.transform(scale_groups(training, X, group_weights))
        return ((1 - share) * weighted_distances(training, X, group_weights)
                + share * weighted_distances(centers, new, None))

    return fit_svm(training, distances, C, gamma, time_ratio)


def scale_groups(training, X, group_weights):
    """Standardizes *X* and scales its columns so that squared distances have the weights of the groups, 1 on average."""
    shares = share_of_groups(training.groups, group_weights)
    scale = np.sqrt([shares[group] * len(training.groups) for group in training.groups])
    return training.standardize(X) * scale.astype('float32')


def logistic(training, alpha, l1_ratio=0, class_weight=None, divide=True, standardize=True, max_iter=500, tol=1e-4,
             solver='auto', decision=False, time_ratio=1):
    """
    Logistic regression on standardized features.

    With an L2 penalty the weights of the features are always a combination of the training rows. So the model can be
    solved in the coordinates of these rows, which is much faster with many features. The solver usually stops before it
    has converged, so the coordinates change the scores a little. Other models are therefore fitted like they were when
    their results were recorded, on the features themselves.
    :param alpha: The strength of the penalty.
    :param divide: Divide the features by the square root of their number, so that the same alpha suits any number.
    :param standardize: If False, the features are used as they are.
    :param decision: Return the log-odds instead of the probabilities.
    :param time_ratio: How much more the last preictal recording counts than the first, see time_weights.
    """
    if not standardize:
        P, convert = training.X.astype(float), lambda X: X.astype(float)
    elif not divide:
        P, convert = training.standardize(training.X), training.standardize
    elif training.standardized:
        root = np.sqrt(training.X.shape[1])
        P, convert = training.X / root, lambda X: X / root
    else:
        P, convert = training.basis
    model = LogisticRegression(alpha=alpha, l1_ratio=l1_ratio, class_weight=class_weight, max_iter=max_iter, tol=tol,
                               solver=solver, random_state=0)
    model.fit(P, training.y, sample_weight=row_weights(training, time_ratio))
    if decision:
        return lambda X: model.decision_function(convert(X))
    return lambda X: model.predict_proba(convert(X))[:, 1]


def xgboost(training, n_estimators=100, max_depth=3, learning_rate=0.1, colsample_bytree=0.1, max_bin=32,
            class_weight=None, random_state=0, time_ratio=1):
    """Boosted trees. The columns that a tree gets depend on their order. For *time_ratio* see time_weights."""
    balance = (training.y == 0).sum() / training.y.sum() if class_weight == 'balanced' else 1
    model = XGBClassifier(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
                          colsample_bytree=colsample_bytree, max_bin=max_bin, scale_pos_weight=balance, n_jobs=1,
                          random_state=random_state)
    model.fit(training.X, training.y, sample_weight=row_weights(training, time_ratio))
    return lambda X: model.predict_proba(X)[:, 1]


def extra_trees(training, n_estimators=500, min_samples_leaf=3):
    model = ExtraTreesClassifier(n_estimators, min_samples_leaf=min_samples_leaf, max_features='sqrt', n_jobs=1,
                                 random_state=0).fit(training.X, training.y)
    return lambda X: model.predict_proba(X)[:, 1]


def add_roots_and_squares(training, limit=10):
    """
    Adds the signed square root and the square of every standardized feature.
    :return: The new Training data and the function that converts other rows. Only those are cut at +-*limit* again.
    """
    def expand(X):
        X = training.standardize(X, limit)
        return np.hstack([X, np.sign(X) * np.sqrt(np.abs(X)), X**2])

    expanded = Training(expand(training.X), training.y, training.clips, training.recordings,
                        np.tile(training.groups, 3), training.frames)
    scaled = Training(expanded.standardize(expanded.X), training.y, training.clips, training.recordings,
                      expanded.groups, training.frames, standardized=True)
    return scaled, lambda X: expanded.standardize(expand(X), limit)


def elastic_net(training, lam=1e-3, mix=0.1, steps=500, limit=10, roots_and_squares=False, time_ratio=1):
    """
    Logistic regression with a mixed L1 and L2 penalty, solved with FISTA. It doesn't run until convergence,
    so the number of steps is part of the model.
    :param lam: The strength of the penalty.
    :param mix: The share of the L1 penalty.
    :param limit: The standardized features are cut at +- this value.
    :param roots_and_squares: See add_roots_and_squares.
    :param time_ratio: How much more the last preictal recording counts than the first, see time_weights.
    """
    if roots_and_squares:
        training, convert = add_roots_and_squares(training)
        predict = elastic_net(training, lam, mix, steps, np.inf, time_ratio=time_ratio)
        return lambda X: predict(convert(X))

    A, y = training.standardize(training.X, limit), training.y
    n, p = A.shape
    weights = time_weights(training.recordings, y, time_ratio).astype('float32')
    direction = np.random.default_rng(0).normal(size=p).astype('float32')
    for _ in range(20):
        direction = A.T @ (weights * (A @ direction))
        direction /= np.linalg.norm(direction)
    curvature = float(direction @ (A.T @ (weights * (A @ direction)))) / n / 4 * 1.05 + .25 + lam

    coef = ahead = np.zeros(p, 'float32')
    intercept = intercept_ahead = float(np.log(y.mean() / (1 - y.mean())))
    momentum = 1
    for _ in range(steps):
        error = (expit(A @ ahead + intercept_ahead) - y).astype('float32') * weights
        step = ahead - (A.T @ error / n + lam * (1 - mix) * ahead) / curvature
        new = np.sign(step) * np.maximum(np.abs(step) - lam * mix / curvature, 0)
        new_intercept = intercept_ahead - error.mean() / curvature
        new_momentum = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        ahead = new + (momentum - 1) / new_momentum * (new - coef)
        intercept_ahead = new_intercept + (momentum - 1) / new_momentum * (new_intercept - intercept)
        coef, intercept, momentum = new, new_intercept, new_momentum
    return lambda X: expit(training.standardize(X, limit) @ coef + intercept)


def bagged_ridge(training, n_models=50, feature_share=0.5, penalty=0.1, random_state=0, roots_and_squares=False):
    """See bagged_ridge.BaggedRidge, which standardizes the features itself, and add_roots_and_squares."""
    convert, limit = np.asarray, 10
    if roots_and_squares:
        (training, convert), limit = add_roots_and_squares(training), np.inf
    model = BaggedRidge(n_models, feature_share, penalty, random_state, limit)
    model.fit(pd.DataFrame(training.X, index=pd.Index(training.recordings, name='recording')), training.y)
    return lambda X: model.predict_proba(convert(X))[:, 1]


def knn(training, neighbors, group_weights=None):
    """
    The share of preictal rows among the nearest training rows, at most half of them. One row with the share of the whole
    training data is added, so that no score is 0.
    """
    P = scale_groups(training, training.X, group_weights)
    k = min(neighbors, len(P) // 2)

    def predict(X):
        distances = squared_distances(scale_groups(training, X, group_weights), P)
        nearest = np.argpartition(distances, k - 1, axis=1)[:, :k]
        return (training.y[nearest].sum(axis=1) + training.y.mean()) / (k + 1)
    return predict


def neural_network(training, layers, epochs, starts, group_weights=None, whiten=(), neighbors=False):
    """
    A neural network, see network.py. The probability is the mean of several networks with other random starts.
    :param layers: The sizes of the hidden layers.
    :param whiten: Groups of columns that are replaced by their principal components, all with an SD of 1.
    :param neighbors: If True, each row also gets the features of the row before and after it in the clip.
    """
    P = scale_groups(training, training.X, group_weights)
    first = np.flatnonzero(np.isin(training.groups, whiten))
    if len(whiten):
        rest = np.setdiff1d(np.arange(P.shape[1]), first)
        sizes, vectors = np.linalg.eigh(np.cov(P[:, first].astype(float).T, bias=True))
        vectors /= np.sqrt(np.maximum(sizes, 1e-10))

    def prepare(X):
        X = scale_groups(training, X, group_weights)
        if len(whiten):
            X = np.hstack([X[:, first] @ vectors, X[:, rest]])
        if neighbors:
            X = network.add_neighbors(X, training.frames)
        return X.astype('float32')

    P = prepare(training.X)
    networks = [network.train(P, training.y, layers, epochs, seed) for seed in range(starts)]

    def predict(X):
        Q = prepare(X)
        return np.mean([network.predict(weights, Q) for weights in networks], axis=0)
    return predict


def random_halves(training, model, masks=10, share=0.5, seed=3700):
    """The mean of the same model, trained on random parts of the columns."""
    n = training.X.shape[1]
    parts = [np.sort(np.random.default_rng(seed + i).permutation(n)[:int(n * share)]) for i in range(masks)]
    models = [fit(training.columns(columns), model) for columns in parts]
    return lambda X: np.mean([predict(X[:, columns]) for predict, columns in zip(models, parts)], axis=0)


def best_features(training, n, model):
    """The model on the *n* columns that separate the classes best: the AUC of the means of the clips is furthest from .5."""
    means = training.X.reshape(-1, training.frames, training.X.shape[1]).mean(axis=1)
    y = training.y[::training.frames]
    n_preictal = y.sum()
    ranks = rankdata(means, axis=0)[y == 1].sum(axis=0)
    auc = (ranks - n_preictal * (n_preictal + 1) / 2) / (n_preictal * (len(y) - n_preictal))
    columns = np.argsort(-np.abs(auc - .5), kind='stable')[:n]
    predict = fit(training.columns(columns), model)
    return lambda X: predict(X[:, columns])


def average(training, members, of='probabilities'):
    """The mean probability of several models. The other values of *of* need whole clips, see scoring.score_clips."""
    if of != 'probabilities':
        raise ValueError("An average of {} can't be a part of another model".format(of))
    models = [fit(training, member) for member in members]
    return lambda X: np.mean([predict(X) for predict in models], axis=0)


MODELS = {'svm': svm, 'kmeans_svm': kmeans_svm, 'logistic': logistic, 'xgboost': xgboost, 'extra_trees': extra_trees,
          'elastic_net': elastic_net, 'bagged_ridge': bagged_ridge, 'knn': knn, 'network': neural_network,
          'random_halves': random_halves, 'best_features': best_features, 'average': average}


def fit(training, settings):
    """Trains the model described by *settings*, a dictionary with the 'type' of the model and its other settings."""
    settings = dict(settings)
    model_type = settings.pop('type')
    if model_type not in MODELS:
        raise ValueError("Unknown type of model {!r}, use one of {}".format(model_type, sorted(MODELS)))
    return MODELS[model_type](training, **settings)
