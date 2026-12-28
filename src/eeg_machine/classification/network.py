"""
Module with a small neural network in numpy: hidden layers with ReLU and one output for the probability of preictal. While
it's trained, half of the units are dropped and noise is added to the input, against overfitting. It's trained with Adam.
"""

# Libs
import numpy as np
from scipy.special import expit

BATCH = 128
RATE = .001
NOISE = .2  # The SD of the noise on the input
KEEP = .5  # The chance that a unit isn't dropped


def add_neighbors(X, frames):
    """Adds the features of the frame before and after each row. At the edge of a clip the frame itself is repeated."""
    clips = X.reshape(-1, frames, X.shape[1])
    last = frames - 1
    before, after = clips[:, [0, *range(last)]], clips[:, [*range(1, frames), last]]
    return np.concatenate([before, clips, after], axis=2).reshape(len(X), -1)


def train(X, y, layers, epochs, seed):
    """
    Trains a network. The order of the random draws decides the result.
    :param X: The features, float32.
    :param layers: The sizes of the hidden layers.
    :return: A list with the weights and the offsets of each layer.
    """
    rng = np.random.default_rng(seed)
    y = y.astype('float32')[:, None]
    sizes = X.shape[1], *layers, 1
    weights = []
    for n_in, n_out in zip(sizes, sizes[1:]):
        weights += [(rng.standard_normal((n_in, n_out)) * np.sqrt(2 / n_in)).astype('float32'),
                    np.zeros(n_out, 'float32')]
    weights[-2] *= .1
    weights[-1][:] = np.log(y.mean() / (1 - y.mean()))  # So that the first scores are the share of preictal rows

    means, squares = ([np.zeros_like(w) for w in weights] for _ in range(2))
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for start in range(0, len(X), BATCH):
            rows = order[start:start + BATCH]
            noisy = X[rows] + NOISE * rng.standard_normal((len(rows), X.shape[1]), dtype='float32')
            masks = [(rng.random((len(rows), n)) < KEEP).astype('float32') / KEEP for n in layers]
            step += 1
            rate = RATE * np.sqrt(1 - .999**step) / (1 - .9**step)
            for w, gradient, mean, square in zip(weights, loss_and_gradients(weights, noisy, y[rows], masks)[1],
                                                 means, squares):
                mean *= .9
                mean += .1 * gradient
                square *= .999
                square += .001 * gradient * gradient
                w -= rate * mean / (np.sqrt(square) + 1e-8)
    return weights


def loss_and_gradients(weights, X, y, masks):
    """
    The mean cross-entropy of a batch and its gradient for each array in *weights*.
    :param masks: For each hidden layer, the factor for each unit: 0 if it's dropped.
    """
    inputs, active = [X], []
    for i, mask in enumerate(masks):
        values = inputs[-1] @ weights[2*i] + weights[2*i + 1]
        active.append(mask * (values > 0))
        inputs.append(values * active[-1])
    output = inputs[-1] @ weights[-2] + weights[-1]

    error = (expit(output) - y) / len(X)
    gradients = [inputs[-1].T @ error, error.sum(axis=0)]
    for i in reversed(range(len(masks))):
        error = (error @ weights[2*i + 2].T) * active[i]
        gradients = [inputs[i].T @ error, error.sum(axis=0), *gradients]
    return float(np.mean(np.logaddexp(0, output) - y * output)), gradients


def predict(weights, X):
    """The probability of preictal for each row."""
    for i in range(0, len(weights) - 2, 2):
        X = np.maximum(X @ weights[i] + weights[i + 1], 0)
    return expit((X @ weights[-2] + weights[-1])[:, 0].astype(float))
