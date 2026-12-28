"""
Module for the spread of the scores between subjects. The log-odds of a subject's scores are multiplied by a slope,
which is learned from scores of training clips. A slope below 1 brings the scores closer together.
"""

# Libs
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

LIMITS = .1, 4


def fit_slope(log_odds, y, subjects):
    """The slope of a logistic regression with an intercept per subject, kept within LIMITS."""
    index = np.unique(subjects, return_inverse=True)[1]
    n = index.max() + 1

    def loss(parameters):
        values = parameters[0] * log_odds + parameters[1 + index]
        error = expit(values) - y
        return (np.logaddexp(0, values).sum() - (y * values).sum(),
                np.r_[(error * log_odds).sum(), np.bincount(index, error, n)])

    start = np.r_[1., np.zeros(n)]
    return minimize(loss, start, jac=True, method='L-BFGS-B', bounds=[LIMITS] + [(None, None)] * n).x[0]


def learn_slopes(tables, which):
    """
    Learns the slope of each subject.
    :param tables: For each random seed a dictionary from subject to a DataFrame with the columns y and score, for clips
                   that the model wasn't trained on. It's empty if the subject has too few recordings.
    :param which: 'own' for a slope per subject, 'common' for the same one for all, or 'between' for the geometric mean of
                  both. A subject without scores has the common one.
    :return: A dictionary from subject to slope, the geometric mean over the seeds.
    """
    logs = []
    for by_subject in tables:
        used = {subject: (log_odds(table['score']), table['y'].to_numpy(dtype=float), np.repeat(subject, len(table)))
                for subject, table in by_subject.items() if len(table)}
        if not used:
            raise ValueError("The spread can't be learned, every subject has too few recordings")
        common = np.log(fit_slope(*(np.concatenate(values) for values in zip(*used.values()))))
        own = {subject: np.log(fit_slope(*used[subject])) if subject in used else common for subject in by_subject}
        logs.append({subject: {'own': own[subject], 'common': common, 'between': (own[subject] + common) / 2}[which]
                     for subject in by_subject})
    return {subject: np.exp(np.mean([values[subject] for values in logs])) for subject in tables[0]}


def log_odds(scores):
    return logit(np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6))


def apply_slope(scores, slope):
    return expit(slope * log_odds(scores))
