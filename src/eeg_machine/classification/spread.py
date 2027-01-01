"""
The spread and the position of the scores between subjects, learned from scores of training clips. The log-odds of a
subject's scores are multiplied by a slope. A slope below 1 brings the scores closer together. Then an offset can be
subtracted from them.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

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


def learn_offsets(tables):
    """
    How much to subtract from the log-odds of each subject, after their median was moved to 0. The median clip of a
    subject that the model predicts well is almost surely interictal, so it should score lower than the median clip of a
    subject that it can't predict.

    If the scores of both classes are normal and d SDs apart, the evidence of a clip in the middle of the interictal
    ones is -d**2 / 2. An AUC from a few recordings is uncertain, so three quarters of d are the mean of all subjects.
    :param tables: See learn_slopes. The DataFrames also have the column fold.
    :return: A dictionary from subject to offset.
    """
    distances = {}
    for subject in tables[0]:
        aucs = [roc_auc_score(fold['y'], fold['score']) for by_subject in tables if len(by_subject[subject])
                for _, fold in by_subject[subject].groupby('fold') if fold['y'].nunique() == 2]
        if aucs:
            distances[subject] = np.sqrt(2) * norm.ppf(np.clip(np.mean(aucs), .5, .985))
    if not distances:
        raise ValueError("The offsets can't be learned, every subject has too few recordings")
    mean = np.mean(list(distances.values()))
    return {subject: ((distances.get(subject, mean) + 3 * mean) / 4)**2 / 2 for subject in tables[0]}


def log_odds(scores):
    return logit(np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6))


def apply_slope(scores, slope):
    return expit(slope * log_odds(scores))
