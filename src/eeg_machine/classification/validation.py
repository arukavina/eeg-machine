"""
Which clips are held out, and how to compare the scores of the held-out clips.

The preictal recordings are numbered in time order, the interictal ones aren't. These kinds of splits hold out whole
recordings, with the same proportion of both classes:
    random      preictal and interictal recordings at random
    forward     the last preictal recordings, and interictal ones at random
    testlike    the last preictal recordings, and the interictal ones that look most like the test clips
    first       the first preictal recordings, and interictal ones at random
These make folds, so that every clip is held out once:
    recording   folds of whole recordings
    segment     folds of clips, so clips of one recording can be in both the training and the held-out data
    blocks      each fold has the next part of the preictal and of the interictal recordings, by their numbers
    random_blocks   the same, with the recordings shuffled
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from eeg_machine.datasets import matrix as mx
from eeg_machine.datasets.dataset import RecordingCrossValidator, recording_number

TIME_KINDS = ('random', 'forward', 'testlike', 'first')
FOLD_KINDS = ('recording', 'segment', 'blocks', 'random_blocks')
N_FOLDS = 5
SPLIT = ['kind', 'cut', 'seed']

# For test sets with unknown class shares, see draw_test_set. The numbers of clips are in the names of the files
TEST_CLIPS = {'Dog_1': 502, 'Dog_2': 1000, 'Dog_3': 907, 'Dog_4': 990, 'Dog_5': 191, 'Patient_1': 195, 'Patient_2': 150}
PREICTAL_SHARES = .02, .3

# The features that tell how much a recording looks like the test clips. They are the same for every experiment, so that
# all experiments hold out the same clips
TEST_LIKENESS_FEATURES = {'Dog': ['fft', 'wavelets', 'xcorr'],
                          'Patient': ['subject_norm/fft', 'subject_norm/wavelets', 'subject_norm/xcorr']}


def list_splits(validation):
    """The splits of the 'validation' part of a config, as tuples (kind, cut, seed). Folds have no cut."""
    unknown = set(validation['splits']) - {*TIME_KINDS, *FOLD_KINDS}
    if unknown:
        raise ValueError("Unknown splits: {}".format(sorted(unknown)))
    return [(kind, cut, seed) for kind in validation['splits']
            for cut in (validation['cuts'] if kind in TIME_KINDS else ['folds'])
            for seed in range(1 if kind == 'blocks' else validation['seeds'])]  # Nothing is random in blocks


def split_clips(matrix, subject, kind, cut, seed):
    """
    Splits the training clips of a subject.
    :param matrix: The Matrix of the subject. Only its labels, clips and recordings are used.
    :param cut: The part of the preictal recordings used for training, 'half' or 'two thirds'.
    :return: A list of pairs (training clips, held-out clips) with the numbers of the clips. Folds give several pairs.
    """
    if kind in ('blocks', 'random_blocks'):
        return split_blocks(matrix, seed if kind == 'random_blocks' else None)
    if kind in FOLD_KINDS:
        recordings = matrix.recordings if kind == 'recording' else matrix.clips
        labels = pd.DataFrame({'Preictal': matrix.y}, index=pd.Index(recordings, name='recording'))
        return list(RecordingCrossValidator(labels, n_splits=N_FOLDS, shuffle=True, random_state=seed))

    preictal, interictal = recordings_by_class(matrix)
    n = len(preictal)
    if n < 2:
        raise ValueError("{} needs at least two preictal recordings to split them".format(subject))
    n_training = {'half': n // 2, 'two thirds': min(n - 1, round(2*n/3))}[cut]
    n_held_out = n - n_training
    n_interictal = round(len(interictal) * n_held_out / n)

    # The order of the random draws decides which clips are held out, so changing it changes all results
    rng = np.random.default_rng(100 + seed if kind == 'first' else seed)
    if kind == 'random':
        held_out = list(rng.permutation(preictal)[n_training:])
    elif kind == 'first':
        held_out = preictal[:n_held_out]
    else:
        held_out = preictal[n_training:]

    interictal = rng.permutation(interictal)
    if kind == 'testlike':
        # A random fifth always stays in the training data, so that the seeds differ
        candidates = interictal[round(len(interictal)/5):]
        likeness = load_test_likeness(subject)[candidates].sort_values()
        held_out += list(likeness.index[-min(n_interictal, len(candidates)):])
    else:
        held_out += list(interictal[:n_interictal])

    is_held_out = np.isin(matrix.recordings, held_out)
    return [(np.flatnonzero(~is_held_out), np.flatnonzero(is_held_out))]


def recordings_by_class(matrix):
    """The names of the preictal and of the interictal recordings, in the order of their numbers."""
    return [sorted(set(matrix.recordings[matrix.y == label]), key=recording_number) for label in (1, 0)]


def split_blocks(matrix, seed):
    """Folds of consecutive recordings of each class, or of shuffled ones if there is a seed. See split_clips."""
    by_class = recordings_by_class(matrix)
    if seed is not None:
        by_class = [np.random.default_rng(seed).permutation(names) for names in by_class]
    n_folds = min(N_FOLDS, len(by_class[0]))
    folds = []
    for parts in zip(*(np.array_split(names, n_folds) for names in by_class)):
        is_held_out = np.isin(matrix.recordings, np.concatenate(parts))
        folds.append((np.flatnonzero(~is_held_out), np.flatnonzero(is_held_out)))
    return folds


def inner_folds(matrix, clips, seed):
    """
    Splits the training clips again into 3 folds of whole recordings, to learn the spread of the scores without the
    held-out clips. See spread.py.
    :param clips: The numbers of the training clips.
    :return: The same as split_clips. The list is empty if one of the classes has only one recording.
    """
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(clips), int)
    for label in (0, 1):
        of_class = matrix.y[clips] == label
        names = np.unique(matrix.recordings[clips][of_class])
        if len(names) < 2:
            return []
        for i, name in enumerate(rng.permutation(names)):
            fold[of_class & (matrix.recordings[clips] == name)] = i % 3
    return [(clips[fold != i], clips[fold == i]) for i in range(3) if (fold == i).any()]


def test_likeness_sets(subject):
    return TEST_LIKENESS_FEATURES[subject.split('_')[0]]


def load_test_likeness(subject, processes=1):
    """
    How much each interictal recording looks like the test clips: the log-odds of a classifier that tells training from
    test clips, for clips it wasn't trained on. It never sees the preictal clips.
    :return: A Series with the mean of each recording. It's kept in the cache until the features change.
    """
    sets = test_likeness_sets(subject)
    fingerprints = '-'.join(mx.fingerprint(mx.feature_folder(name, subject))[:12] for name in sets)
    cache_file = os.path.join(mx.CACHE_DIR, 'test_likeness', '{}-{}.csv'.format(subject, fingerprints))
    if not os.path.exists(cache_file):
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        temporary = '{}.{}'.format(cache_file, os.getpid())
        matrix = mx.load_matrix(subject, sets, fill_missing='interpolate', processes=processes)
        calculate_test_likeness(matrix).to_csv(temporary)
        os.replace(temporary, cache_file)
    return pd.read_csv(cache_file, index_col='recording')['likeness']


def calculate_test_likeness(matrix):
    interictal = matrix.y == 0
    recordings = matrix.recordings[interictal]
    X = np.vstack([pd.DataFrame(x).groupby(np.arange(len(x)) // matrix.frames).mean()
                   for x in (matrix.X[matrix.rows(np.flatnonzero(interictal))], matrix.X_test)])
    is_test = np.repeat([0, 1], [len(recordings), len(matrix.test_clips)])
    groups = np.concatenate([recordings, matrix.test_clips])

    probability = np.zeros(len(X))
    for training, held_out in GroupKFold(5, shuffle=True, random_state=0).split(X, is_test, groups):
        model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=.1, colsample_bytree=.1, max_bin=32,
                              n_jobs=1, random_state=0)
        probability[held_out] = model.fit(X[training], is_test[training]).predict_proba(X[held_out])[:, 1]
    probability = np.clip(probability[:len(recordings)], 1e-6, 1 - 1e-6)
    log_odds = pd.Series(np.log(probability / (1 - probability)), name='likeness')
    return log_odds.groupby(pd.Series(recordings, name='recording')).mean()


def auc_per_subject(scores, names):
    """The mean AUC of each subject for each kind of split and variant: over the folds, then over the cuts and seeds."""
    return (scores.groupby(['subject', *SPLIT, 'fold'])[[*names, 'y']]
            .apply(lambda split: pd.Series({name: roc_auc_score(split['y'], split[name]) for name in names}))
            .groupby(['kind', 'cut', 'seed', 'subject']).mean().groupby(['kind', 'subject']).mean())


def compare(scaled, names, pairs, samples=1000):
    """
    Compares variants by their AUC over the clips of all subjects together, on the same splits.
    :param scaled: A DataFrame with one row per held-out clip: subject, kind, cut, seed, fold, clip, recording, y and one
                   column of scores per variant, with all subjects on one scale.
    :param names: The names of all variants.
    :param pairs: A list of pairs (variant, the variant it's compared with).
    :param samples: The number of bootstrap samples of recordings.
    :return: Two DataFrames. The first has the mean AUC of each kind of split (rows) and variant (columns). The second
             has for each pair and kind of split the *gain* in AUC, the *lowest* gain *without* one of the subjects, the
             *share* of the bootstrap samples with a gain, and the number of splits *won*.
    """
    names, subjects = list(names), sorted(scaled['subject'].unique())
    compared = list(dict.fromkeys(name for pair in pairs for name in pair))
    ids, recording = np.unique(scaled['subject'] + scaled['recording'], return_inverse=True)
    weights = bootstrap_weights(scaled, ids, recording, samples)

    kinds, aucs, without, resampled = [], [], [], []
    for (kind, _, _), rows in scaled.groupby(SPLIT, sort=False).indices.items():
        y, subject = scaled['y'].to_numpy()[rows], scaled['subject'].to_numpy()[rows]
        values = scaled[names].to_numpy(dtype=float)[rows]
        kinds.append(kind)
        aucs.append([roc_auc_score(y, column) for column in values.T])
        values = values[:, [names.index(name) for name in compared]]
        without.append([[roc_auc_score(y[subject != left_out], column[subject != left_out]) for column in values.T]
                        for left_out in (subjects if len(subjects) > 1 else [None])])
        drawn = weights[:, recording[rows]]
        resampled.append([weighted_aucs(y, column, drawn) for column in values.T])
    kinds, aucs, without, resampled = (np.array(x) for x in (kinds, aucs, without, resampled))

    table = pd.DataFrame({kind: aucs[kinds == kind].mean(axis=0) for kind in dict.fromkeys(kinds)}, index=names).T
    gains = []
    for new, against in pairs:
        i, j = compared.index(new), compared.index(against)
        won = aucs[:, names.index(new)] > aucs[:, names.index(against)]
        for kind in table.index:
            of_kind = kinds == kind
            lowest = (without[of_kind, :, i] - without[of_kind, :, j]).mean(axis=0)
            # With few subjects, a sample can have clips of only one class and thus no AUC
            samples_of_kind = resampled[of_kind][:, [i, j]].mean(axis=0)
            samples_of_kind = samples_of_kind[:, ~np.isnan(samples_of_kind).any(axis=0)]
            gains.append({'new': new, 'against': against, 'split': kind, 'auc': table.loc[kind, new],
                          'gain': table.loc[kind, new] - table.loc[kind, against],
                          'lowest': lowest.min(), 'without': subjects[lowest.argmin()],
                          'share': (samples_of_kind[0] > samples_of_kind[1]).mean(),
                          'won': '{}/{}'.format(won[of_kind].sum(), of_kind.sum())})
    return table, pd.DataFrame(gains)


def draw_test_set(tables, sample):
    """
    Makes a test set from the held-out clips of a split. It has as many clips of each subject as the real one, but nobody
    knows how many of them are preictal, so that share is random. The training share would favor the scales that use it.
    :param tables: A dictionary from subject to a DataFrame with the columns recording and y.
    :param sample: The number of the sample. The shares are the same for all splits.
    :return: A dictionary from subject to the numbers of the rows, which can repeat.
    """
    rng = np.random.default_rng(sample)
    shares = np.exp(rng.uniform(*np.log(PREICTAL_SHARES), len(TEST_CLIPS)))
    chosen = {}
    for (subject, n_clips), share in zip(TEST_CLIPS.items(), shares):
        if subject not in tables:
            continue
        recordings, y = (tables[subject][column].to_numpy() for column in ('recording', 'y'))
        n_preictal = max(1, round(share * n_clips))
        rows = []
        for label, n in ((1, n_preictal), (0, n_clips - n_preictal)):
            names = np.unique(recordings[y == label])
            drawn = np.concatenate([np.flatnonzero(recordings == name) for name in rng.choice(names, len(names))])
            rows.append(np.resize(rng.permutation(drawn), n))  # Every clip about equally often
        chosen[subject] = np.concatenate(rows)
    return chosen


def bootstrap_weights(scores, ids, recording, samples):
    """How often each recording is drawn in each sample. They are drawn within each subject and class."""
    rng = np.random.default_rng(1)
    weights = np.zeros((samples, len(ids)))
    classes = scores.groupby(recording)[['subject', 'y']].first()
    for _, group in classes.groupby(['subject', 'y']):
        for sample in weights:
            sample += np.bincount(rng.choice(group.index.to_numpy(), len(group)), minlength=len(ids))
    return weights


def fast_auc(y, scores):
    """The same as roc_auc_score, without its checks."""
    n_preictal = y.sum()
    ranks = rankdata(scores)[y == 1].sum() - n_preictal * (n_preictal + 1) / 2
    return ranks / (n_preictal * (len(y) - n_preictal))


def weighted_aucs(y, scores, weights):
    """The AUC for each row of *weights*, which has one weight per clip. Much faster than roc_auc_score."""
    order = np.argsort(scores, kind='stable')
    preictal, interictal = weights[:, order] * (y[order] == 1), weights[:, order] * (y[order] == 0)
    below = interictal.cumsum(axis=1) - interictal / 2
    with np.errstate(invalid='ignore'):
        return (below * preictal).sum(axis=1) / (interictal.sum(axis=1) * preictal.sum(axis=1))
