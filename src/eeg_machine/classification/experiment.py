"""
Module for running an experiment described by a config file, see configs/experiments/. It trains the models on the
features in output/features and writes the scores of the held-out clips, a report and a submission to
output/replication/<name>.

Every trained part (one subject, one split, one set of settings) is kept in output/replication/parts, so a run can be
stopped and started again, and experiments share the parts they have in common. The name of a part depends on the
settings and the feature files, but not on the code. After changing how a model works, delete that folder. After
changing how features are loaded, delete output/replication/cache as well.
"""

# Built-in/Generic Imports
import functools
import hashlib
import json
import logging
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

# Libs
import numpy as np
import pandas as pd

# Own modules
from eeg_machine.classification import models, validation
from eeg_machine.classification.submissions import SCALES
from eeg_machine.datasets import matrix as mx
from eeg_machine.util import file_utils as fu
from eeg_machine.util import settings_util

experiment_logger = logging.getLogger(__name__)

REPLICATION_DIR = os.path.join(fu.OUTPUT_DIR, 'replication')
PARTS_DIR = os.path.join(REPLICATION_DIR, 'parts')
SUBMISSIONS_DIR = os.path.join(fu.OUTPUT_DIR, 'submissions')

BASE = 'base'  # The name of the settings of the config without changes, next to the names of the variants
KEYS = {'description', 'features', 'relative_spectrum', 'fill_missing', 'model', 'validation', 'variants', 'compare',
        'submission', 'expected'}

# The most parts of a subject that are trained at the same time. They have the most clips and need several GB each
MAX_PROCESSES = {'Dog_3': 4, 'Dog_4': 6}

# A replication may differ this much from the recorded results
AUC_TOLERANCE = .001
MIN_CORRELATION = .999


def load_config(path):
    """Reads the config file of an experiment."""
    config = settings_util.get_settings(path)
    unknown = set(config) - KEYS
    if unknown:
        raise ValueError("Unknown keys in {}: {}".format(path, sorted(unknown)))
    return config


def merge(settings, changes):
    """
    Returns *settings* with the *changes* of a variant. Dictionaries are merged, everything else is replaced. A model
    with another 'type' replaces the whole model, because its settings have other names.
    """
    if 'type' in changes and changes['type'] != settings.get('type'):
        return changes
    merged = dict(settings)
    for key, value in changes.items():
        both = isinstance(value, dict) and isinstance(settings.get(key), dict)
        merged[key] = merge(settings[key], value) if both else value
    return merged


def list_variants(config):
    """A dictionary from the name of each variant to its complete config. The first one is BASE."""
    variants = {BASE: config}
    for name, changes in config.get('variants', {}).items():
        unknown = set(changes) - {'features', 'relative_spectrum', 'fill_missing', 'model', 'submission'}
        if name == BASE or unknown:
            raise ValueError("The variant {!r} has a name or keys that aren't allowed: {}".format(name, unknown))
        variants[name] = merge(config, changes)
    return variants


def for_subject(value, subject):
    """A setting can be the same for all subjects, or a dictionary by subject ('Dog_3') or by species ('Dog')."""
    species = subject.split('_')[0]
    if isinstance(value, dict) and (subject in value or species in value):
        return value.get(subject, value.get(species))
    return value


def subject_settings(config, subject):
    """The settings which decide the scores of a subject."""
    return {'features': for_subject(config['features'], subject),
            'relative_spectrum': for_subject(config.get('relative_spectrum', False), subject),
            'fill_missing': for_subject(config.get('fill_missing', 'median'), subject),
            'model': for_subject(config['model'], subject)}


def part_file(subject, settings, split):
    """
    The file for the scores of a part. The name has a hash of everything that decides them.
    :param split: A tuple (kind, cut, seed), or None for the scores of the test clips.
    """
    folders = list(settings['features'])
    if split and split[0] == 'testlike':
        folders += validation.test_likeness_sets(subject)
    fingerprints = [folder_fingerprint(os.path.join(mx.FEATURES_DIR, folder, subject)) for folder in folders]
    content = json.dumps([subject, settings, split, fingerprints], sort_keys=True)
    name = '_'.join(str(x) for x in split or ['test']).replace(' ', '-')
    return os.path.join(PARTS_DIR, subject,
                        '{}-{}.csv'.format(name, hashlib.sha256(content.encode()).hexdigest()[:16]))


folder_fingerprint = functools.lru_cache(maxsize=None)(mx.fingerprint)


@functools.lru_cache(maxsize=1)
def load_matrix(subject, feature_sets, relative_spectrum, fill_missing):
    """Keeps the last matrix, because a worker often trains several parts of a subject in a row."""
    return mx.load_matrix(subject, feature_sets, relative_spectrum, fill_missing)


def train_part(subject, settings, split, file):
    """Trains on the training clips of a split and saves the scores of the held-out clips, or of the test clips."""
    matrix = load_matrix(subject, tuple(settings['features']), settings['relative_spectrum'], settings['fill_missing'])
    if split is None:
        everything = np.arange(len(matrix.clips))
        scores = pd.DataFrame({'clip': matrix.test_clips, 'share': matrix.y.mean(),
                               'score': fit_and_score(matrix, everything, matrix.X_test, settings['model'])})
    else:
        folds = []
        for fold, (training, held_out) in enumerate(validation.split_clips(matrix, subject, *split)):
            folds.append(pd.DataFrame({
                'fold': fold, 'clip': matrix.clips[held_out], 'recording': matrix.recordings[held_out],
                'y': matrix.y[held_out], 'share': matrix.y[training].mean(),
                'score': fit_and_score(matrix, training, matrix.X[matrix.rows(held_out)], settings['model'])}))
        scores = pd.concat(folds)

    os.makedirs(os.path.dirname(file), exist_ok=True)
    temporary = '{}.{}'.format(file, os.getpid())
    scores.to_csv(temporary, index=False)
    os.replace(temporary, file)


def fit_and_score(matrix, training, X, model_settings):
    """Trains on the clips *training* and returns the score of each clip in *X*, the mean over its frames."""
    rows = matrix.rows(training)
    predict = models.fit(models.Training(X=matrix.X[rows], y=np.repeat(matrix.y[training], matrix.frames),
                                         clips=np.repeat(matrix.clips[training], matrix.frames),
                                         recordings=np.repeat(matrix.recordings[training], matrix.frames),
                                         groups=matrix.groups), model_settings)
    return predict(X).reshape(-1, matrix.frames).mean(axis=1)


def train_parts(jobs, processes):
    """
    Trains the parts that don't exist yet.
    :param jobs: A list of arguments for train_part.
    """
    jobs = list({job[-1]: job for job in jobs}.values())  # Variants can share parts
    waiting = [job for job in jobs if not os.path.exists(job[-1])]
    experiment_logger.info("{} parts to train, {} are reused from {}".format(len(waiting), len(jobs) - len(waiting),
                                                                             PARTS_DIR))
    waiting.sort(key=lambda job: list(MAX_PROCESSES).index(job[0]) if job[0] in MAX_PROCESSES else len(MAX_PROCESSES))
    total, running = len(waiting), {}
    # The parts already run in parallel, so each worker uses one thread
    os.environ.update(dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'), '1'))
    with ProcessPoolExecutor(processes) as executor:
        while waiting or running:
            for job in list(waiting):
                of_subject = sum(subject == job[0] for subject in running.values())
                if len(running) < processes and of_subject < MAX_PROCESSES.get(job[0], processes):
                    waiting.remove(job)
                    running[executor.submit(train_part, *job)] = job[0]
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                del running[future]
                future.result()  # Raises the error if the part failed
                done = total - len(waiting) - len(running)
                if done % 50 == 0 or done == total:
                    experiment_logger.info("{} of {} parts trained".format(done, total))


def run(config, name, subjects=fu.SUBJECTS, processes=1):
    """
    Runs an experiment.
    :param config: The config, see load_config.
    :param name: The name of the folder for the results, below REPLICATION_DIR.
    :return: A pair with the AUC over all subjects (kinds of splits x variants) and the submission, a DataFrame with the
             columns clip and preictal. Each is None if the config doesn't ask for it.
    """
    variants = list_variants(config)
    scales = {variant: settings.get('submission', {}).get('scale', 'match') for variant, settings in variants.items()}
    if not set(scales.values()) <= set(SCALES):
        raise ValueError("Unknown scale in {}, use one of {}".format(scales, sorted(SCALES)))
    settings = {(variant, subject): subject_settings(variants[variant], subject)
                for variant in variants for subject in subjects}
    splits = validation.list_splits(config['validation']) if 'validation' in config else []
    makes_submission = 'file' in config.get('submission', {})

    # Read the feature files before starting the workers, which then only need the cache
    for subject in subjects:
        for feature_set in dict.fromkeys(x for variant in variants for x in settings[variant, subject]['features']):
            mx.load_folder(feature_set, subject, processes)
        if any(kind == 'testlike' for kind, _, _ in splits):
            validation.load_test_likeness(subject, processes)

    files = {(variant, subject, split): part_file(subject, settings[variant, subject], split)
             for variant in variants for subject in subjects for split in splits}
    test_files = {subject: part_file(subject, settings[BASE, subject], None)
                  for subject in subjects if makes_submission}
    jobs = [(subject, settings[variant, subject], split, file) for (variant, subject, split), file in files.items()]
    jobs += [(subject, settings[BASE, subject], None, file) for subject, file in test_files.items()]
    train_parts(jobs, processes)

    folder = os.path.join(REPLICATION_DIR, name)
    os.makedirs(folder, exist_ok=True)
    aucs = submission = None
    if splits:
        scores = collect_scores(files, list(variants), subjects, splits)
        scores.to_csv(os.path.join(folder, 'scores.csv'), index=False)
        pairs = config.get('compare') or [(variant, BASE) for variant in variants if variant != BASE]
        aucs, gains = validation.compare(validation.scale_scores(scores, scales), variants, pairs)
        gains.to_csv(os.path.join(folder, 'gains.csv'), index=False)
        write_report(os.path.join(folder, 'report.txt'), config, aucs, gains,
                     validation.auc_per_subject(scores, list(variants)))
    if makes_submission:
        submission = make_submission(test_files, scales[BASE])
        submission.to_csv(os.path.join(folder, 'submission.csv'), index=False)
    return aucs, submission


def collect_scores(files, variants, subjects, splits):
    """One row per held-out clip of each split, with a column of scores for each variant."""
    rows = []
    for subject in subjects:
        for split in splits:
            parts = {variant: pd.read_csv(files[variant, subject, split]) for variant in variants}
            table = parts[BASE].drop(columns='score')
            for column, value in zip(['subject', *validation.SPLIT], [subject, *split]):
                table.insert(table.columns.get_loc('fold'), column, value)
            for variant, part in parts.items():
                if not part['clip'].equals(table['clip']):
                    raise ValueError("The parts of {} and {} have other clips".format(BASE, variant))
                table[variant] = part['score']
            rows.append(table)
    return pd.concat(rows, ignore_index=True)


def make_submission(test_files, scale):
    """The scores of the test clips of all subjects, on one scale."""
    parts = [pd.read_csv(file) for file in test_files.values()]
    return pd.concat([pd.DataFrame({'clip': part['clip'],
                                    'preictal': SCALES[scale](part['score'].to_numpy(), part['share'].iloc[0])})
                      for part in parts]).sort_values('clip', ignore_index=True)


def write_report(file, config, aucs, gains, per_subject):
    sections = [config.get('description', ''), "AUC over all subjects together", aucs.round(4).to_string()]
    if len(gains):
        sections += ["Gains. lowest: the lowest gain without one of the subjects. share: of the bootstrap samples "
                     "with a gain", gains.round(4).to_string(index=False)]
    sections += ["AUC per subject", per_subject.round(3).to_string()]
    text = '\n\n'.join(sections) + '\n'
    with open(file, 'w') as fp:
        fp.write(text)
    print(text)


def check(config, aucs, submission):
    """
    Compares the results of all subjects with the recorded AUCs in 'expected' and with the uploaded submission file.
    Prints every comparison.
    :return: True if all of them are within the tolerances.
    """
    passed = []
    for variant, expected in config.get('expected', {}).get('auc', {}).items():
        for kind, recorded in expected.items():
            new = aucs.loc[kind, variant]
            passed.append(bool(abs(new - recorded) <= AUC_TOLERANCE))
            print("{}  {}, {}: AUC {:.5f}, recorded {:.5f}, difference {:+.5f}".format(
                'ok    ' if passed[-1] else 'FAILED', variant, kind, new, recorded, new - recorded))

    if submission is not None:
        uploaded = pd.read_csv(os.path.join(SUBMISSIONS_DIR, config['submission']['file']))
        both = submission.merge(uploaded, on='clip', how='outer', suffixes=('', '_uploaded'))
        for subject, clips in both.groupby(both['clip'].map(fu.FileHelper.get_subject)):
            missing = clips.isna().any(axis=None)
            correlation = clips['preictal'].corr(clips['preictal_uploaded'], method='spearman')
            passed.append(bool(not missing and correlation >= MIN_CORRELATION))
            print("{}  {}: Spearman {:.6f} with {}, largest difference of a clip {:.1e}{}".format(
                'ok    ' if passed[-1] else 'FAILED', subject, correlation, config['submission']['file'],
                (clips['preictal'] - clips['preictal_uploaded']).abs().max(), ', clips missing' if missing else ''))
    if not passed:
        print("FAILED  The config has neither 'expected' AUCs nor the file of a submission to compare with")
    return bool(passed) and all(passed)
