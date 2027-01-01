"""
Runs an experiment described by a config file, see configs/experiments/. It trains the models on the features of
eeg-features and writes the scores of the held-out clips, a report and a submission to output/replication/<name>.

Every trained part (one subject, one split, one set of settings) is kept, see scoring.py. So a run can be stopped and
started again, and experiments share the parts they have in common.
"""

import functools
import gc
import itertools
import json
import logging
import os
import shutil
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
import pandas as pd
from scipy.special import expit

from eeg_machine.classification import scoring, spread, validation
from eeg_machine.classification.submissions import SCALES, average_ranks
from eeg_machine.datasets import matrix as mx
from eeg_machine.util import file_utils as fu
from eeg_machine.util import settings_util

experiment_logger = logging.getLogger(__name__)

REPLICATION_DIR = os.path.join(fu.OUTPUT_DIR, 'replication')
SUBMISSIONS_DIR = os.path.join(fu.OUTPUT_DIR, 'submissions')

BASE = 'base'  # The name of the settings of the config without changes, next to the names of the variants
# The settings of a variant. A config with 'members' has no model of its own, it averages the scores of other configs
VARIANT_KEYS = {*scoring.DATA_SETTINGS, *scoring.MODEL_SETTINGS, 'members', 'of', 'grid', 'submission', 'validation'}
KEYS = VARIANT_KEYS | {'description', 'subjects', 'variants', 'compare', 'expected'}
# The rest of 'submission' are changes of the settings that only count for the test clips
SUBMISSION_KEYS = {'scale', 'file', 'slope', 'offset', 'rank_with'}
LEARNED_SLOPES = ('own', 'common', 'between')

# The most jobs of a subject that run at the same time. These have the most clips and need up to 6 GB each
MAX_PROCESSES = {'Dog_3': 3, 'Dog_4': 5}

N_TEST_SETS = 500  # For validation with unknown class shares

# Another run of an experiment may differ this much from its reference
AUC_TOLERANCE = .001
MIN_CORRELATION = .999

SHORT_LINE = 100  # Dictionaries up to this length stay in one line of the config


def load_config(path):
    """Reads the config file of an experiment. The names of other configs in 'members' are replaced by their settings."""
    config = settings_util.get_settings(path)
    check_keys(config, KEYS, path)
    for settings in [config, *config.get('variants', {}).values()]:
        check_keys(settings.get('submission', {}), {*scoring.DATA_SETTINGS, *scoring.MODEL_SETTINGS, *SUBMISSION_KEYS},
                   path)
        members = settings.get('members')
        if isinstance(members, dict):
            names = {**config['members'], **members}
            settings['members'] = {name: load_member(names, name, os.path.dirname(path)) for name in members}
        offset = settings.get('submission', {}).get('offset')
        if offset:  # The config of the model that tells how well each subject can be predicted
            settings['submission']['offset'] = load_member({}, offset, os.path.dirname(path))
        others = settings.get('submission', {}).get('rank_with')
        if others:  # For some subjects, the config of another model
            settings['submission']['rank_with'] = {subject: load_member(others, subject, os.path.dirname(path))
                                                   for subject in others}
    return config


def check_keys(settings, allowed, where):
    unknown = set(settings) - allowed
    if unknown:
        raise ValueError("Unknown keys in {}: {}".format(where, sorted(unknown)))


def load_member(members, name, folder):
    """
    The settings of a member.
    :param members: A dictionary from the name of each member to the name of its config, or to a dictionary with 'config'
                    and optionally 'variant', 'scale' and 'spread_like', which is another member or config.
    """
    if name not in members:
        member = {'config': name}
    else:
        member = members[name] if isinstance(members[name], dict) else {'config': members[name]}
    check_keys(member, {'config', 'variant', 'scale', 'spread_like'}, name)
    config = load_config(os.path.join(folder, member['config'] + '.json'))
    settings = list_variants(config)[member.get('variant', BASE)]
    if 'members' in settings:
        raise ValueError("The member {} has members itself".format(name))
    if 'scale' in member:
        settings = merge(settings, {use: {'scale': member['scale']} for use in ('submission', 'validation')})
    if 'spread_like' in member:
        settings = {**settings, 'spread_like': load_member(members, member['spread_like'], folder)}
    return settings


def merge(settings, changes):
    """
    Returns *settings* with the *changes* of a variant. Dictionaries are merged, everything else is replaced. A model
    with another 'type' replaces the whole model, because its settings have other names. A dictionary by subject also
    replaces one value for all subjects, and the other way around.
    """
    if ('type' in changes and changes['type'] != settings.get('type')) or by_subject(changes) != by_subject(settings):
        return changes
    merged = dict(settings)
    for key, value in changes.items():
        old = settings.get(key)
        if key == 'members' and isinstance(old, dict):  # A list chooses some of them, a dictionary adds others
            merged[key] = {**old, **value} if isinstance(value, dict) else {name: old[name] for name in value}
        else:
            merged[key] = merge(old, value) if isinstance(value, dict) and isinstance(old, dict) else value
    return merged


def list_variants(config):
    """
    A dictionary from the name of each variant to its complete settings. The first one is BASE. A 'grid' adds a variant
    for each combination of its values.
    """
    base = {key: value for key, value in config.items() if key in VARIANT_KEYS and key != 'grid'}
    variants = {BASE: base}
    add_grid(variants, '', base, config.get('grid', []))
    for name, changes in config.get('variants', {}).items():
        check_keys(changes, VARIANT_KEYS, name)
        if name in variants:
            raise ValueError("There are two variants with the name {!r}".format(name))
        variants[name] = merge(base, {key: value for key, value in changes.items() if key != 'grid'})
        add_grid(variants, name + ', ', variants[name], changes.get('grid', []))
    return variants


def add_grid(variants, prefix, settings, grid):
    """
    Adds a variant for each combination of the values in *grid* to *variants*, with a name like "C 10, gamma 0.3".
    :param grid: Lists of values for the settings of the model, as in {'C': [1, 10], 'group_weights': {'spectra': [0.5, 1]}}, or
                 a list of such dictionaries.
    """
    for part in [grid] if isinstance(grid, dict) else grid:
        leaves = list(list_leaves(part))
        for values in itertools.product(*(options for _, options in leaves)):
            model = settings['model']
            for (path, _), value in zip(leaves, values):
                change = value
                for key in reversed(path):
                    change = {key: change}
                model = merge(model, change)
            name = prefix + ', '.join('{} {}'.format(path[-1], value) for (path, _), value in zip(leaves, values))
            variants[name] = {**settings, 'model': model}


def list_leaves(grid, path=()):
    """Pairs of the keys that lead to each list of values in nested dictionaries, and the list."""
    for key, value in grid.items():
        if isinstance(value, dict):
            yield from list_leaves(value, (*path, key))
        else:
            yield (*path, key), value


def by_subject(value):
    """Whether a setting is a dictionary by subject or species."""
    return isinstance(value, dict) and bool(value) and set(value) <= {*fu.SUBJECTS, 'Dog', 'Patient'}


def for_subject(value, subject, default=None):
    """A setting can be the same for all subjects, or a dictionary by subject ('Dog_3') or by species ('Dog')."""
    species = subject.split('_')[0]
    if by_subject(value):
        return value.get(subject, value.get(species, default))
    return value


def subject_settings(settings, subject, split):
    """The settings that decide the scores of a subject: a pair with the DATA_SETTINGS and the MODEL_SETTINGS of scoring."""
    if is_test(split):
        changes = settings.get('submission', {})
        settings = merge(settings, {key: value for key, value in changes.items() if key not in SUBMISSION_KEYS})
    data, model = ({name: for_subject(settings.get(name, default), subject, default) for name, default in names.items()}
                   for names in (scoring.DATA_SETTINGS, scoring.MODEL_SETTINGS))
    if not data['features'] or not model['model']:
        raise ValueError("The config has no features or no model for {}".format(subject))

    train_on = data['train_on']
    if data['standardize_by'] == 'interictal' and not train_on:
        train_on = [subject]
    elif train_on == 'self':
        train_on = None
    elif train_on == 'others':
        train_on = [other for other in fu.SUBJECTS if other != subject]
    if train_on:
        data['train_on'] = [(other, for_subject(settings['features'], other)) for other in train_on]
    else:
        data['train_on'] = None
    return data, model


def is_test(split):
    return split is None or split[0] == 'test'


def inner_splits(split):
    """The splits of the training clips that the slope is learned from, see spread.py."""
    return [('test', 'all', seed, 'inner') for seed in range(5)] if split is None else [(*split, 'inner')]


def get_slope(settings):
    return settings.get('submission', {}).get('slope')


def list_parts(settings, subjects, splits):
    """All parts that the settings of a variant need, as tuples (subject, data settings, model settings, split)."""
    parts = []
    for other in [*settings.get('members', {}).values(), *([settings['spread_like']] if 'spread_like' in settings else [])]:
        parts += list_parts(other, subjects, splits)
    offset = settings.get('submission', {}).get('offset')
    if offset:
        parts += [(subject, *subject_settings(offset, subject, inner), inner)
                  for split in splits for inner in inner_splits(split) for subject in subjects]
    for subject, other in (settings.get('submission', {}).get('rank_with') or {}).items():
        if subject in subjects:
            parts += list_parts(other, [subject], splits)
    if 'members' in settings:
        return parts
    if get_slope(settings) in LEARNED_SLOPES:
        splits = [*splits, *(inner for split in splits for inner in inner_splits(split))]
    return parts + [(subject, *subject_settings(settings, subject, split), split)
                    for split in splits for subject in subjects]


def read_part(settings, subject, split):
    return read_scores(scoring.part_file(subject, *subject_settings(settings, subject, split), split))


@functools.lru_cache(maxsize=2000)
def read_scores(file):
    return pd.read_csv(file)


@functools.lru_cache(maxsize=None)
def get_offsets(settings, subjects, split):
    """See spread.learn_offsets. The settings are json, because the cache needs a text."""
    settings = json.loads(settings)
    return spread.learn_offsets([{subject: read_part(settings, subject, inner) for subject in subjects}
                                 for inner in inner_splits(split)])


def score_split(settings, subjects, split, chosen=None):
    """
    The scores of a variant for the held-out clips of a split, or for the test clips if *split* is None.
    :param chosen: Use only these rows of each subject, see validation.draw_test_set. Everything that is calculated from the
                   scores of several clips, like the scale, then depends on them.
    :return: A dictionary from subject to a DataFrame with a row per clip. 'score' is the one of the model or the average of
             the members, and 'scaled' is on the common scale.
    """
    if 'members' in settings:
        members = [score_split(member, subjects, split, chosen) for member in settings['members'].values()]
        average = scoring.AVERAGES[settings.get('of', 'scores')]
        tables = {}
        for subject in subjects:
            if not chosen:
                same_clips([member[subject] for member in members])
            tables[subject] = members[0][subject].assign(
                score=average([member[subject]['scaled'].to_numpy() for member in members]))
    else:
        tables = {subject: read_part(settings, subject, split) for subject in subjects}
        if chosen:
            tables = {subject: table[['share', 'score']].iloc[chosen[subject]] for subject, table in tables.items()}

    slope = get_slope(settings)
    slopes = dict.fromkeys(subjects, slope)
    if slope in LEARNED_SLOPES:
        slopes = spread.learn_slopes([{subject: read_part(settings, subject, inner) for subject in subjects}
                                      for inner in inner_splits(split)], slope)
    reference = score_split(settings['spread_like'], subjects, split, chosen) if 'spread_like' in settings else None
    offset = settings.get('submission', {}).get('offset')
    offsets = get_offsets(json.dumps(offset), tuple(subjects), split) if offset else None
    others = settings.get('submission', {}).get('rank_with') or {}

    scale = SCALES[get_scale(settings, split)]
    scaled = {}
    for subject, table in tables.items():
        scores = table['score'].to_numpy()
        if slope is not None:
            scores = spread.apply_slope(scores, slopes[subject])
        scores = scale(scores, table['share'].mean())
        if reference:
            scores = (scores - .5) * reference[subject]['scaled'].std() / np.std(scores, ddof=1) + .5
        if offsets:
            scores = expit(scores - offsets[subject])  # The scale gives log-odds, and a submission has probabilities
        if subject in others:
            other = score_split(others[subject], [subject], split, chosen)[subject]
            if not chosen:
                same_clips([table, other])
            scores = average_ranks(scores, other['score'].to_numpy())
            table = table.assign(score=scores)  # For the AUC of the subject, because the order has changed
        scaled[subject] = table.assign(scaled=scores)
    return scaled


def get_scale(settings, split):
    """The name of the scale. The held-out scores have the scale of the submission, unless 'validation' has another one."""
    scale = settings.get('submission', {}).get('scale', 'none' if 'members' in settings else 'match')
    if split is not None:
        scale = settings.get('validation', {}).get('scale', scale)
    if scale not in SCALES:
        raise ValueError("Unknown scale {!r}, use one of {}".format(scale, sorted(SCALES)))
    return scale


def same_clips(tables):
    if any(not table['clip'].equals(tables[0]['clip']) for table in tables):
        raise ValueError("Some variants or members have other held-out clips")


def group_jobs(parts, fresh=False):
    """
    Groups the parts that differ only in the model, because they can share a part of the work.
    :param parts: See list_parts.
    :param fresh: Train the parts that exist already, too.
    :return: A list of arguments for scoring.train_part.
    """
    files = {scoring.part_file(*part): part for part in parts}  # Variants can share parts
    missing = {file: part for file, part in files.items() if fresh or not os.path.exists(file)}
    experiment_logger.info("{} parts to train, {} are reused from {}".format(
        len(missing), len(files) - len(missing), scoring.PARTS_DIR))
    jobs = {}
    for file, (subject, data, model, split) in missing.items():
        key = json.dumps([subject, data, split], sort_keys=True)
        jobs.setdefault(key, (subject, data, split, []))[-1].append((model, file))
    return list(jobs.values())


def train_part(*job):
    """
    Runs scoring.train_part and frees its memory. The training data has references to itself, so without this Python can
    keep the matrices of several finished jobs, more than 10 GB per worker.
    """
    scoring.train_part(*job)
    gc.collect()


def train_parts(jobs, processes):
    """Runs scoring.train_part for each of the *jobs*."""
    order = [*MAX_PROCESSES, *(subject for subject in fu.SUBJECTS if subject not in MAX_PROCESSES)]
    waiting = sorted(jobs, key=lambda job: order.index(job[0]))
    total, running = len(waiting), {}
    # The jobs already run in parallel, so each worker uses one thread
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
                future.result()  # Raises the error if the job failed
                done = total - len(waiting) - len(running)
                if done % 50 == 0 or done == total:
                    experiment_logger.info("{} of {} jobs done".format(done, total))


def read_features(parts, processes):
    """Reads the feature files before the workers start, which then only need the cache."""
    folders, subjects = {}, {}
    for subject, data, _, split in parts:
        for name, features in [(subject, data['features']), *(data['train_on'] or [])]:
            averaged = data['average_windows'] and data['fill_missing'] != 'interpolate windows'
            folders.update(dict.fromkeys((feature_set, name, averaged, data['double_precision']) for feature_set in features))
            if split and split[0] == 'testlike':
                subjects[name] = None
    for feature_set, subject, average_windows, double_precision in folders:
        mx.load_folder(feature_set, subject, processes, average_windows, double_precision)
    for subject in subjects:
        validation.load_test_likeness(subject, processes)


def run(config, name, subjects=None, processes=1, fresh=False):
    """
    Runs an experiment.
    :param config: The config, see load_config.
    :param name: The name of the folder for the results, below REPLICATION_DIR.
    :param subjects: By default the subjects of the config, or all of them.
    :param fresh: If True, all feature files are read again and all parts are trained again.
    :return: The AUC over all subjects (kinds of splits x variants), the AUC per subject ((kind, subject) x variants) and the
             submission, a DataFrame with the columns clip and preictal. Each is None if the config doesn't ask for it.
    """
    subjects = subjects or config.get('subjects', fu.SUBJECTS)
    variants = list_variants(config)
    splits = validation.list_splits(config['validation']) if 'splits' in config.get('validation', {}) else []
    makes_submission = 'file' in config.get('submission', {})

    parts = [part for settings in variants.values() for part in list_parts(settings, subjects, splits)]
    if makes_submission:
        parts += list_parts(variants[BASE], subjects, [None])
    if fresh:
        shutil.rmtree(mx.CACHE_DIR, ignore_errors=True)
    read_features(parts, processes)
    train_parts(group_jobs(parts, fresh), processes)
    read_scores.cache_clear()

    folder = os.path.join(REPLICATION_DIR, name)
    os.makedirs(folder, exist_ok=True)
    aucs = per_subject = submission = None
    if splits:
        scores, scaled = collect_scores(variants, subjects, splits)
        scores.to_csv(os.path.join(folder, 'scores.csv'), index=False)
        pairs = config.get('compare') or [(variant, BASE) for variant in config.get('variants', {})]
        aucs, gains = validation.compare(scaled, variants, pairs)
        gains.to_csv(os.path.join(folder, 'gains.csv'), index=False)
        per_subject = validation.auc_per_subject(scores, list(variants))
        unknown_shares = None
        if config['validation'].get('class_shares') == 'unknown':
            unknown_shares = compare_with_unknown_shares(variants, pairs, subjects, splits, per_subject, processes)
            unknown_shares.to_csv(os.path.join(folder, 'gains_unknown_shares.csv'), index=False)
        write_report(os.path.join(folder, 'report.txt'), config, aucs, gains, per_subject, unknown_shares)
    if makes_submission:
        submission = pd.concat(score_split(variants[BASE], subjects, None).values())
        submission = submission[['clip', 'scaled']].rename(columns={'scaled': 'preictal'})
        submission = submission.sort_values('clip', ignore_index=True)
        submission.to_csv(os.path.join(folder, 'submission.csv'), index=False)
    return aucs, per_subject, submission


def collect_scores(variants, subjects, splits):
    """Two DataFrames with a row per held-out clip of each split and a column per variant: 'score' and 'scaled' of score_split."""
    rows = []
    for split in splits:
        tables = {name: pd.concat(score_split(settings, subjects, split), names=['subject']).reset_index('subject')
                  for name, settings in variants.items()}
        same_clips([table.reset_index() for table in tables.values()])
        clips = tables[BASE][['subject', 'fold', 'clip', 'recording', 'y', 'share']].assign(
            **dict(zip(validation.SPLIT, split)))
        rows.append([pd.concat([clips, *(table[column].rename(name) for name, table in tables.items())], axis=1)
                     for column in ('score', 'scaled')])
    return [pd.concat(tables, ignore_index=True) for tables in zip(*rows)]


def score_test_sets(variants, subjects, split):
    """
    The AUCs of the variants on test sets with unknown class shares.
    :return: An array samples x (all subjects, then without each one) x variants.
    """
    first = next(iter(variants.values()))
    held_out = {subject: table[['recording', 'y']] for subject, table in score_split(first, subjects, split).items()}
    aucs = np.empty((N_TEST_SETS, 1 + len(subjects), len(variants)))
    for sample in range(N_TEST_SETS):
        chosen = validation.draw_test_set(held_out, sample)
        subject = np.repeat(subjects, [len(chosen[name]) for name in subjects])
        y = np.concatenate([held_out[name]['y'].to_numpy()[chosen[name]] for name in subjects])
        for i, settings in enumerate(variants.values()):
            tables = score_split(settings, subjects, split, chosen)
            scores = np.concatenate([tables[name]['scaled'].to_numpy() for name in subjects])
            aucs[sample, :, i] = [validation.fast_auc(y[used], scores[used])
                                  for used in [np.full(len(y), True), *(subject != name for name in subjects)]]
    return aucs


def compare_with_unknown_shares(variants, pairs, subjects, splits, per_subject, processes):
    """
    Compares variants like validation.compare, but on test sets with random class shares, see validation.draw_test_set. The
    scale of the scores is calculated again for each of them, so this can also judge scales.
    :param per_subject: See validation.auc_per_subject.
    :return: The same as the second DataFrame of validation.compare, but instead of the splits won it has the gain *within* the
             subjects: the mean of their gains, weighted by their numbers of test clips.
    """
    if not {split[0] for split in splits} <= set(validation.TIME_KINDS):
        raise ValueError("Unknown class shares only work with the splits {}".format(', '.join(validation.TIME_KINDS)))
    compared = {name: variants[name] for pair in pairs for name in pair}
    with ProcessPoolExecutor(processes) as executor:
        aucs = list(executor.map(functools.partial(score_test_sets, compared, subjects), splits))
    clips = [validation.TEST_CLIPS[subject] for subject in subjects]
    names, gains = list(compared), []
    for new, against in pairs:
        for kind in dict.fromkeys(split[0] for split in splits):
            of_kind = np.mean([auc for auc, split in zip(aucs, splits) if split[0] == kind], axis=0)
            difference = of_kind[:, :, names.index(new)] - of_kind[:, :, names.index(against)]
            lowest = difference[:, 1:].mean(axis=0)
            within = per_subject.loc[kind, new] - per_subject.loc[kind, against]
            gains.append({'new': new, 'against': against, 'split': kind, 'auc': of_kind[:, 0, names.index(new)].mean(),
                          'gain': difference[:, 0].mean(), 'lowest': lowest.min(), 'without': subjects[lowest.argmin()],
                          'share': (difference[:, 0] > 0).mean(),
                          'within': np.average(within[list(subjects)], weights=clips)})
    return pd.DataFrame(gains)


def write_report(file, config, aucs, gains, per_subject, unknown_shares=None):
    sections = [config.get('description', ''), "AUC over all subjects together", aucs.T.round(4).to_string()]
    if len(gains):
        sections += ["Gains. lowest: the lowest gain without one of the subjects. share: of the bootstrap samples "
                     "with a gain", gains.round(4).to_string(index=False)]
    if unknown_shares is not None:
        sections += ["The same with unknown class shares. within: the mean gain of the subjects, weighted by their test clips",
                     unknown_shares.round(4).to_string(index=False)]
    sections += ["AUC per subject", per_subject.T.round(3).to_string()]
    text = '\n\n'.join(sections) + '\n'
    with open(file, 'w') as fp:
        fp.write(text)
    print(text)


def record(path, aucs, per_subject, submission):
    """
    Saves the results of a run as the reference for later runs, see check. The AUCs go into 'expected' in the config file,
    and the submission goes to SUBMISSIONS_DIR. If the config has 'expected' already, its entries get the new values.
    Otherwise it gets the AUC over all subjects of every variant.
    :param path: The config file. The rest of it isn't changed.
    """
    with open(path) as fp:
        text = fp.read()
    config = json.loads(text)
    if aucs is not None:
        expected = config.get('expected') or {'auc': {variant: dict.fromkeys(aucs.index) for variant in aucs.columns}}
        for variant, kinds in expected.get('auc', {}).items():
            kinds.update({kind: round(float(aucs.loc[kind, variant]), 6) for kind in kinds})
        for variant, kinds in expected.get('auc_per_subject', {}).items():
            for kind, values in kinds.items():
                values.update({subject: round(float(per_subject.loc[(kind, subject), variant]), 6) for subject in values})
        config = {**config, 'expected': expected}
        start = text.find('\n  "expected"')  # The last key, so that everything before it keeps its layout
        text = text[:start] if start >= 0 else text.rstrip().removesuffix('}').rstrip() + ','
        text += '\n  "expected": ' + format_nested(expected, 2) + '\n}\n'
        if json.loads(text) != config:
            raise ValueError("'expected' has to be the last key in {}, indented by two spaces".format(path))
        with open(path, 'w') as fp:
            fp.write(text)
    if submission is not None:
        os.makedirs(SUBMISSIONS_DIR, exist_ok=True)
        submission.to_csv(os.path.join(SUBMISSIONS_DIR, config['submission']['file']), index=False)
    print("This run is now the reference for --check")


def format_nested(value, indent):
    """Nested dictionaries as json, with the innermost ones and short ones in one line."""
    line = json.dumps(value, ensure_ascii=False)
    if not any(isinstance(inner, dict) for inner in value.values()) or len(line) <= SHORT_LINE:
        return line
    lines = ('{}{}: {}'.format(' ' * (indent + 2), json.dumps(key, ensure_ascii=False), format_nested(inner, indent + 2))
             for key, inner in value.items())
    return '{\n' + ',\n'.join(lines) + '\n' + ' ' * indent + '}'


def check(config, aucs, per_subject, submission):
    """
    Compares the results of all subjects with those of an earlier run: the AUCs in 'expected' and the submission in
    SUBMISSIONS_DIR, see record. Prints every comparison.
    :return: True if all of them are within the tolerances.
    """
    expected = config.get('expected', {})
    recorded = [(variant, kind, value, aucs.loc[kind, variant])
                for variant, kinds in expected.get('auc', {}).items() for kind, value in kinds.items()]
    recorded += [(variant, '{} {}'.format(kind, subject), value, per_subject.loc[(kind, subject), variant])
                 for variant, kinds in expected.get('auc_per_subject', {}).items()
                 for kind, values in kinds.items() for subject, value in values.items()]
    passed = []
    for variant, kind, value, new in recorded:
        passed.append(bool(abs(new - value) <= AUC_TOLERANCE))
        print("{}  {}, {}: AUC {:.5f}, reference {:.5f}, difference {:+.5f}".format(
            'ok    ' if passed[-1] else 'FAILED', variant, kind, new, value, new - value))

    if submission is not None:
        file = os.path.join(SUBMISSIONS_DIR, config['submission']['file'])
        if os.path.exists(file):
            both = submission.merge(pd.read_csv(file), on='clip', how='outer', suffixes=('', '_reference'))
            for subject, clips in both.groupby(both['clip'].map(fu.FileHelper.get_subject)):
                missing = clips.isna().any(axis=None)
                correlation = clips['preictal'].corr(clips['preictal_reference'], method='spearman')
                passed.append(bool(not missing and correlation >= MIN_CORRELATION))
                print("{}  {}: Spearman {:.6f} with {}, largest difference of a clip {:.1e}{}".format(
                    'ok    ' if passed[-1] else 'FAILED', subject, correlation, config['submission']['file'],
                    (clips['preictal'] - clips['preictal_reference']).abs().max(), ', clips missing' if missing else ''))
        else:
            print("The submission wasn't compared, because there is no {}".format(file))
    if not passed:
        print("FAILED  There is no reference yet. Save one with --record")
    return bool(passed) and all(passed)
