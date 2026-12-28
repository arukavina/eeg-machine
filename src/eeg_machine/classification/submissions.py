"""
Module for dealing with scoring results
GPL
"""

# Built-in/Generic Imports
import csv
import sys
from collections import defaultdict

# Libs
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import rankdata

# Own modules
from eeg_machine.util import file_utils as fu


def scores_to_results(score_dicts, **kwargs):
    """
    Returns a list of dictionaries with 'clip' and 'preictal' keys, suitable
    for writing to a submission file.

    :param score_dicts: List of dictionaries containing segment scores.
    :param kwargs: keyword arguments for the create_results_rows function.
    :return: A list of dictionaries, where each inner dictionary represents one of the scores. The inner dictionaries
    has the keys 'clip' and 'preictal', where the 'clip' item gives the clip filename. The list is sorted by clip.
    """
    all_scores = merge_scores(score_dicts)
    canonical_names = fu.FileHelper.load_test_segment_names()
    return create_results_rows(all_scores, canonical_names=canonical_names, **kwargs)


def create_results_rows(score_dict,
                        do_normalize=True,
                        canonical_names=None,
                        default_score=0.0):
    """
    Produce a list of scores in a format suitable for writing to a submissions file.

    :param score_dict: A dictionary with scores. The keys should be filenames with a prefix which identifies the
    segment file it's based on. The values should be floating point scores for each of the files
    :param do_normalize: If True, the scores of each subject will be normalized to be more evenly distributed over the
    [0,1] range.
    :param canonical_names: If this is a set of names, they will be used to decide if any segments are missing from the
    scores dict. These segments will then be given the default score.
    :param default_score: Which score to give segments which aren't present in score_dict.
    :return: A list of dictionaries, where each inner dictionary represents one of the scores. The inner dictionaries
    has the keys 'clip' and 'preictal', where the 'clip' item gives the clip filename. The list is sorted by clip.
    """

    clip_scores = dict()
    present_segments = set()
    for name, score in score_dict.items():
        segment_name = fu.get_segment_name(name)
        present_segments.add(segment_name)
        clip_scores[segment_name] = score

    # We normalize before adding missing segment names, so it doesn't affect the
    # distribution of the scores we're actually interested in
    if do_normalize:
        clip_scores = normalize_scores(clip_scores)

    if canonical_names is not None:
        missing_segments = canonical_names - present_segments
        for segment_name in missing_segments:
            clip_scores[segment_name] = default_score

    return [dict(clip=segment_name, preictal=segment_score)
            for segment_name, segment_score
            in sorted(clip_scores.items())]


def normalize_scores(clip_scores):
    """
    Normalizes the scores per subject. Centers the scores to 0.5, scales them by 2 standard deviations and
    clips any values less than 0 or greater than 1.

    :param clip_scores: A dictionary with segment name to score mappings.
    :return: A dictionary with segment name to score mappings, where the scores for each subject has been normalized.
    """
    subject_scores = collect_subject_scores(clip_scores)

    subject_means = {subject: np.mean(scores) for subject, scores in subject_scores.items()}
    subject_stds = {subject: np.std(scores) for subject, scores in subject_scores.items()}

    new_clip_scores = dict()
    for segment, score in clip_scores.items():
        subject = fu.FileHelper.get_subject(segment)
        new_score = normalize_score(score, subject_means[subject], subject_stds[subject])
        new_clip_scores[segment] = new_score
    return new_clip_scores


def match_share(scores, share):
    """
    Shifts the log-odds of the scores of one subject by a constant, so that their mean equals *share*. The order of the
    scores stays the same.
    :param scores: A dictionary with segment name to probability mappings.
    :param share: The expected share of preictal segments, between 0 and 1.
    :return: A new dictionary with the shifted scores.
    """
    log_odds = logit(np.clip(list(scores.values()), 1e-9, 1 - 1e-9))
    shift = brentq(lambda x: expit(log_odds + x).mean() - share, -60, 60)
    return dict(zip(scores, expit(log_odds + shift).tolist(), strict=True))


def match_scale(scores, share):
    """The same as match_share, for an array of scores. They are cut at 1e-6 first, like in all recorded validations."""
    return np.array(list(match_share(dict(enumerate(np.clip(scores, 1e-6, 1 - 1e-6))), share).values()))


def center(scores):
    """Moves the median to 0.5 and halves the distances to it, so that probabilities stay between 0 and 1."""
    return (scores - np.median(scores)) / 2 + .5


def standard_scores(scores, ddof=1):
    """The distance to the mean in SDs, divided by 2, plus 0.5."""
    return (scores - scores.mean()) / (2 * scores.std(ddof=ddof)) + .5


def log_odds(scores, cut=1e-6):
    return logit(np.clip(scores, cut, 1 - cut))


# Ways to put the subjects on one scale. Each one takes the scores of a subject and the share of preictal clips in its
# training data, and returns the new scores
SCALES = {'none': lambda scores, share: scores,
          'match': match_scale,
          'median': lambda scores, share: center(scores),
          'match_median': lambda scores, share: center(match_scale(scores, share)),
          'median_log_odds': lambda scores, share: log_odds(scores) - np.median(log_odds(scores)),
          'mean_sd': lambda scores, share: np.clip(standard_scores(scores), 0, 1),
          'mean_sd_pipeline': lambda scores, share: np.clip(standard_scores(scores, ddof=0), 0, 1),  # As normalize_scores
          'mean_sd_unclipped': lambda scores, share: standard_scores(scores),
          'log_odds_mean_sd': lambda scores, share: standard_scores(log_odds(scores, 1e-7)),
          'rank': lambda scores, share: rankdata(scores) / len(scores)}


def average_scores(score_dicts):
    """
    Averages the log-odds of the scores of each segment. The mean score of each subject stays the same as in the files.
    :param score_dicts: A list of dictionaries with segment name to probability mappings.
    :return: A dictionary with segment name to score mappings.
    """
    segment_scores = defaultdict(list)
    for score_dict in score_dicts:
        for segment, score in score_dict.items():
            segment_scores[segment].append(score)

    subject_segments = defaultdict(dict)
    for segment, scores in segment_scores.items():
        subject_segments[fu.FileHelper.get_subject(segment)][segment] = scores

    averages = {}
    for segments in subject_segments.values():
        log_odds = {segment: logit(np.clip(scores, 1e-9, 1 - 1e-9)).mean() for segment, scores in segments.items()}
        share = np.mean([np.mean(scores) for scores in segments.values()])
        averages.update(match_share(dict(zip(segments, expit(list(log_odds.values())), strict=True)), share))
    return averages


def collect_subject_scores(clip_scores):
    """
    Groups the scores per subject.
    :param clip_scores: A dictionary with segment name to score mappings.
    :return: A dictionary with subject to score mappings. The keys are the subject names and the values are lists of
             scores for the subject in question.
    """
    subject_scores = defaultdict(list)
    for segment, score in clip_scores.items():
        subject = fu.FileHelper.get_subject(segment)
        subject_scores[subject].append(score)
    return subject_scores


def normalize_score(score, mean, std):
    """
    Normalizes the score by centering it at 0.5 and scale it by 2 standard deviations. Values below 0 or above 1
    are clipped.
    :param score: The score to standardize.
    :param mean: The mean score for this subject.
    :param std: The standard deviation of scores for the subject.
    :return: The score centered at 0.5 and scaled by 2 standard deviations.
    """
    score -= mean
    if std != 0:
        score /= std*2  # We don't want to clip too much of the distribution
    score += 0.5
    if score < 0:
        score = 0
    elif score > 1:
        score = 1
    return score


def read_score_file(filename):
    """
    Reads the given score file.
    :param filename: A CSV file with segment scores.
    :return: A dictionary with segment name to score mappings.
    """
    with open(filename, 'r') as fp:
        csv_file = csv.reader(fp)
        next(csv_file)  # Skip the header
        return {segment_name: float(score) for segment_name, score in csv_file}


def collect_file_scores(filenames):
    """
    Reads multiple score files.

    :param filenames: The files to read scores from.
    :return: A list of dictionaries with segment name to score mappings.
    """
    return [read_score_file(filename) for filename in sorted(filenames)]


def merge_scores(score_dicts):
    """
    Merges the collection of score dictionaries to a single one. The dictionaries will be merged in the order they're
    supplied, so the last dictionary in the collection will be the one whose scores are kept if multiple dictionaries
    have the same keys

    :param score_dicts: A list of score dictionaries, containing segment name to score mappings.
    :return: A dictionary containing segment name to score mappings.
    """
    scores = dict()
    for score_dict in score_dicts:
        scores.update(score_dict)
    return scores


def write_scores(scores,
                 output=sys.stdout,
                 do_normalize=True,
                 default_score=0):
    """
    Writes the given segment scores to a submission file. If an expected segment is missing, it will be filled with
    a default value.

    :param scores: A list of dictionaries with segment name to score mappings, for example one per subject.
    :param output: The file-like object which the scores should be written to.
    :param do_normalize: If True, scores will be normalized per subject.
    :param default_score: The value to use for missing segments in the *scores* list.
    :return: None. The scores are written to the output file-like object.
    """
    submissions = scores_to_results(scores, do_normalize=do_normalize, default_score=default_score)
    csv_writer = csv.DictWriter(output, fieldnames=['clip', 'preictal'])
    csv_writer.writeheader()
    csv_writer.writerows(submissions)


def submission_from_files(classification_files, average=False, **kwargs):
    """
    Creates a submission file based on the given subject score files.
    :param classification_files: Files containing segment scores.
    :param average: If True, segments which are in several files get the average of their scores, see average_scores.
                    Otherwise the last file is used.
    :param kwargs: keyword arguments which will be sent to *write_scores*
    :return: None.
    """
    scores = collect_file_scores(classification_files)
    if average:
        scores = [average_scores(scores)]
    write_scores(scores, **kwargs)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="""Script for producing score files""")

    parser.add_argument("classification_files",
                        help=("The files containing the classification scores. The score files should be "
                              "CSV files with two columns, the first with the segment names and the second with"
                              " the segment scores"),
                        nargs='+')
    parser.add_argument("-o", "--output",
                        help="The file the submission scores should be written to, the default is stdout",
                        dest='output')
    parser.add_argument("-n", "--normalize",
                        help="Enable normalization per subject of the scores.",
                        action='store_true',
                        dest='do_normalize',
                        default=False)
    parser.add_argument("--average",
                        help=("Average the scores of segments which are in several files, for example from two methods. "
                              "Without it, the last file is used."),
                        action='store_true',
                        default=False)
    parser.add_argument("--default-score",
                        help="The score to use for segments which aren't in the classification files.",
                        type=float,
                        default=0.0)
    args = parser.parse_args()

    if args.output is not None:
        with open(args.output, 'w') as fp:
            submission_from_files(args.classification_files,
                                  output=fp,
                                  average=args.average,
                                  do_normalize=args.do_normalize,
                                  default_score=args.default_score)
    else:
        submission_from_files(args.classification_files,
                              average=args.average,
                              do_normalize=args.do_normalize,
                              default_score=args.default_score)


if __name__ == '__main__':
    main()
