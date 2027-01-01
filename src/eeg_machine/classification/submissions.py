"""Puts the scores of the subjects on one scale, and merges score files (the command eeg-submissions)."""

import csv
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import rankdata

from eeg_machine.util import file_utils as fu


def create_results_rows(score_dict, do_normalize=True):
    """
    The rows of a submission file, sorted by clip.
    :param score_dict: A dictionary from the name of each clip to its score.
    :param do_normalize: See normalize_scores.
    """

    clip_scores = {fu.get_segment_name(name): score for name, score in score_dict.items()}
    if do_normalize:
        clip_scores = normalize_scores(clip_scores)

    return [dict(clip=segment_name, preictal=segment_score)
            for segment_name, segment_score
            in sorted(clip_scores.items())]


def normalize_scores(clip_scores):
    """Moves the mean of each subject to 0.5, divides the scores by two SDs and cuts them at 0 and 1."""
    subject_scores = collect_subject_scores(clip_scores)

    subject_means = {subject: np.mean(scores) for subject, scores in subject_scores.items()}
    subject_stds = {subject: np.std(scores) for subject, scores in subject_scores.items()}

    new_clip_scores = dict()
    for segment, score in clip_scores.items():
        subject = fu.FileHelper.get_subject(segment)
        new_score = normalize_score(score, subject_means[subject], subject_stds[subject])
        new_clip_scores[segment] = new_score
    return new_clip_scores


def match_share(scores, share, cut=1e-9):
    """
    Shifts the log-odds of a subject's scores by a constant, so that their mean is the expected share of preictal clips.
    The order of the scores stays the same.
    :param scores: An array of probabilities.
    :param share: Between 0 and 1.
    :param cut: The scores are kept this far away from 0 and 1.
    """
    shifted = log_odds(scores, cut)
    shift = brentq(lambda x: expit(shifted + x).mean() - share, -60, 60)
    return expit(shifted + shift)


def match_scale(scores, share):
    """match_share with the cut of all recorded validations."""
    return match_share(scores, share, cut=1e-6)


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


def average_ranks(scores, other):
    """
    Orders the clips of a subject by the mean of their ranks in two lists of scores. The values stay those of *scores*, so
    that the scale of the subject doesn't change.
    """
    position = rankdata(rankdata(scores) + rankdata(other)) - 1
    return np.interp(position, np.arange(len(scores)), np.sort(scores))


def average_scores(score_dicts):
    """
    Averages the log-odds of each clip over several score files. The mean score of each subject stays the same.
    :param score_dicts: A list of dictionaries from clip to probability.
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
        means = expit([log_odds(scores, 1e-9).mean() for scores in segments.values()])
        share = np.mean([np.mean(scores) for scores in segments.values()])
        averages.update(zip(segments, match_share(means, share).tolist()))
    return averages


def collect_subject_scores(clip_scores):
    """A dictionary from subject to the list of its scores."""
    subject_scores = defaultdict(list)
    for segment, score in clip_scores.items():
        subject = fu.FileHelper.get_subject(segment)
        subject_scores[subject].append(score)
    return subject_scores


def normalize_score(score, mean, std):
    score -= mean
    if std != 0:
        score /= std*2  # Two SDs, so that few scores are cut
    score += 0.5
    if score < 0:
        score = 0
    elif score > 1:
        score = 1
    return score


def read_score_file(filename):
    """Reads a csv file with a header and the columns clip and score into a dictionary."""
    with open(filename, 'r') as fp:
        csv_file = csv.reader(fp)
        next(csv_file)  # The header
        return {segment_name: float(score) for segment_name, score in csv_file}


def collect_file_scores(filenames):
    return [read_score_file(filename) for filename in sorted(filenames)]


def merge_scores(score_dicts):
    """Joins several dictionaries of scores. If a clip is in more than one, the last one counts."""
    scores = dict()
    for score_dict in score_dicts:
        scores.update(score_dict)
    return scores


def write_scores(scores, output=sys.stdout, do_normalize=True):
    """
    Writes a submission file.
    :param scores: A list of dictionaries from clip to score, for example one per subject.
    :param output: The open file.
    :param do_normalize: See normalize_scores.
    """
    rows = create_results_rows(merge_scores(scores), do_normalize)
    csv_writer = csv.DictWriter(output, fieldnames=['clip', 'preictal'])
    csv_writer.writeheader()
    csv_writer.writerows(rows)


def submission_from_files(classification_files, average=False, **kwargs):
    """
    Joins score files into a submission.
    :param average: Average the scores of clips that are in several files, see average_scores. Otherwise the last file
                    counts.
    :param kwargs: See write_scores.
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
    args = parser.parse_args()

    if args.output is not None:
        with open(args.output, 'w') as fp:
            submission_from_files(args.classification_files,
                                  output=fp,
                                  average=args.average,
                                  do_normalize=args.do_normalize)
    else:
        submission_from_files(args.classification_files,
                              average=args.average,
                              do_normalize=args.do_normalize)


if __name__ == '__main__':
    main()
