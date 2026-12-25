"""
Module for plotting the two principal components of the features, to see how well they separate the classes.
"""

import datetime
import logging
import os.path
import pickle
import sys

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA

from eeg_machine.datasets import correlation_convertion, dataset, wavelet_classification
from eeg_machine.util.file_utils import OUTPUT_DIR, get_feature_set_folder

try:
    plt.style.use('ggplot')
except AttributeError:
    pass


def has_nan(df):
    return np.count_nonzero(np.isnan(df)) != 0


def run_pca_analysis(feature_folder,
                     do_downsample=True,
                     n_samples=100,
                     frame_length=12,
                     sliding_frames=False,
                     do_standardize=False,
                     processes=1):
    """
    Performs a PCA analysis on the features provided.

    This function will use PCA decomposition to extract the 2 principal components from the feature files provided,
    and then use those to plot the data. The assumption is that better features should provide clearer separation
    between interictal and preictal data.

    :param feature_folder: The folder containing the feature files on which will perform the PCA analysis
    :param do_downsample: If True, downsampling will be performed on the data
    :param n_samples: The number of samples to take from each class, useful to make the calculation of the PCA
    transform faster
    :param frame_length: The number of windows that compose a frame in the extracted data
    :param sliding_frames: Whether sliding frames should be used for the features
    :param do_standardize: If True, the features will be standardized before the PCA
    :param processes: The number of processes to use for loading the dataframes.
    :return: Returns fig, a matplotlib figure of the transformed samples, and pca, the PCA transform object.
    """
    interictal, preictal, test_data = wavelet_classification.load_data_frames(feature_folder,
                                                                              frame_length=frame_length,
                                                                              sliding_frames=sliding_frames,
                                                                              processes=processes)

    if has_nan(interictal) or has_nan(preictal) or has_nan(test_data):
        print("WARNING: NaN values found, quitting!",
              file=sys.stderr)
        sys.exit(1)

    fig, pca = mould_data(interictal, preictal, test_data, do_downsample=do_downsample, n_samples=n_samples,
                          do_standardize=do_standardize)

    save_analysis(fig, pca, feature_folder, "pca_analysis")
    return fig, pca


def run_xcorr_pca_analysis(feature_folder,
                           frame_length=1,
                           do_downsample=True,
                           n_samples=100,
                           do_standardize=False,
                           sliding_frames=False,
                           processes=1):
    """Performs the same analysis as run_pca_analysis on cross-correlation features."""
    interictal, preictal, test_data = correlation_convertion.load_data_frames(feature_folder,
                                                                              frame_length=frame_length,
                                                                              sliding_frames=sliding_frames,
                                                                              processes=processes)
    fig, pca = mould_data(interictal, preictal, test_data, do_downsample=do_downsample, n_samples=n_samples,
                          do_standardize=do_standardize)

    save_analysis(fig, pca, feature_folder, "pca_analysis_frame_length_{}".format(frame_length))
    return fig, pca


def save_analysis(fig, pca, feature_folder, name):
    """Saves the plot as a PDF and pickles the PCA object, both in a folder for these features in output/plots."""
    timestamp = datetime.datetime.now().replace(microsecond=0).isoformat()
    plot_folder = os.path.join(OUTPUT_DIR, 'plots', get_feature_set_folder(feature_folder))
    os.makedirs(plot_folder, exist_ok=True)
    base_path = os.path.join(plot_folder, "{}_{}".format(name, timestamp))

    fig.savefig(base_path + '.pdf')
    with open(base_path + '.pickle', 'wb') as fp:
        pickle.dump(pca, fp)


def mould_data(interictal, preictal, test_data, do_downsample=True, n_samples=100, do_standardize=False):
    """Drops the class labels and optionally downsamples the data before plotting it with pca_transform."""
    interictal = interictal.drop('Preictal', axis=1)
    preictal = preictal.drop('Preictal', axis=1)

    if do_downsample:
        interictal = dataset.downsample(interictal, n_samples, do_segment_split=False)
        preictal = dataset.downsample(preictal, n_samples, do_segment_split=False)
        test_data = dataset.downsample(test_data, n_samples, do_segment_split=False)
    return pca_transform(interictal, preictal, test_data, do_standardize=do_standardize)


def pca_transform(interictal, preictal, test_data, do_standardize=False):
    """Plots the first two principal components of the data. Returns the figure and the PCA object."""
    concat_frames = [interictal, preictal, test_data]
    feature_matrix = pd.concat(concat_frames)
    if do_standardize:
        feature_matrix = (feature_matrix - feature_matrix.mean()) / feature_matrix.std()

    pca = PCA(n_components=2)
    trans_pca = pca.fit_transform(feature_matrix)

    # The rows are in the order interictal, preictal, test
    preictal_start = len(interictal)
    test_start = preictal_start + len(preictal)

    fig = plt.figure()
    plt.plot(trans_pca[:preictal_start, 0], trans_pca[:preictal_start, 1],
             'o', markersize=7, color='blue', label='Interictal')
    plt.plot(trans_pca[preictal_start:test_start, 0], trans_pca[preictal_start:test_start, 1],
             '^', markersize=7, color='red', alpha=0.5, label='Preictal')
    plt.plot(trans_pca[test_start:, 0], trans_pca[test_start:, 1],
             'x', markersize=7, color='green', alpha=0.5, label='Test')

    plt.xlabel('x_values')
    plt.ylabel('y_values')
    plt.legend()
    plt.title('Transformed samples with class labels')

    return fig, pca


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="""Script for creating PCA plots of data""")

    parser.add_argument("feature_folder",
                        help="""The folder containing the features""",)

    parser.add_argument("--no-downsample",
                        action='store_false',
                        default=True,
                        help="Disable downsampling of the majority class",
                        dest='do_downsample')

    parser.add_argument("--n-samples",
                        default=300,
                        type=int,
                        help="The number of samples to take from each dataset when downsampling",
                        dest='n_samples')

    parser.add_argument("--do-standardize",
                        default=False,
                        action='store_true',
                        help="Should the columns of the data be standardized (zero mean, standard deviation 1)",
                        dest='do_standardize')

    parser.add_argument("--processes",
                        help="How many processes should be used for parallelized work.",
                        dest='processes',
                        default=4,
                        type=int)

    parser.add_argument("--frame-length",
                        help="The size in windows each frame (feature vector) should be.",
                        dest='frame_length',
                        default=12,
                        type=int)

    parser.add_argument("--sliding-frames",
                        help="Enable oversampling by using a sliding frame over the windows",
                        dest='sliding_frames',
                        default=False,
                        action='store_true')

    parser.add_argument("--feature-type", help="What kind of features are being processed.",
                        choices=['hills', 'wavelets', 'xcorr'],
                        default='wavelets')

    logging.getLogger().setLevel('INFO')

    args = parser.parse_args()
    if args.feature_type != 'xcorr':  # We got 'wavelets' or 'hills'
        run_pca_analysis(args.feature_folder, do_downsample=args.do_downsample,
                         n_samples=args.n_samples,
                         sliding_frames=args.sliding_frames,
                         frame_length=args.frame_length,
                         do_standardize=args.do_standardize,
                         processes=args.processes)
    else:
        run_xcorr_pca_analysis(feature_folder=args.feature_folder,
                               frame_length=args.frame_length,
                               do_downsample=args.do_downsample,
                               n_samples=args.n_samples,
                               do_standardize=args.do_standardize,
                               sliding_frames=args.sliding_frames,
                               processes=args.processes)
