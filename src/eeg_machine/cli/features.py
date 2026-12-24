"""
Module for running the feature extraction and model training.
"""

# Built-in/Generic Imports
import datetime
import logging
import os

# Own
from eeg_machine import setup_logging
from eeg_machine.features import hills, wavelets, cross_correlate
from eeg_machine.util import settings_util as su


def extract_features(settings):
    """
    Extract features based on the dictionary *settings*. The type of features extracted depends on the key
    'FEATURE_TYPE' and should be 'xcorr', 'wavelets', 'hills' or 'combined'.

    :param settings: A dictionary with settings. Usually created from the json file 'FEATURE_SETTINGS.json' in the project root
                     directory.
    :return: None. The features will be saved as csv files to the directory given by the key 'FEATURE_PATH' in the
             settings dictionary.
    """
    feature_type = settings['FEATURE_TYPE']
    output_path = settings['FEATURE_PATH']
    window_size = settings['FEATURE_SETTINGS']['WINDOW_SIZE']
    frame_length = settings['FEATURE_SETTINGS']['FRAME_LENGTH']

    eeg_logger = logging.getLogger('eeg_machine.main')
    eeg_logger.info("Starting extract_features with the following arguments:")
    for s, v in settings.items():
        eeg_logger.info("\t{} = {}".format(s, v))

    # 'combined' extracts every type into its own folder
    if feature_type == 'combined':
        output_dirs = {name: os.path.join(output_path, name) for name in ('hills', 'xcorr', 'wavelets')}
    elif feature_type in ('hills', 'xcorr', 'wavelets'):
        output_dirs = {feature_type: output_path}
    else:
        raise ValueError("Unknown FEATURE_TYPE {!r}, use hills, xcorr, wavelets or combined".format(feature_type))

    common = dict(segment_paths=settings['TRAIN_DATA_PATH'],
                  workers=settings['WORKERS'],
                  sample_size=settings['SAMPLE_SIZE'],
                  only_missing_files=settings['ONLY_MISSING_FILES'],
                  resample_frequency=settings['FEATURE_SETTINGS']['RESAMPLE_FREQUENCY'],
                  normalize_signal=settings['FEATURE_SETTINGS']['NORMALIZE_SIGNAL'],
                  stats_glob=settings['STATS_FILES'],
                  window_size=window_size)

    if 'hills' in output_dirs:
        hills.extract_features(output_dir=output_dirs['hills'],
                               matlab_segment_format=settings['MATLAB_SEGMENT_FORMAT'],
                               feature_length_seconds=window_size * frame_length,
                               **common)
    if 'xcorr' in output_dirs:
        cross_correlate.extract_features(output_dir=output_dirs['xcorr'], **common)
    if 'wavelets' in output_dirs:
        wavelets.extract_features(output_dir=output_dirs['wavelets'],
                                  matlab_segment_format=settings['MATLAB_SEGMENT_FORMAT'],
                                  feature_length_seconds=window_size * frame_length,
                                  **common)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Extracts features and trains model")
    parser.add_argument("settings", help="Path to the FEATURE_SETTINGS.json to use for the training")

    args = vars(parser.parse_args())
    if args is None:
        print("Using default root FEATURE_SETTINGS.json location")
        args = {'settings': r'FEATURE_SETTINGS.json'}

    settings = su.get_settings(args['settings'])

    timestamp = datetime.datetime.now().replace(microsecond=0).isoformat()

    setup_logging('eeg-features', timestamp, settings['LOG_LEVEL'], settings['LOG_PATH'])
    eeg_logger = logging.getLogger('eeg_machine.main')

    eeg_logger.info("Extracting Features")
    extract_features(settings)


if __name__ == '__main__':
    main()
