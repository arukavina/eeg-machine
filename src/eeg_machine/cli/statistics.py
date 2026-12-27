"""
Module for running basic segment statistics.
"""

# Built-in/Generic Imports
import datetime
import logging
import os.path

# Own
from eeg_machine import setup_logging
from eeg_machine.features import basic_segment_statistics as bss
from eeg_machine.util.file_utils import OUTPUT_DIR


def main():
    import argparse

    parser = argparse.ArgumentParser(description="""Script for generating statistics about the segments""")

    parser.add_argument("feature_folder",
                        help="""The folder containing the .mat segments to be analyzed""")
    parser.add_argument("--glob-suffix",
                        help=("Unix-style glob patterns to select which files to run the analysis over. "
                              "This suffix will be appended to the class label (eg 'interictal') so should not be "
                              "expressed here. "
                              "Be sure to encase the pattern in \" so it won't be expanded by the shell."),
                        dest='glob_suffix', default='*')
    parser.add_argument("--csv-directory",
                        help="Which directory the statistics CSV file should be written to.",
                        dest='csv_directory',
                        default=os.path.join(OUTPUT_DIR, 'statistics'))
    parser.add_argument("--metrics",
                        nargs='+',
                        help="A selection of statistics to collect",
                        choices=bss.get_default_metrics().keys(),
                        dest='subset')
    parser.add_argument("--subtract-channel-average",
                        help=("Subtract the average of all channels from each channel first. Use it together with "
                              "SUBTRACT_CHANNEL_AVERAGE in the settings, and write to a separate folder."),
                        action='store_true',
                        dest='subtract_channel_average')
    args = parser.parse_args()

    timestamp = datetime.datetime.now().replace(microsecond=0).isoformat()

    setup_logging('eeg-stats', timestamp)
    eeg_logger = logging.getLogger('eeg_machine.main')

    eeg_logger.info("Calculating segment statistics")
    bss.calculate_statistics(args.feature_folder, args.csv_directory, args.glob_suffix, args.subset,
                             args.subtract_channel_average)


if __name__ == '__main__':
    main()
