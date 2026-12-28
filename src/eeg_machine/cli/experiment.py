"""
Module for running an experiment from its config file.
"""

# Built-in/Generic Imports
import argparse
import datetime
import os
import sys

# Own modules
from eeg_machine import setup_logging
from eeg_machine.classification import experiment
from eeg_machine.util import file_utils as fu


def main():
    parser = argparse.ArgumentParser(description="Trains and validates the models of an experiment, from the features "
                                                 "in output/features. The results go to output/replication.")
    parser.add_argument("config", help="Path to the config file, for example configs/experiments/E47.json")
    parser.add_argument("--check",
                        help="Compare the results with the recorded ones. The exit code is 1 if they don't match.",
                        action='store_true')
    parser.add_argument("--processes", help="The number of worker processes.", type=int, default=4)
    parser.add_argument("--subjects",
                        help="Only use these subjects, separated by commas. The recorded results are for all of them, "
                             "so it can't be combined with --check.",
                        type=lambda text: text.split(','))
    args = parser.parse_args()
    if args.subjects and not set(args.subjects) <= set(fu.SUBJECTS):
        parser.error("Unknown subjects, use some of {}".format(','.join(fu.SUBJECTS)))
    if args.subjects and args.check:
        parser.error("--check needs all subjects")

    config = experiment.load_config(args.config)
    name = os.path.splitext(os.path.basename(args.config))[0]
    if args.subjects:
        name = '_'.join([name, *args.subjects])

    timestamp = datetime.datetime.now().replace(microsecond=0).isoformat()
    _, listener = setup_logging('eeg-experiment', timestamp)
    try:
        aucs, submission = experiment.run(config, name, args.subjects or fu.SUBJECTS, args.processes)
    finally:
        listener.stop()
    if args.check and not experiment.check(config, aucs, submission):
        sys.exit(1)


if __name__ == '__main__':
    main()
