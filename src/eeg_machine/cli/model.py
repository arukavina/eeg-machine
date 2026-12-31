"""The command eeg-model, which runs an experiment from its config file."""

import argparse
import datetime
import os
import sys

from eeg_machine import setup_logging
from eeg_machine.classification import experiment
from eeg_machine.util import file_utils as fu


def main():
    parser = argparse.ArgumentParser(description="Trains and validates the models of an experiment, from the features "
                                                 "in output/features. The results go to output/replication.")
    parser.add_argument("config", help="Path to the config file, for example configs/experiments/E47.json")
    parser.add_argument("--check",
                        help="Compare the results with the reference, an earlier run that was saved with --record. The "
                             "exit code is 1 if they don't match.",
                        action='store_true')
    parser.add_argument("--record",
                        help="Save the results as the reference for --check: the AUCs in the config file and the "
                             "submission in output/submissions. This replaces the earlier reference.",
                        action='store_true')
    parser.add_argument("--processes", help="The number of worker processes.", type=int, default=4)
    parser.add_argument("--fresh", help="Read all feature files again and train everything again, without reusing "
                                        "finished parts.",
                        action='store_true')
    parser.add_argument("--subjects",
                        help="Only use these subjects, separated by commas. The reference is for all subjects of the "
                             "config, so it can't be combined with --check or --record.",
                        type=lambda text: text.split(','))
    args = parser.parse_args()
    if args.subjects and not set(args.subjects) <= set(fu.SUBJECTS):
        parser.error("Unknown subjects, use some of {}".format(','.join(fu.SUBJECTS)))
    if args.subjects and (args.check or args.record):
        parser.error("--check and --record need all subjects of the config")
    if args.check and args.record:
        parser.error("Use --check or --record, not both")

    config = experiment.load_config(args.config)
    name = os.path.splitext(os.path.basename(args.config))[0]
    if args.subjects:
        name = '_'.join([name, *args.subjects])

    timestamp = datetime.datetime.now().replace(microsecond=0).isoformat()
    _, listener = setup_logging('eeg-model', timestamp)
    try:
        results = experiment.run(config, name, args.subjects, args.processes, args.fresh)
    finally:
        listener.stop()
    if args.record:
        experiment.record(args.config, *results)
    if args.check and not experiment.check(config, *results):
        sys.exit(1)


if __name__ == '__main__':
    main()
