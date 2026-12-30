"""EEG seizure prediction. This file sets up the logging."""

import logging
import logging.handlers
from logging.handlers import QueueHandler, QueueListener
import sys
import os
import multiprocessing
from importlib.metadata import PackageNotFoundError, version

from eeg_machine.util import file_utils

try:
    __version__ = version('eeg-machine')
except PackageNotFoundError:  # Not installed, for example when it runs from a copy of the source
    __version__ = '0.0.0'

eeg_logger = logging.getLogger(__name__)


def worker_init(q):
    """
    Sends the log of a worker process to a queue. With None the logging stays as it is.
    :param q: The queue from setup_logging.
    """
    if q is None:
        return
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(QueueHandler(q))


def setup_logging(name, timestamp, level=logging.DEBUG, log_path=file_utils.LOG_DIR):
    """
    Writes the log to the console and to two files, one of them with a limited size.
    :param name: The start of the file names.
    :param level: The level for the console. The files get everything.
    :return: The queue for worker_init and its listener. Stop the listener at the end.
    """

    os.makedirs(log_path, exist_ok=True)

    print("Logging to {}/ named: {}".format(log_path, name))

    log_file = file_utils.generate_filename(name, '.log', timestamp=timestamp)
    log_file_hist = file_utils.generate_filename(name, '_hist.log', timestamp=timestamp)

    formatter = logging.Formatter('%(asctime)s [%(threadName)s-%(processName)s] [%(levelname)s] '
                                  '[%(name)s::%(funcName)s()] :: %(message)s', datefmt='%m/%d/%Y %H:%M:%S')

    fh_path = os.path.join(log_path, log_file)
    file_handler = logging.FileHandler(fh_path)
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)

    fh_hist_path = os.path.join(log_path, log_file_hist)
    file_handler_hist = logging.handlers.RotatingFileHandler(fh_hist_path, 'a',  100 * 512 * 1024, backupCount=20)
    file_handler_hist.setFormatter(formatter)
    file_handler_hist.setLevel(logging.DEBUG)

    std_handler = logging.StreamHandler(sys.stdout)
    std_handler.setFormatter(formatter)
    std_handler.setLevel(level)

    eeg_logger.propagate = False
    eeg_logger.setLevel(logging.DEBUG)

    eeg_logger.addHandler(file_handler)
    eeg_logger.addHandler(file_handler_hist)
    eeg_logger.addHandler(std_handler)

    q = multiprocessing.Queue()
    ql = QueueListener(q, std_handler, file_handler, file_handler_hist)
    ql.start()

    eeg_logger.info('Logging configured at project level!')

    return q, ql

