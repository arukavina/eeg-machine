"""
------------------------------------------------------------------------------------------------------
Script:    System __init__ file. Sets up logging
------------------------------------------------------------------------------------------------------
"""

# Built-in/Generic Imports
import logging
import logging.handlers
from logging.handlers import QueueHandler, QueueListener
import sys
import os
import multiprocessing
from importlib.metadata import PackageNotFoundError, version

# Own modules
from eeg_machine.util import file_utils

try:
    __version__ = version('eeg-machine')
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = '0.0.0'

eeg_logger = logging.getLogger(__name__)


def worker_init(q):
    """
    Initializer for multiprocessing workers. Sends the log records of the worker to the queue *q*, which is the first
    value returned by setup_logging. If *q* is None, the logging of the worker is left as it is.
    """
    if q is None:
        return
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(QueueHandler(q))


def setup_logging(name, timestamp, level=logging.DEBUG, log_path=file_utils.LOG_DIR):
    """
    Sets up the logger for the classification.
    :param name: The first part of the log file names
    :param timestamp: The timestamp to apply to the file
    :param level: The logging level for the console. The log files always get every record.
    :param log_path: The folder for the log files. Will be created if it doesn't exist.
    :return: A pair (queue, listener). Worker processes can log through the queue, see worker_init.
    """

    if not os.path.exists(log_path):
        os.makedirs(log_path)

    print("Logging to {}/ named: {}".format(log_path, name))

    log_file = file_utils.generate_filename(name, '.log', timestamp=timestamp)
    log_file_hist = file_utils.generate_filename(name, '_hist.log', timestamp=timestamp)

    formatter = logging.Formatter('%(asctime)s [%(threadName)s-%(processName)s] [%(levelname)s] '
                                  '[%(name)s::%(funcName)s()] :: %(message)s', datefmt='%m/%d/%Y %H:%M:%S')

    # Handlers

    # Simple
    fh_path = os.path.join(log_path, log_file)
    file_handler = logging.FileHandler(fh_path)
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)

    # Rotating
    fh_hist_path = os.path.join(log_path, log_file_hist)
    file_handler_hist = logging.handlers.RotatingFileHandler(fh_hist_path, 'a',  100 * 512 * 1024, backupCount=20)
    file_handler_hist.setFormatter(formatter)
    file_handler_hist.setLevel(logging.DEBUG)

    # Streaming
    std_handler = logging.StreamHandler(sys.stdout)
    std_handler.setFormatter(formatter)
    std_handler.setLevel(level)

    # Logger Config
    eeg_logger.propagate = False
    eeg_logger.setLevel(logging.DEBUG)

    # Adding Handlers
    eeg_logger.addHandler(file_handler)
    eeg_logger.addHandler(file_handler_hist)
    eeg_logger.addHandler(std_handler)

    q = multiprocessing.Queue()
    # Variable ql gets records from the queue and sends them to the handler
    ql = QueueListener(q, std_handler, file_handler, file_handler_hist)
    ql.start()

    eeg_logger.info('Logging configured at project level!')

    return q, ql

