"""Small rotating diagnostic log and suppression for repeated noncritical events."""
from __future__ import annotations

import logging
import os
import threading
import time
from logging.handlers import RotatingFileHandler

from .config import data_dir


class LogLimiter:
    def __init__(self, interval=5.0, clock=time.monotonic):
        self.interval = float(interval)
        self.clock = clock
        self._last = {}
        self._lock = threading.Lock()

    def allow(self, key, critical=False):
        if critical:
            return True
        now = self.clock()
        with self._lock:
            previous = self._last.get(key, -float('inf'))
            if now - previous < self.interval:
                return False
            self._last[key] = now
            return True


def get_logger():
    logger = logging.getLogger('darkcarnival')
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        os.makedirs(data_dir(), exist_ok=True)
        handler = RotatingFileHandler(os.path.join(data_dir(), 'darkcarnival.log'),
                                      maxBytes=2 * 1024 * 1024, backupCount=3,
                                      encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(handler)
    except (OSError, ValueError):
        logger.addHandler(logging.NullHandler())
    return logger
