import unittest

from darkcarnival.logging_utils import LogLimiter


class LogLimiterTests(unittest.TestCase):
    def test_repeats_are_limited_but_critical_events_are_never_suppressed(self):
        now = [0.0]
        limiter = LogLimiter(interval=2.0, clock=lambda: now[0])
        self.assertTrue(limiter.allow('repeat'))
        self.assertFalse(limiter.allow('repeat'))
        self.assertTrue(limiter.allow('repeat', critical=True))
        now[0] = 2.1
        self.assertTrue(limiter.allow('repeat'))


if __name__ == '__main__':
    unittest.main()
