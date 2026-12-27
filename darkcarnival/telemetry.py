"""Local round history and sampled process telemetry."""
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import time

from . import config


def history_path():
    return Path(config.data_dir()) / 'rounds.jsonl'


def save_round(row):
    path = history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf8') as file:
        file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def rounds(limit=100):
    result = deque(maxlen=limit)
    try:
        with history_path().open(encoding='utf8') as file:
            for line in file:
                try:
                    row = json.loads(line)
                    if isinstance(row, dict) and 'time' in row:
                        result.append(row)
                except ValueError:
                    pass
    except OSError:
        pass
    return list(reversed(result))


class Meter:
    def __init__(self):
        self.begin = time.monotonic()
        self.frames = self.skipped = self.recovered = self.gaps = 0
        self.decode = self.delay = self.cpu = self.rss = 0.
        self._wall, self._cpu = self.begin, time.process_time()

    def frame(self, processing, delay, missed, recovered, gap):
        self.frames += 1
        self.skipped += missed
        self.recovered += bool(recovered)
        self.gaps += bool(gap)
        weight = .12 if self.frames > 1 else 1.
        self.decode += (processing*1000 - self.decode)*weight
        self.delay += (max(0., delay)*1000 - self.delay)*weight

    def process(self):
        now = time.monotonic()
        if now - self._wall < 1.:
            return
        import os
        elapsed, used = now - self._wall, time.process_time()
        self.cpu = 100 * (used - self._cpu) / (elapsed * (os.cpu_count() or 1))
        self._wall, self._cpu = now, used
        try:
            import psutil
            self.rss = psutil.Process().memory_info().rss / 1048576
        except (ImportError, OSError):
            pass

    def diagnostic(self):
        return (f'{self.decode:.0f}/{self.delay:.0f} мс   CPU {self.cpu:.1f}%   '
                f'{self.rss:.0f} МБ  −{self.skipped} +{self.recovered}')

    def report(self, session, res, backend):
        values = [res.conf[k] for k, label in enumerate(res.labels) if label in ('heart', 'big')]
        if res.incomplete:
            values = []
        s = max(1., time.monotonic() - self.begin)
        return dict(time=datetime.now().isoformat(timespec='seconds'), waves=res.bursts,
                    expected=res.bursts_expected, bags=res.labels.count('big'),
                    heart='heart' in res.labels, incomplete=res.incomplete, samples=res.samples,
                    confidence=round(sum(values)/len(values),3) if values else None,
                    skipped=self.skipped, recovered=self.recovered, gaps=self.gaps,
                    fps=round(self.frames/s,1), decode_ms=round(self.decode,1),
                    delay_ms=round(self.delay,1), width=session.grid.w, height=session.grid.h,
                    backend=str(backend))
