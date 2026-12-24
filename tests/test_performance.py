"""Замеры производительности на реальных golden-кадрах (бюджет — предупреждение).

Тесты никогда не падают из-за медленной машины/CI: при превышении бюджета
выдаётся warnings.warn, а в вывод пишется измеренное время. Исключение —
только настоящая ошибка в коде (тогда тест падает как обычно).
"""
import statistics
import time
import unittest
import warnings
from pathlib import Path

import cv2
import numpy as np

from darkcarnival import config, vision, watcher

GOLDEN = Path(__file__).resolve().parent / 'fixtures' / 'golden'
BUDGET_MS = 50.0
FRAMES_PER_ROUND = 10
ROUNDS = 5
WATCHER_ROUNDS = 3
WATCHER_DT = 1.0 / 60.0


def _read_golden(name):
    path = GOLDEN / name
    frame = cv2.imread(str(path))
    if frame is None:
        raise RuntimeError(f'cannot read golden frame: {path}')
    return frame


def _synthetic_frame(w=1440, h=810):
    """Детерминированный синтетический кадр 1440x810 (запасной, если нет фикстур)."""
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    b = (40 + 60 * x + 20 * y)
    g = (50 + 30 * np.sin(6.0 * x) * 20 + 40 * y)
    r = (45 + 25 * np.cos(5.0 * y) * 20 + 30 * x)
    frame = np.clip(np.dstack([b, g, r]), 0, 255).astype(np.uint8)
    rng = np.random.default_rng(1440)
    for _ in range(40):
        cx, cy = int(rng.integers(100, w - 100)), int(rng.integers(80, h - 80))
        color = tuple(int(v) for v in rng.integers(40, 230, size=3))
        cv2.circle(frame, (cx, cy), int(rng.integers(8, 30)), color, -1)
    return frame


def _perceive(frame, grid):
    """Полный путь восприятия кадра: Evidence + лут + occupancy."""
    ev = vision.Evidence(frame, grid)
    gold, red, blue = vision.loot_metrics(ev)
    visible = vision.loot_visible(gold, red, blue)
    occ = ev.occupancy()
    return visible, occ


def _grid_for(frame):
    h, w = frame.shape[:2]
    return vision.Grid.from_config(config.default_config(), w, h)


class PerformanceTests(unittest.TestCase):
    def _report(self, label, median_ms, samples, budget_ms):
        text = (f'[perf] {label}: median {median_ms:.2f} ms/frame, '
                f'rounds {[round(v, 2) for v in samples]} ms '
                f'(budget {budget_ms:.0f} ms/frame, {len(samples)} rounds)')
        print(text)
        if median_ms > budget_ms:
            warnings.warn(f'{text} — бюджет превышен (не ошибка CI)', RuntimeWarning,
                          stacklevel=2)
        return text

    def test_evidence_and_loot_metrics_per_frame(self):
        """Evidence + loot_metrics + loot_visible + occupancy: медиана <= 50 мс/кадр."""
        golden = GOLDEN / 'reveal_09_5s.jpg'
        if golden.is_file():
            frame = _read_golden('reveal_09_5s.jpg')
            source = 'golden reveal_09_5s.jpg'
        else:  # pragma: no cover - фикстуры коммитятся вместе с тестом
            frame = _synthetic_frame()
            source = 'synthetic 1440x810'
        h, w = frame.shape[:2]
        self.assertEqual((w, h), (1440, 810))
        grid = _grid_for(frame)

        # Прогрев: импорт/кэши OpenCV и первые аллокации не входят в замер.
        for _ in range(3):
            _perceive(frame, grid)

        round_means = []
        for _ in range(ROUNDS):
            t0 = time.perf_counter()
            for _ in range(FRAMES_PER_ROUND):
                _perceive(frame, grid)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            round_means.append(elapsed_ms / FRAMES_PER_ROUND)

        median_ms = statistics.median(round_means)
        self._report(f'Evidence+loot_metrics+occupancy ({source}, {w}x{h})',
                     median_ms, round_means, BUDGET_MS)
        self.assertGreater(median_ms, 0.0)
        self.assertLess(median_ms, 10_000.0)  # заведомо не зависший замер

    def test_watcher_update_replay_per_frame(self):
        """Watcher.update на реальной последовательности кадров (IDLE -> ARMED -> GAME)."""
        grid = _grid_for(_read_golden('start_27_0s.jpg'))
        cfg = dict(config.default_config())
        # 0.5 с старт раунда (панель+цифры) -> 0.2 с TITLE (старт) -> 0.5 с показ лута.
        seq = (
            (_read_golden('start_27_0s.jpg'), 30),
            (_read_golden('reveal_08_0s.jpg'), 12),
            (_read_golden('reveal_09_5s.jpg'), 30),
        )

        def replay():
            w = watcher.Watcher(grid, dict(cfg), simulate=True, background=True)
            t = 0.0
            times = []
            stages = []
            for frame, count in seq:
                for _ in range(count):
                    t0 = time.perf_counter()
                    w.update(frame, t)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    times.append(elapsed_ms)
                    stages.append(w.stage)
                    t += WATCHER_DT
            return times, stages

        replay()  # прогрев
        round_means = []
        gameplay_frames = 0
        total_frames = 0
        for _ in range(WATCHER_ROUNDS):
            times, stages = replay()
            round_means.append(statistics.mean(times))
            gameplay_frames = stages.count(watcher.GAME)
            total_frames = len(stages)

        median_ms = statistics.median(round_means)
        self._report(
            f'Watcher.update replay ({total_frames} frames, {gameplay_frames} in GAME)',
            median_ms, round_means, BUDGET_MS)
        self.assertGreater(median_ms, 0.0)
        self.assertLess(median_ms, 10_000.0)


if __name__ == '__main__':
    unittest.main()
