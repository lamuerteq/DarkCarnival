"""Local game-field incident recorder. No audio, network or desktop capture."""
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import queue
import threading
from uuid import uuid4

import cv2

from . import config
from .vision import BIG, HEART

FPS = 12
SECONDS = 8
MAX_BYTES = 512 * 1024 * 1024


def library():
    return Path(config.data_dir()) / 'replays'


def summary(session, result, rect):
    x, y, right, bottom = rect
    def norm(pt):
        return [round(float(pt[0]-x)/(right-x), 5), round(float(pt[1]-y)/(bottom-y), 5)]
    labels = result.preview if result.phase == 'reveal' else result.labels
    slot = labels.index(HEART) if HEART in labels else None
    motion = session.decoder.motion if result.in_burst else {}
    def center(k):
        return norm(motion.get(k, session.grid.slots[k]))
    pos = None
    if slot is not None and slot not in result.opened and not result.incomplete:
        pos = center(slot)
    bags = [dict(slot=k, point=center(k), confidence=round(float(result.conf[k]), 3)
                 if result.phase != 'reveal' else None)
            for k, item in enumerate(labels)
            if item == BIG and k not in result.opened and not result.incomplete]
    return dict(bags=bags, t=round(result.t, 4), phase=result.phase, wave=result.bursts,
                slot=slot, heart=pos, confidence=round(float(result.conf[slot]), 3)
                if slot is not None and result.phase != 'reveal' else None,
                corners=[norm(p) for p in session.grid.corners])


def save_clip(folder, samples, reason, stats):
    folder.mkdir(parents=True, exist_ok=True)
    if sum(p.stat().st_size for p in folder.glob('*/replay.avi')) >= MAX_BYTES:
        raise OSError('Архив заполнен. Перенесите старые повторы.')
    dest = folder / (datetime.now().strftime('%Y-%m-%d_%H-%M-%S_') + uuid4().hex[:6])
    dest.mkdir()
    tmp = dest / 'writing.avi'
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'MJPG'), FPS, (800, 450))
    try:
        if not writer.isOpened():
            raise OSError('Не удалось создать видео MJPEG')
        for _, data in samples:
            writer.write(cv2.imdecode(data, cv2.IMREAD_COLOR))
    finally:
        writer.release()
    meta = dict(reason=reason, fps=FPS, frames=[s[0] for s in samples], **stats)
    (dest / 'events.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf8')
    tmp.replace(dest / 'replay.avi')
    return dest


class Recorder:
    def __init__(self, folder=None, *, automatic=True):
        self.automatic = automatic
        self.folder = Path(folder) if folder else library()
        self.ring = deque(maxlen=FPS*SECONDS)
        self.jobs = queue.Queue(maxsize=2)
        self.error = self.saved = None
        self.thread = None
        self.session = None
        self.clear()

    def clear(self):
        self.ring.clear()
        self.next_sample = self.previous = self.drop_at = None
        self.seen = set()
        self.aborted = 0

    def incident(self, reason, *, manual=False, **stats):
        if not self.ring or (not manual and reason in self.seen):
            return False
        if self.thread is None:
            self.thread = threading.Thread(target=self._write, name='Replay writer', daemon=False)
            self.thread.start()
        try:
            self.jobs.put_nowait((tuple(self.ring), reason, stats))
            self.seen.add(reason)
            return True
        except queue.Full:
            self.error = 'Запись занята. Часть событий пропущена.'
            return False

    def _write(self):
        while True:
            job = self.jobs.get()
            try:
                if job is None:
                    return
                self.saved = save_clip(self.folder, *job)
                self.error = None
            except Exception as exc:
                self.error = str(exc)
            finally:
                self.jobs.task_done()

    def close(self):
        if self.thread is not None:
            self.jobs.put(None)
            self.thread.join()
            self.thread = None

    def observe(self, frame, session, result, fps, backend):
        if self.session is not session:
            self.clear()
            self.session = session
        if result.phase not in ('reveal', 'drop', 'shuffle', 'settled', 'opening'):
            return
        t = result.t
        gap = t-self.previous if self.previous is not None else 0
        self.previous = t
        if self.next_sample is not None and t < self.next_sample - 0.001:
            return
        if self.next_sample is None or t - self.next_sample >= 1/FPS:
            self.next_sample = t
        self.next_sample += 1/FPS
        rect = session.grid.roi
        x, y, r, b = rect
        crop = frame[y:b, x:r]
        if not crop.size:
            return
        frame_small = cv2.resize(crop, (800,450), interpolation=cv2.INTER_LINEAR)
        ok, data = cv2.imencode('.jpg', frame_small, [cv2.IMWRITE_JPEG_QUALITY, 86])
        if not ok:
            return
        meta = summary(session, result, rect)
        self.ring.append((meta, data))
        while self.ring and t - self.ring[0][0]['t'] > SECONDS:
            self.ring.popleft()
        if not self.automatic:
            return
        def flag(reason):
            self.incident(reason, capture=backend, processed_fps=round(fps, 1))
        if gap >= .25 and result.phase == 'shuffle':
            flag('Пропуск кадров')
        if result.phase == 'drop':
            if self.drop_at is None:
                self.drop_at = t
            if t - self.drop_at > 3:
                flag('Не найдена сетка ящиков')
        mode = session.cfg.get('marker_mode')
        if result.phase in ('drop', 'shuffle') and not result.incomplete:
            expected = (session.cfg.get('loot_counts') or {}).get('big', 12)
            if mode in ('loot', 'bags') and len(meta['bags']) < expected:
                flag('Распознаны не все мешки 500')
            if mode != 'bags' and meta['slot'] is None:
                flag('Сердце не распознано')
        if session.decoder.aborted > self.aborted:
            flag('Обрыв волны')
            self.aborted = session.decoder.aborted
        if result.incomplete and not result.checking_gap:
            flag('Пропущены волны')
        elif result.has_answer and mode in ('loot','bags') and any(
                b['confidence'] is not None and b['confidence'] < .6 for b in meta['bags']):
            flag('Низкая уверенность в мешках 500')
        elif mode != 'bags' and result.has_answer and meta['confidence'] is not None and meta['confidence'] < .6:
            flag('Низкая уверенность')
        elif result.bursts and session.decoder.bursts[-1].get('recovered'):
            flag('Перекрытие ящика')
