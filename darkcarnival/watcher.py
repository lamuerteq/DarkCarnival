"""Фоновый режим: один объект на всё время работы программы.

    IDLE  — раз в 0.25 с ищем боковую панель «ИГРА В ЯЩИКИ» (4 к/с, почти без нагрузки).
    ARMED — панель видна: захват до 60 к/с (min(game_fps, 60)), табличку таймера
            смотрим на каждом кадре. Цифры обратного отсчёта сменились надписью
            «САЙДШОУ N» → СТАРТ: блокируем мышь, дальше полный разбор каждого
            кадра (Session). Старт — только по этой цепочке (GameTrigger);
            запасного старта по показу лута нет.
    GAME  — Session: показ лута → падение → 7 волн → авто-пауза → открытия.
            Таймер «надпись → цифры» = начался выбор (резерв разблокировки).
            Надпись «Спасайтесь!» на табличке (удерживается END_HOLD_S подряд)
            = конец текущей мини-игры: завершаем сессию и возвращаемся в IDLE
            (в режиме 'wait').
            Игра закончилась → after_game: 'wait' — снова IDLE (программа ждёт
            следующую мини-игру), 'exit'/'menu' — Result.finished.
            Ложный старт (Session.aborted) → IDLE, но с паузой RETRY_COOLDOWN_S
            и требованием «свежего» состояния (смены таблички или пропажи
            панели), чтобы не перезапускаться на том же залипшем TITLE.

Тот же объект работает и на записи (analyzer, проверка на видео).
Параметр background оставлен для совместимости: старт всегда идёт через
GameTrigger (IDLE → ARMED → GAME), даже если передали background=False.
"""
from __future__ import annotations

from .config import _after_game_mode
from .session import Session, IDLE as PH_IDLE
from .trigger import (GameTrigger, IDLE, ARMED, GAME, STAGE_RU, timer_state,
                      panel_visible, END)
from .constants import (END_HOLD_S, GAME_PANEL_EVERY_S, GAME_PANEL_GONE_S,
                        GAME_TIMER_EVERY_S, RETRY_COOLDOWN_S, WANTS_FPS_ARMED_MAX,
                        WANTS_FPS_IDLE, WATCHER_END_EPS)

# Тайминги и удержание «Спасайтесь!» — из constants.py (GAME_TIMER_EVERY_S,
# GAME_PANEL_EVERY_S, GAME_PANEL_GONE_S, END_HOLD_S, RETRY_COOLDOWN_S).
_END_EPS = WATCHER_END_EPS


class Watcher:
    """Фоновый наблюдатель: триггер панели/таймера ведёт сессию IDLE → ARMED → GAME."""

    def __init__(self, grid, cfg=None, simulate=True, background=True):
        self.grid = grid
        self.cfg = cfg or {}
        self.simulate = simulate
        self.background = background
        self.log = []
        self.trigger = GameTrigger()
        self.games = 0                # сколько игр доведено до конца
        self.last_game = None         # Session последней законченной игры
        self.finished = False
        self.t = 0.0
        self._new_session()
        self.stage = IDLE             # старт только через GameTrigger, всегда из IDLE
        self._timer_at = -1e9
        self._panel_at = -1e9
        self._panel_seen = None
        self._res = None

    # ------------------------------------------------------------------
    def _new_session(self):
        self.session = Session(self.grid, self.cfg, simulate=self.simulate, log=self.log)
        self._end_since = None       # начало текущей серии кадров «Спасайтесь!»

    def _say(self, text):
        self.log.append((self.t, text))

    def _set_stage(self, st, why=''):
        if st != self.stage:
            self.stage = st
            self._say(f'{STAGE_RU[st]}' + (f' ({why})' if why else ''))

    def wants_fps(self, game_fps=60):
        """Сколько кадров/с нужно сейчас (живой режим снижает частоту захвата)."""
        if self.stage == IDLE:
            return WANTS_FPS_IDLE
        if self.stage == ARMED:
            # До 60 к/с: короткий TITLE (2 кадра при 60 к/с = 33 мс) должен
            # попасть в захват; выше 60 в ARMED смысла нет (дорогой захват).
            return min(int(game_fps), WANTS_FPS_ARMED_MAX)
        return game_fps

    # ------------------------------------------------------------------
    def update(self, frame, t):
        """Подать кадр в момент t; вернуть свежий/кэшированный Result наблюдения."""
        self.t = float(t)
        if self.finished:
            return self._result()
        if self.stage == GAME:
            return self._update_game(frame)
        if self.session.finished and self._after_session():
            # Сессия завершилась вне GAME — уже перешли в новое ожидание.
            return self._result()
        ev = self.trigger.update(frame, self.t) if self.trigger.due(self.t) else None
        if ev == 'armed':
            self._set_stage(ARMED, 'видна панель «ИГРА В ЯЩИКИ»')
        elif ev == 'idle':
            self._set_stage(IDLE, 'панель мини-игры пропала')
        elif ev == 'start':
            self._start('обратный отсчёт закончился, на табличке «САЙДШОУ»')
            return self._update_game(frame)
        return self._result()

    def _start(self, why):
        self.trigger.stage = GAME
        self._set_stage(GAME, why)
        self._panel_seen = self.t
        self.session.t = self.t
        self.session.start_game(why)

    def _update_game(self, frame):
        sess = self.session
        sess.t = self.t
        # «Спасайтесь!» проверяем на КАЖДОМ кадре (маленькая ROI, дёшево) и ДО
        # Session.update: иначе на кадре, где не подошёл 0.2-секундный опрос
        # таймера, Session успевает отметить ложный старт (15 с без лута), и
        # надпись теряется вместе с сессией. Опрос цифр/надписи для note_timer
        # по-прежнему идёт раз в GAME_TIMER_EVERY_S, но использует уже готовый st.
        end_pending = False             # END ещё копится, сессию не трогаем
        if not sess.finished:
            st = timer_state(frame)
            if st == END:
                self._timer_at = self.t
                if self._end_since is None:
                    self._end_since = self.t
                if self.t - self._end_since >= END_HOLD_S - _END_EPS:
                    sess._finish('надпись «Спасайтесь!»')
                else:
                    # Надпись под вопросом (блип/курсор): пропускаем Session.update,
                    # чтобы ложный старт на границе 15 с не успел сработать раньше,
                    # чем подтвердится END. Если следующий кадр не END — сессия
                    # продолжит обычную работу с этого кадра.
                    end_pending = True
            else:
                self._end_since = None
                if self.t - self._timer_at >= GAME_TIMER_EVERY_S:
                    self._timer_at = self.t
                    sess.note_timer(st)
        res = None
        if not sess.finished and not end_pending:
            res = sess.update(frame, self.t)
        stale = res is None
        if (not sess.finished and not end_pending
                and self.t - self._panel_at >= GAME_PANEL_EVERY_S):
            self._panel_at = self.t
            if panel_visible(frame):
                self._panel_seen = self.t
            elif (sess.phase == PH_IDLE and not sess.decoder.bursts and self._panel_seen is not None
                  and self.t - self._panel_seen >= GAME_PANEL_GONE_S):
                sess.aborted = True
                sess._unlock('панель мини-игры пропала')
                stale = True
        if self._after_session():
            return self._result()
        # note_timer/панель/_finish могли изменить paused/phase/has_answer —
        # тогда возвращаем свежий Result; иначе годится Result из update
        # (не считаем result() дважды на кадр).
        return self._result(sess.result() if stale else res)

    def _after_session(self):
        """Ложный старт / конец игры. True — сессия заменена новой (ждём дальше)."""
        sess = self.session
        if self.finished:
            return False
        mode = _after_game_mode(self.cfg)
        if sess.finished and self.stage != GAME:
            # Сессия завершилась вне GAME (не должно случаться в норме, но
            # защищаемся): не оставляем watcher с мёртвой сессией. В wait —
            # снова ждём следующую игру, иначе завершаем наблюдение.
            self.games += 1
            self.last_game = sess
            if mode == 'wait':
                self._new_session()
                self.trigger.reset()
                self._set_stage(IDLE, 'игра окончена, жду следующую')
                return True
            self.finished = True
            return False
        if self.stage != GAME:
            return False
        if sess.finished:
            self.games += 1
            self.last_game = sess
            if mode == 'wait':
                # Обычный конец игры в фоне: новая сессия, триггер без
                # cooldown/need_fresh — следующая мини-игра стартует как обычно.
                self._new_session()
                self.trigger.reset()
                self._set_stage(IDLE, 'игра окончена, жду следующую')
                return True
            self.finished = True
            return False
        if sess.aborted:
            # Ложный старт (15 с без лута / панель пропала): не даём триггеру
            # немедленно перезапуститься на том же залипшем TITLE — пауза и
            # требование смены таблички/пропажи панели перед новым стартом.
            self._new_session()
            self.trigger.reset(retry_cooldown=RETRY_COOLDOWN_S, now=self.t,
                               need_fresh=True)
            self._set_stage(IDLE, 'ложный старт')
            cooldown_left = self.trigger.retry_cooldown_left
            self._say(f'повторный старт: пауза {cooldown_left:g} с и только после '
                      'смены таблички или пропажи панели')
            return True
        return False

    # ------------------------------------------------------------------
    def _result(self, res=None):
        if res is None:
            res = self.session.result()
        res.stage = self.stage
        res.finished = self.finished
        return res

    # Совместимость: живой режим и тесты обращаются к этим полям
    @property
    def paused(self):
        """True, если текущая сессия на паузе."""
        return self.session.paused

    @property
    def mouse_locked(self):
        """True, если текущая сессия удерживает блокировку мыши."""
        return self.session.mouse_locked

    def result(self):
        """Снимок Result текущей сессии с учётом завершения/смены игры."""
        self._after_session()
        return self._result()
