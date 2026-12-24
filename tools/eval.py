"""Автоматическая оценка трекера DarkCarnival на наборе демо-записей.

    python tools/eval.py [--manifest PATH] [--videos DIR] [--out DIR]
                         [--step N] [--quick] [--strict]

Без аргументов ищет dataset/manifest.json или demos/manifest.json в корне
репозитория и видеозаписи в demos/, demos/videos/, dataset/videos/, dataset/
(плюс DC_DATASET). Для каждой записи запускает тот же конвейер, что и на
видео: analyzer.iter_video -> analyzer.run_frames (Watcher + Session).

Если видео нет — печатает сообщение, пишет пустой eval_summary.json в --out
(по умолчанию out/eval/) и выходит с кодом 0 (безопасно для CI).
Коды возврата: 0 — нет FAIL (или видео не найдено), 1 — есть FAIL,
2 — ошибка манифеста/аргументов.

Подробный протокол записи и разметки — docs/DEMOS.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_ROOT_DEFAULT = Path(__file__).resolve().parents[1]
if str(_ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(_ROOT_DEFAULT))

from darkcarnival import analyzer, config  # noqa: E402

REPO_ROOT = _ROOT_DEFAULT
SUMMARY_NAME = 'eval_summary.json'
SCHEMA = 'darkcarnival-eval/1'
VIDEO_EXTS = ('.mp4', '.mkv', '.mov', '.avi', '.webm', '.m4v')
MANIFEST_LIST_KEYS = ('videos', 'cases', 'entries', 'clips', 'items')
DEFAULT_MANIFESTS = ('dataset/manifest.json', 'demos/manifest.json')
DEFAULT_SCAN_DIRS = ('demos', 'demos/videos', 'dataset/videos', 'dataset')
GT_CODES = ('B', 'H', 'S', 'T')
BOOL_KEYS = ('start', 'lock', 'unlock', 'finish')
WINDOW_KEYS = ('start_window', 'lock_window', 'unlock_window', 'finish_window')
_META_KEYS = ('expected', 'negative', 'camera', 'notes', 'split', 'tags')
# Короткие коды для итоговой карты: other — это малый мешок ИЛИ том (S/T).
_LABEL_SHORT = {'big': 'B', 'heart': 'H', 'other': 'o', 'unknown': '?'}


class EvalConfigError(Exception):
    """Ошибка манифеста или путей (не ошибка отдельного видео)."""


def _n_slots():
    return int(getattr(analyzer, 'N_SLOTS', 24))


def _norm_key(path):
    try:
        return os.path.normcase(str(Path(path).resolve()))
    except OSError:
        return os.path.normcase(str(path))


def _display_path(path, root):
    if path is None:
        return None
    p = Path(path)
    try:
        rp = p.resolve()
    except OSError:
        rp = p
    try:
        return rp.relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return rp.as_posix()


def read_json(path):
    with open(path, 'r', encoding='utf-8-sig') as f:
        return json.load(f)


# ------------------------------------------------------------------ manifest


def manifest_entries(data):
    """Достать список записей из манифеста (list или объект с "videos"/...)."""
    if isinstance(data, list):
        raw = data
    elif isinstance(data, dict):
        raw = None
        for key in MANIFEST_LIST_KEYS:
            if isinstance(data.get(key), list):
                raw = data[key]
                break
        if raw is None and isinstance(data.get('video'), str):
            raw = [data]
        if raw is None:
            raise ValueError('manifest must be a list or an object with "videos": [...]')
    else:
        raise ValueError('manifest must be a JSON object or a list')
    entries = []
    for i, item in enumerate(raw):
        if isinstance(item, str):
            item = {'video': item}
        if not isinstance(item, dict):
            raise ValueError(f'entry #{i + 1} must be an object or a video path string')
        video = item.get('video')
        if not isinstance(video, str) or not video.strip():
            raise ValueError(f'entry #{i + 1} has no "video" path')
        entries.append(dict(item))
    return entries


def load_manifest(path):
    try:
        data = read_json(path)
    except FileNotFoundError:
        raise EvalConfigError(f'manifest not found: {path}')
    except Exception as exc:
        raise EvalConfigError(f'cannot read manifest {path}: {exc}')
    try:
        return manifest_entries(data)
    except ValueError as exc:
        raise EvalConfigError(f'invalid manifest {path}: {exc}')


# ------------------------------------------------------------------ expected


def _parse_window(key, value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{key} must be [min_s, max_s]')
    lo, hi = value
    if (isinstance(lo, bool) or isinstance(hi, bool)
            or not isinstance(lo, (int, float)) or not isinstance(hi, (int, float))):
        raise ValueError(f'{key} must contain two numbers [min_s, max_s]')
    lo, hi = float(lo), float(hi)
    if lo > hi:
        raise ValueError(f'{key}: min {lo} > max {hi}')
    return [lo, hi]


def normalize_expected(raw, negative=False, base=None):
    """Ожидания триггера: булевы start/lock/unlock/finish и окна *_window [lo, hi]."""
    exp = dict(base or {})
    for k in BOOL_KEYS:
        if k in exp:
            exp[k] = _as_bool(exp[k])
    if negative:
        for k in BOOL_KEYS:
            exp.setdefault(k, False)
    if raw is None:
        return exp
    if not isinstance(raw, dict):
        raise ValueError('"expected" must be an object')
    for k in BOOL_KEYS:
        if k in raw:
            exp[k] = _as_bool(raw[k])
    for k in WINDOW_KEYS:
        if k in raw:
            if raw[k] is None:
                exp.pop(k, None)
            else:
                exp[k] = _parse_window(k, raw[k])
    if raw.get('start_ref_s') is not None:
        v = raw['start_ref_s']
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError('start_ref_s must be a number')
        exp['start_ref_s'] = float(v)
    return exp


def is_negative_expected(exp):
    exp = exp or {}
    return exp.get('start') is False or exp.get('lock') is False


def _as_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(value)


def merge_expected(gt_obj, entry):
    """Ожидания из GT-файла (необязательное поле expected) + запись манифеста."""
    entry = entry or {}
    exp = {}
    negative = _as_bool(entry.get('negative')) or (
        isinstance(gt_obj, dict) and _as_bool(gt_obj.get('negative')))
    if negative:
        for k in BOOL_KEYS:
            exp[k] = False
    if isinstance(gt_obj, dict) and gt_obj.get('expected') is not None:
        exp.update(normalize_expected(gt_obj.get('expected')))
    raw = entry.get('expected')
    if raw is not None:
        exp.update(normalize_expected(raw))
    return exp


# ------------------------------------------------------------------ discovery


def looks_like_gt(obj):
    return (isinstance(obj, dict) and isinstance(obj.get('reveal'), dict)
            and isinstance(obj.get('bursts'), list)
            and isinstance(obj.get('final'), dict))


def looks_like_expectations(obj):
    if not isinstance(obj, dict):
        return False
    return any(k in obj for k in ('expected', 'negative') + WINDOW_KEYS)


def build_gt_index(root):
    """Карта имя_видео -> tools/ground_truth*.json (по полю "video" в GT)."""
    index = {}
    tools_dir = Path(root) / 'tools'
    if not tools_dir.is_dir():
        return index
    for p in sorted(tools_dir.glob('ground_truth*.json')):
        try:
            obj = read_json(p)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get('video'), str) and obj['video'].strip():
            index.setdefault(Path(obj['video']).name.lower(), p)
    return index


def _sidecar_for(video_path, gt_index):
    stem = video_path.stem
    candidates = (
        video_path.with_suffix('.json'),
        video_path.with_name(stem + '.gt.json'),
        video_path.parent / 'ground_truth' / (stem + '.json'),
    )
    for c in candidates:
        if c.is_file():
            return c
    if gt_index:
        hit = gt_index.get(video_path.name.lower())
        if hit is not None and Path(hit).is_file():
            return Path(hit)
    return None


def _merge_meta(entry, obj):
    for k in _META_KEYS:
        if k in obj and obj[k] is not None:
            entry[k] = obj[k]


def discover_videos(scan_dirs, gt_index=None):
    """Найти видео в папках (без рекурсии) и sidecar *.json / GT из tools/."""
    specs = []
    seen_dirs = set()
    for d in scan_dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        key = _norm_key(d)
        if key in seen_dirs:
            continue
        seen_dirs.add(key)
        try:
            children = sorted(d.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for vp in children:
            if (not vp.is_file() or vp.name.startswith('.')
                    or vp.suffix.lower() not in VIDEO_EXTS):
                continue
            entry = {'id': vp.stem, 'video': str(vp), '_auto': True, '_video_path': vp}
            sidecar = _sidecar_for(vp, gt_index)
            if sidecar is not None:
                try:
                    obj = read_json(sidecar)
                except Exception as exc:
                    entry['config_error'] = f'cannot read sidecar {sidecar.name}: {exc}'
                else:
                    if looks_like_gt(obj):
                        entry['ground_truth'] = str(sidecar)
                        _merge_meta(entry, obj)
                    elif looks_like_expectations(obj):
                        _merge_meta(entry, obj)
                    else:
                        entry['config_error'] = (
                            f'sidecar {sidecar.name} is neither ground truth '
                            f'(reveal/bursts/final) nor an expected block')
            specs.append(entry)
    return specs


def _resolve_video(raw, base_dir, root, scan_dirs):
    p = Path(raw)
    if p.is_absolute():
        return p
    bases = []
    if base_dir is not None:
        bases.append(Path(base_dir))
    bases.append(Path(root))
    bases.extend(Path(d) for d in scan_dirs)
    for b in bases:
        c = b / p
        if c.is_file():
            return c
    for d in scan_dirs:
        c = Path(d) / p.name
        if c.is_file():
            return c
    return (Path(base_dir) / p) if base_dir is not None else (Path(root) / p)


def _resolve_gt(raw, base_dir, root, video_path, scan_dirs):
    p = Path(raw)
    if p.is_absolute():
        return p
    bases = []
    if base_dir is not None:
        bases.append(Path(base_dir))
    bases.append(Path(root))
    if video_path is not None:
        bases.append(Path(video_path).parent)
    bases.extend(Path(d) for d in scan_dirs)
    for b in bases:
        c = b / p
        if c.is_file():
            return c
    c = Path(root) / 'tools' / p
    if c.is_file():
        return c
    return (Path(base_dir) / p) if base_dir is not None else (Path(root) / p)


def _make_spec(entry, base_dir, root, scan_dirs, source):
    video_path = entry.get('_video_path')
    if video_path is not None:
        video_path = Path(video_path)
    else:
        video_path = _resolve_video(str(entry['video']), base_dir, root, scan_dirs)
    config_error = entry.get('config_error')
    raw_gt = entry.get('ground_truth', entry.get('gt'))
    gt_path = None
    gt_inline = None
    if raw_gt is not None:
        if isinstance(raw_gt, dict):
            gt_inline = raw_gt
        elif isinstance(raw_gt, str) and raw_gt.strip():
            gt_path = _resolve_gt(raw_gt, base_dir, root, video_path, scan_dirs)
        elif config_error is None:
            config_error = '"ground_truth" must be a path string or an object'
    raw_expected = entry.get('expected')
    if raw_expected is not None and not isinstance(raw_expected, dict) and config_error is None:
        config_error = '"expected" must be an object'
    return {
        'id': str(entry.get('id') or entry.get('name') or video_path.stem),
        'video': video_path,
        'video_raw': entry.get('video'),
        'ground_truth': gt_path,
        'gt_inline': gt_inline,
        'expected': raw_expected if isinstance(raw_expected, dict) else None,
        'negative': _as_bool(entry.get('negative', False)),
        'camera': entry.get('camera'),
        'notes': entry.get('notes'),
        'split': entry.get('split'),
        'tags': entry.get('tags'),
        'source': source,
        'config_error': config_error,
    }


def _resolve_cli_path(raw, root):
    p = Path(raw)
    if p.is_absolute():
        return p
    c = Path.cwd() / p
    if c.exists():
        return c
    r = Path(root) / p
    if r.exists():
        return r
    return c


def collect_cases(manifest=None, videos=None, repo_root=None, env=None):
    """Собрать список кейсов из манифеста и/или видео в папках.

    Возвращает (specs, info). Ошибки манифеста (нет файла, битый JSON) —
    EvalConfigError; ошибки отдельных записей попадают в spec['config_error'].
    """
    root = Path(repo_root or REPO_ROOT).resolve()
    env = os.environ if env is None else env
    env_ds = env.get('DC_DATASET') or None
    env_path = None
    if env_ds:
        env_path = Path(env_ds)
        if not env_path.is_absolute():
            cand = Path.cwd() / env_path
            if cand.exists():
                env_path = cand
            else:
                cand = root / env_path
                env_path = cand if cand.exists() else Path.cwd() / env_path

    manifest_path = None
    if manifest:
        mp = _resolve_cli_path(manifest, root)
        if not mp.is_file():
            raise EvalConfigError(f'manifest not found: {mp}')
        manifest_path = mp
    elif env_path is not None:
        if env_path.is_file():
            manifest_path = env_path
        elif env_path.is_dir() and (env_path / 'manifest.json').is_file():
            manifest_path = env_path / 'manifest.json'
    if manifest_path is None:
        for rel in DEFAULT_MANIFESTS:
            cand = root / rel
            if cand.is_file():
                manifest_path = cand
                break

    if videos:
        vd = _resolve_cli_path(videos, root)
        scan_dirs = [vd, vd / 'videos']
    else:
        scan_dirs = []
        if env_path is not None:
            if env_path.is_dir():
                scan_dirs.extend([env_path, env_path / 'videos'])
            elif env_path.is_file():
                scan_dirs.extend([env_path.parent, env_path.parent / 'videos'])
        scan_dirs.extend(root / rel for rel in DEFAULT_SCAN_DIRS)

    entries = load_manifest(manifest_path) if manifest_path is not None else []
    base_dir = manifest_path.parent if manifest_path is not None else None
    specs = []
    seen = set()
    for entry in entries:
        spec = _make_spec(entry, base_dir, root, scan_dirs, 'manifest')
        specs.append(spec)
        seen.add(_norm_key(spec['video']))

    gt_index = build_gt_index(root)
    for entry in discover_videos(scan_dirs, gt_index):
        spec = _make_spec(entry, None, root, scan_dirs, 'auto')
        key = _norm_key(spec['video'])
        if key in seen:
            continue
        seen.add(key)
        specs.append(spec)

    used = {}
    for spec in specs:
        base = spec['id']
        n = used.get(base, 0) + 1
        used[base] = n
        if n > 1:
            spec['id'] = f'{base}-{n}'

    info = {
        'root': root,
        'manifest': _display_path(manifest_path, root) if manifest_path is not None else None,
        'manifest_path': manifest_path,
        'scan_dirs': [Path(d) for d in scan_dirs],
        'existing_scan_dirs': [Path(d) for d in scan_dirs if Path(d).is_dir()],
        'explicit_videos_dir': _display_path(_resolve_cli_path(videos, root), root) if videos else None,
    }
    return specs, info


# ------------------------------------------------------------------ ground truth


def validate_gt(obj, n_slots=None):
    """Проверить структуру GT. Возвращает None или текст проблемы."""
    n_slots = n_slots or _n_slots()
    if not isinstance(obj, dict):
        return 'ground truth must be a JSON object'
    for section in ('reveal', 'final'):
        sec = obj.get(section)
        if not isinstance(sec, dict):
            return f'missing "{section}" object'
        loot = sec.get('loot')
        if not isinstance(loot, list) or len(loot) != n_slots:
            return f'"{section}.loot" must list {n_slots} slots'
        bad = [c for c in loot if c not in GT_CODES]
        if bad:
            return f'"{section}.loot" has unknown codes: {sorted(set(map(str, bad)))}'
    bursts = obj.get('bursts')
    if not isinstance(bursts, list):
        return 'missing "bursts" list'
    for i, b in enumerate(bursts):
        if not isinstance(b, dict) or not isinstance(b.get('pairs'), list):
            return f'bursts[{i}] has no "pairs" list'
        for p in b['pairs']:
            if (not isinstance(p, (list, tuple)) or len(p) != 2
                    or not all(isinstance(x, int) and not isinstance(x, bool) for x in p)):
                return f'bursts[{i}] has a bad pair: {p!r}'
    return None


def _time_value(v, fps=None):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, dict):
        ts = v.get('time_s')
        if isinstance(ts, (int, float)) and not isinstance(ts, bool):
            return float(ts)
        fr = v.get('frame')
        if isinstance(fr, (int, float)) and not isinstance(fr, bool) and fps:
            try:
                return float(fr) / float(fps)
            except (TypeError, ValueError, ZeroDivisionError):
                return None
    return None


def gt_start_reference(gt, expected=None):
    """Момент старта игры по GT (timeline.title_only_first_visible и т.п.)."""
    if isinstance(expected, dict) and isinstance(expected.get('start_ref_s'), (int, float)):
        return float(expected['start_ref_s'])
    if not isinstance(gt, dict):
        return None
    fps = gt.get('fps')
    tl = gt.get('timeline')
    if isinstance(tl, dict):
        for key in ('title_only_first_visible', 'title_first_visible',
                    'pregame_countdown_last_visible'):
            t = _time_value(tl.get(key), fps)
            if t is not None:
                return t
    for key in ('title_time_s', 'start_time_s'):
        t = _time_value(gt.get(key), fps)
        if t is not None:
            return t
    return None


def gt_unlock_reference(gt):
    """Конец последней волны по GT — ориентир для разблокировки/паузы."""
    if not isinstance(gt, dict):
        return None
    bursts = gt.get('bursts')
    if isinstance(bursts, list) and bursts and isinstance(bursts[-1], dict):
        ts = bursts[-1].get('time_s')
        if (isinstance(ts, (list, tuple)) and len(ts) == 2
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in ts)):
            return float(ts[1])
    tl = gt.get('timeline')
    if isinstance(tl, dict) and isinstance(tl.get('shuffle'), dict):
        ts = tl['shuffle'].get('time_s')
        if (isinstance(ts, (list, tuple)) and len(ts) == 2
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in ts)):
            return float(ts[1])
    return None


# ------------------------------------------------------------------ trigger/log


def extract_events(sess, watcher=None, last_res=None):
    """Старты/блокировки/разблокировки/финиши из лога Watcher/Session."""
    log = []
    if watcher is not None and getattr(watcher, 'log', None):
        log = list(watcher.log)
    elif sess is not None and getattr(sess, 'log', None):
        log = list(sess.log)
    starts, locks, unlocks, finishes, aborts = [], [], [], [], []
    for item in log:
        try:
            t, txt = item
            t = float(t)
        except (TypeError, ValueError):
            continue
        s = str(txt)
        if s.startswith('СТАРТ'):
            starts.append(t)
        elif 'мышь разблокирована' in s:
            unlocks.append(t)
        elif 'мышь заблокирована' in s:
            locks.append(t)
        elif 'ИГРА ЗАКОНЧИЛАСЬ' in s:
            finishes.append(t)
        elif s.startswith('ложный старт'):
            aborts.append(t)
    stage = getattr(watcher, 'stage', None) if watcher is not None else None
    if stage is None and last_res is not None:
        stage = getattr(last_res, 'stage', None)
    games = getattr(watcher, 'games', None) if watcher is not None else None
    if games is None:
        games = 1 if (sess is not None and getattr(sess, 'finished', False)) else 0
    return {
        'starts': starts,
        'locks': locks,
        'unlocks': unlocks,
        'finishes': finishes,
        'aborts': aborts,
        'stage': stage if stage is not None else 'unknown',
        'games': int(games or 0),
    }


def apply_trigger_expectations(trig, expected=None, gt=None):
    """Добавить false_start, задержки и округлить времена (мутирует trig)."""
    exp = expected or {}
    starts = list(trig.get('starts') or [])
    locks = list(trig.get('locks') or [])
    unlocks = list(trig.get('unlocks') or [])
    trig['false_start'] = bool(
        (exp.get('start') is False and starts) or (exp.get('lock') is False and locks))
    start_ref = gt_start_reference(gt, exp)
    trig['start_latency_s'] = (
        round(starts[0] - start_ref, 2)
        if starts and start_ref is not None else None)
    unlock_ref = gt_unlock_reference(gt)
    trig['unlock_latency_s'] = (
        round(unlocks[-1] - unlock_ref, 2)
        if unlocks and unlock_ref is not None else None)
    trig['lock_to_unlock_s'] = (
        round(unlocks[-1] - locks[-1], 2)
        if unlocks and locks else None)
    for k in ('starts', 'locks', 'unlocks', 'finishes', 'aborts'):
        trig[k] = [round(float(t), 2) for t in (trig.get(k) or [])]
    return trig


def _session_labels(sess, n=None):
    n = n or _n_slots()
    labels = list(getattr(sess, 'labels', None) or [])
    if len(labels) != n:
        labels = ['unknown'] * n
    return labels


def _low_conf():
    return float(getattr(analyzer, 'LOW_CONF', 0.6))


def _slot_conf(sess, last_res, n):
    try:
        conf = sess.slot_conf()
        if conf is not None and len(conf) == n:
            return [float(x) for x in conf]
    except Exception:
        pass
    conf = getattr(last_res, 'conf', None) if last_res is not None else None
    if conf is not None and len(conf) == n:
        return [float(x) for x in conf]
    return [1.0] * n


def session_summary(sess, last_res=None, labels=None, conf=None):
    """Сводка по сессии без GT: фаза, волны, уверенность, итоговая карта, пики."""
    n = _n_slots()
    labels = list(labels) if labels is not None else _session_labels(sess, n)
    conf = list(conf) if conf is not None else _slot_conf(sess, last_res, n)
    low = _low_conf()
    low_slots = [k for k in range(n) if conf[k] < low]
    try:
        picks = [int(k) for k in analyzer.make_picks(labels, (), conf=conf)]
    except Exception:
        picks = []
    decoder = getattr(sess, 'decoder', None)
    bursts = getattr(decoder, 'bursts', None) if decoder is not None else None
    rounds = len(bursts) if isinstance(bursts, (list, tuple)) else 0
    phase = getattr(sess, 'phase', None)
    if phase is None and last_res is not None:
        phase = getattr(last_res, 'phase', None)
    has_answer = getattr(sess, 'has_answer', None)
    if has_answer is None and last_res is not None:
        has_answer = getattr(last_res, 'has_answer', None)
    reveal_conf = getattr(sess, 'reveal_conf', None)
    if reveal_conf is None and last_res is not None:
        reveal_conf = getattr(last_res, 'reveal_conf', None)
    return {
        'phase_final': phase,
        'has_answer': None if has_answer is None else bool(has_answer),
        'reveal_conf': round(float(reveal_conf or 0.0), 3),
        'rounds_decoded': rounds,
        'final_labels': [_LABEL_SHORT.get(str(x), str(x)) for x in labels],
        'picks': picks,
        'low_conf_slots': low_slots,
        'low_conf_count': len(low_slots),
        'slot_conf': [round(float(c), 3) for c in conf],
    }


# ------------------------------------------------------------------ GT metrics


def gt_metrics(sess, gt, cmp, decoder_bursts=None):
    """Свести результат analyzer.compare_gt в метрики для eval_summary.json."""
    n = _n_slots()
    per = []
    matched = total = extra = missed = 0
    for item in (cmp.get('bursts') or []):
        bidx, ok, tot, ext, mis = item
        ext = [list(p) for p in (ext or [])]
        mis = [list(p) for p in (mis or [])]
        per.append({
            'n': int(bidx), 'matched': int(ok), 'total': int(tot),
            'extra': ext, 'missed': mis,
        })
        matched += int(ok)
        total += int(tot)
        extra += len(ext)
        missed += len(mis)
    nb = cmp.get('n_bursts') or (0, 0)
    got_b, want_b = int(nb[0]), int(nb[1])
    db = decoder_bursts
    if db is None:
        dec = getattr(sess, 'decoder', None)
        db = getattr(dec, 'bursts', None) if dec is not None else None
    extra_bursts = 0
    if isinstance(db, (list, tuple)) and len(db) > want_b:
        extra_bursts = len(db) - want_b
        for b in db[want_b:]:
            if isinstance(b, dict):
                extra += len(b.get('pairs') or [])
    precision = matched / (matched + extra) if (matched + extra) else 0.0
    recall = matched / total if total else 0.0
    return {
        'reveal_ok': int(cmp.get('reveal_ok', 0)),
        'reveal_total': n,
        'final_ok': int(cmp.get('final_ok', 0)),
        'final_total': n,
        'n_bursts': [got_b, want_b],
        'extra_bursts': extra_bursts,
        'bursts': per,
        'pairs': {
            'matched': matched,
            'total': total,
            'extra': extra,
            'missed': missed,
            'precision': round(precision, 3),
            'recall': round(recall, 3),
        },
        'flagged': [int(k) for k in (cmp.get('flagged') or [])],
        'wrong_flagged': [int(k) for k in (cmp.get('final_wrong_flagged') or [])],
        'wrong_unflagged': [int(k) for k in (cmp.get('final_wrong_unflagged') or [])],
    }


def picks_metrics(gt, labels, conf):
    """Топ-3 подсказки трекера против GT: good = слоты с B или H в final.loot."""
    try:
        slots = [int(k) for k in analyzer.make_picks(list(labels), (), conf=list(conf))]
    except Exception:
        slots = []
    final = ((gt or {}).get('final') or {}).get('loot') or []
    good = sum(1 for k in slots if 0 <= k < len(final) and final[k] in ('B', 'H'))
    expected_good = sum(1 for c in final if c in ('B', 'H'))
    want = min(3, expected_good) if final else 0
    return {
        'slots': slots,
        'good': good,
        'total': len(slots),
        'top3_ok': bool(final) and len(slots) == want and good == len(slots),
    }


# ------------------------------------------------------------------ scoring


def score_case(res, strict=False):
    """Правила PASS/FAIL/INFO. Возвращает (status, reasons)."""
    if res.get('error'):
        return 'FAIL', [f"error: {res['error']}"]
    exp = res.get('expected') or {}
    trig = res.get('trigger') or {}
    events = {
        'start': list(trig.get('starts') or []),
        'lock': list(trig.get('locks') or []),
        'unlock': list(trig.get('unlocks') or []),
        'finish': list(trig.get('finishes') or []),
    }
    reasons = []
    for key in BOOL_KEYS:
        times = events[key]
        want = exp.get(key)
        if want is True and not times:
            reasons.append(f'expected {key}, none seen')
        elif want is False and times:
            reasons.append(f'unexpected {key} at {times[0]:.2f}s')
        win = exp.get(key + '_window')
        if win is not None:
            lo, hi = win
            if not any(lo <= t <= hi for t in times):
                got = ', '.join(f'{t:.2f}' for t in times) or 'none'
                reasons.append(f'{key} not in [{lo:.2f}, {hi:.2f}]s (got {got})')
    gt = res.get('gt')
    if isinstance(gt, dict):
        if gt.get('reveal_ok') != gt.get('reveal_total', _n_slots()):
            reasons.append(f"reveal {gt.get('reveal_ok')}/{gt.get('reveal_total', _n_slots())}")
        if gt.get('final_ok') != gt.get('final_total', _n_slots()):
            reasons.append(f"final {gt.get('final_ok')}/{gt.get('final_total', _n_slots())}")
        nb = gt.get('n_bursts') or [0, 0]
        if int(nb[0]) != int(nb[1]):
            reasons.append(f'bursts {nb[0]}/{nb[1]}')
        if gt.get('wrong_unflagged'):
            slots = ','.join(str(k) for k in gt['wrong_unflagged'])
            reasons.append(f'wrong unflagged slots: {slots}')
        if strict:
            pr = gt.get('pairs') or {}
            m = int(pr.get('matched', 0))
            tot = int(pr.get('total', 0))
            ext = int(pr.get('extra', 0))
            mis = int(pr.get('missed', 0))
            if ext or mis or m != tot:
                reasons.append(f'pairs {m}/{tot} (extra {ext}, missed {mis})')
    scoreable = isinstance(gt, dict) or bool(exp)
    if not scoreable:
        return 'INFO', []
    return ('PASS' if not reasons else 'FAIL'), reasons


# ------------------------------------------------------------------ running


def _default_runner(video_path, cfg, step, watcher_out):
    counter = {'n': 0}

    def frames():
        for t, frame in analyzer.iter_video(str(video_path), step=step):
            counter['n'] += 1
            yield t, frame

    sess, snap, snap_res, last_res = analyzer.run_frames(
        frames(), cfg, watcher_out=watcher_out)
    return sess, last_res, counter['n']


def evaluate_case(spec, step=1, strict=False, cfg=None, runner=None):
    """Прогнать один кейс и вернуть словарь результата (как в eval_summary.json)."""
    n = _n_slots()
    gt_path = spec.get('ground_truth')
    result = {
        'id': spec.get('id'),
        'video': spec.get('video_display') or Path(spec['video']).as_posix(),
        'ground_truth': spec.get('gt_display') or (
            Path(gt_path).as_posix() if gt_path is not None else None),
        'source': spec.get('source'),
        'camera': spec.get('camera'),
        'notes': spec.get('notes'),
        'split': spec.get('split'),
        'tags': spec.get('tags'),
        'negative': False,
        'expected': {},
        'status': 'FAIL',
        'reasons': [],
        'error': None,
        'runtime': {'wall_s': 0.0, 'frames': 0, 'fps': 0.0, 'step': int(step)},
        'trigger': None,
        'log': None,
        'gt': None,
        'picks': None,
    }

    def fail(error):
        result['error'] = error
        result['status'] = 'FAIL'
        result['reasons'] = [f'error: {error}']
        return result

    if spec.get('config_error'):
        return fail(spec['config_error'])
    video_path = Path(spec['video'])
    if not video_path.is_file():
        return fail(f'video not found: {video_path}')

    gt = None
    try:
        if spec.get('gt_inline') is not None:
            gt = spec['gt_inline']
        elif gt_path is not None:
            if not Path(gt_path).is_file():
                return fail(f'ground truth not found: {gt_path}')
            gt = read_json(gt_path)
    except Exception as exc:
        return fail(f'cannot read ground truth {gt_path}: {exc}')
    if gt is not None:
        problem = validate_gt(gt, n)
        if problem:
            return fail(f'invalid ground truth {gt_path or "<inline>"}: {problem}')

    try:
        expected = merge_expected(gt, spec)
    except Exception as exc:
        return fail(f'invalid expected: {exc}')
    result['expected'] = expected
    result['negative'] = is_negative_expected(expected)

    run_cfg = dict(cfg) if cfg is not None else config.default_config()
    run = _default_runner if runner is None else runner
    watcher_out = []
    t0 = time.perf_counter()
    try:
        sess, last_res, frames = run(video_path, run_cfg, step, watcher_out)
    except Exception as exc:
        wall = time.perf_counter() - t0
        result['runtime'] = {
            'wall_s': round(wall, 2), 'frames': 0, 'fps': 0.0, 'step': int(step)}
        return fail(f'{type(exc).__name__}: {exc}')
    wall = time.perf_counter() - t0
    frames = int(frames or 0)
    fps = (frames / wall) if wall > 0 else 0.0
    result['runtime'] = {
        'wall_s': round(wall, 2), 'frames': frames, 'fps': round(fps, 1), 'step': int(step)}

    watcher = watcher_out[0] if watcher_out else None
    trig = extract_events(sess, watcher, last_res)
    apply_trigger_expectations(trig, expected, gt)
    result['trigger'] = trig

    raw_labels = _session_labels(sess, n)
    conf = _slot_conf(sess, last_res, n)
    result['log'] = session_summary(sess, last_res, raw_labels, conf)

    if gt is not None:
        try:
            cmp = analyzer.compare_gt(sess, gt)
        except Exception as exc:
            return fail(f'compare_gt failed: {type(exc).__name__}: {exc}')
        result['gt'] = gt_metrics(sess, gt, cmp)
        result['picks'] = picks_metrics(gt, raw_labels, conf)

    status, reasons = score_case(result, strict=strict)
    result['status'] = status
    result['reasons'] = reasons
    return result


# ------------------------------------------------------------------ aggregate


def aggregate(results):
    """Итоговые счётчики и средние по списку результатов."""
    results = list(results or [])
    gt_results = [r for r in results if isinstance(r.get('gt'), dict)]
    runtimes = [r.get('runtime') or {} for r in results]
    walls = [float(rt['wall_s']) for rt in runtimes if rt.get('wall_s') is not None]
    fps = [float(rt['fps']) for rt in runtimes if rt.get('fps')]
    trig = [r.get('trigger') or {} for r in results]

    def avg(values, nd=2):
        vals = [float(v) for v in values if v is not None]
        if not vals:
            return None
        return round(sum(vals) / len(vals), nd)

    return {
        'total': len(results),
        'passed': sum(1 for r in results if r.get('status') == 'PASS'),
        'failed': sum(1 for r in results if r.get('status') == 'FAIL'),
        'info': sum(1 for r in results if r.get('status') == 'INFO'),
        'gt_cases': len(gt_results),
        'negative_cases': sum(1 for r in results if r.get('negative')),
        'total_frames': int(sum(int(rt.get('frames') or 0) for rt in runtimes)),
        'total_wall_s': round(sum(walls), 2),
        'avg_wall_s': avg(walls, 2),
        'avg_fps': avg(fps, 1),
        'avg_reveal_ok': avg([r['gt'].get('reveal_ok') for r in gt_results], 2),
        'avg_final_ok': avg([r['gt'].get('final_ok') for r in gt_results], 2),
        'avg_pair_precision': avg(
            [(r['gt'].get('pairs') or {}).get('precision') for r in gt_results], 3),
        'avg_pair_recall': avg(
            [(r['gt'].get('pairs') or {}).get('recall') for r in gt_results], 3),
        'avg_start_latency_s': avg([t.get('start_latency_s') for t in trig], 2),
        'avg_unlock_latency_s': avg([t.get('unlock_latency_s') for t in trig], 2),
        'avg_lock_to_unlock_s': avg([t.get('lock_to_unlock_s') for t in trig], 2),
    }


def empty_summary(step=1, strict=False, quick=False, errors=None):
    return {
        'schema': SCHEMA,
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'manifest': None,
        'videos_dir': None,
        'scan_dirs': [],
        'step': int(step),
        'strict': bool(strict),
        'quick': bool(quick),
        'cases_total': 0,
        'skipped': 0,
        'summary': aggregate([]),
        'cases': [],
        'errors': list(errors or []),
    }


def _write_summary(out_dir, summary):
    out_dir = Path(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    path = out_dir / SUMMARY_NAME
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return path


# ------------------------------------------------------------------ console


def _shorten(text, width=32):
    text = str(text)
    if len(text) <= width:
        return text
    return text[:width - 3] + '...'


def _fmt_time(seq):
    return f'{seq[0]:.2f}' if seq else '-'


def format_table(results):
    headers = ['STATUS', 'ID', 'REVEAL', 'FINAL', 'BURSTS', 'PAIRS', 'PICKS', 'FLAG',
               'WRONG!', 'START', 'LOCK', 'UNLOCK', 'TIME', 'FPS']
    rows = []
    for r in results:
        gt = r.get('gt')
        trig = r.get('trigger') or {}
        rt = r.get('runtime') or {}
        picks = r.get('picks')
        if isinstance(gt, dict):
            reveal = f"{gt.get('reveal_ok', 0)}/{gt.get('reveal_total', _n_slots())}"
            final = f"{gt.get('final_ok', 0)}/{gt.get('final_total', _n_slots())}"
            nb = gt.get('n_bursts') or [0, 0]
            bursts = f'{nb[0]}/{nb[1]}'
            pr = gt.get('pairs') or {}
            pairs = f"{pr.get('matched', 0)}/{pr.get('total', 0)}+{pr.get('extra', 0)}"
            pk = (f"{picks.get('good', 0)}/{picks.get('total', 0)}"
                  if isinstance(picks, dict) else '-')
            flag = str(len(gt.get('flagged') or []))
            wrong = str(len(gt.get('wrong_unflagged') or []))
        else:
            reveal = final = bursts = pairs = pk = flag = wrong = '-'
        wall = rt.get('wall_s')
        fps = rt.get('fps')
        rows.append([
            str(r.get('status', '?')),
            _shorten(r.get('id', '?')),
            reveal,
            final,
            bursts,
            pairs,
            pk,
            flag,
            wrong,
            _fmt_time(trig.get('starts')),
            _fmt_time(trig.get('locks')),
            _fmt_time(trig.get('unlocks')),
            f'{float(wall):.1f}s' if wall is not None else '-',
            f'{float(fps):.1f}' if fps is not None else '-',
        ])
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(cells):
        return '  '.join(c.ljust(widths[i]) for i, c in enumerate(cells)).rstrip()

    lines = [fmt(headers), '  '.join('-' * w for w in widths)]
    lines.extend(fmt(row) for row in rows)
    return '\n'.join(lines)


def format_details(results):
    lines = []
    for r in results:
        rid = r.get('id')
        st = r.get('status')
        err = r.get('error')
        if err:
            lines.append(f'ERROR {rid}: {err}')
            continue
        if st == 'FAIL':
            lines.append(f"FAIL {rid}: " + '; '.join(r.get('reasons') or []))
        gt = r.get('gt')
        trig = r.get('trigger') or {}
        if isinstance(gt, dict):
            for b in (gt.get('bursts') or []):
                if (b.get('matched') != b.get('total') or b.get('extra')
                        or b.get('missed')):
                    ext = f" extra {b['extra']}" if b.get('extra') else ''
                    mis = f" missed {b['missed']}" if b.get('missed') else ''
                    lines.append(
                        f"  {rid} burst {b.get('n')}: "
                        f"{b.get('matched')}/{b.get('total')} pairs{ext}{mis}")
            if gt.get('wrong_flagged'):
                lines.append(
                    f"  {rid} wrong but flagged (honest '?'): {gt['wrong_flagged']}"
                    f"  flagged slots: {gt.get('flagged')}")
            picks = r.get('picks')
            if isinstance(picks, dict) and not picks.get('top3_ok'):
                lines.append(
                    f"  {rid} picks {picks.get('slots')}: good {picks.get('good')}/"
                    f"{picks.get('total')} (expected 3/3 B/H)")
            lat = []
            if trig.get('start_latency_s') is not None:
                lat.append(f"start_latency {trig['start_latency_s']:.2f}s")
            if trig.get('unlock_latency_s') is not None:
                lat.append(f"unlock_latency {trig['unlock_latency_s']:.2f}s")
            if trig.get('lock_to_unlock_s') is not None:
                lat.append(f"lock_to_unlock {trig['lock_to_unlock_s']:.2f}s")
            if lat:
                lines.append(f"  {rid} times: " + ', '.join(lat))
        elif st == 'INFO':
            log = r.get('log') or {}
            lines.append(
                f"INFO {rid}: stage={trig.get('stage')} games={trig.get('games')} "
                f"aborts={trig.get('aborts') or []} phase={log.get('phase_final')} "
                f"has_answer={log.get('has_answer')} rounds={log.get('rounds_decoded')} "
                f"reveal_conf={log.get('reveal_conf')} low_conf={log.get('low_conf_count')} "
                f"picks={log.get('picks')} labels={''.join(log.get('final_labels') or [])}")
    return lines


def format_aggregate(summary):
    s = summary.get('summary') or {}
    parts = [f"{s.get('total', 0)} case(s): {s.get('passed', 0)} PASS, "
             f"{s.get('failed', 0)} FAIL, {s.get('info', 0)} INFO"]
    if s.get('avg_wall_s') is not None:
        parts.append(f"avg wall {s['avg_wall_s']:.1f}s")
    if s.get('avg_fps') is not None:
        parts.append(f"avg {s['avg_fps']:.1f} fps")
    if s.get('gt_cases'):
        bits = []
        if s.get('avg_reveal_ok') is not None:
            bits.append(f"reveal {s['avg_reveal_ok']:.2f}/24")
        if s.get('avg_final_ok') is not None:
            bits.append(f"final {s['avg_final_ok']:.2f}/24")
        if s.get('avg_pair_precision') is not None and s.get('avg_pair_recall') is not None:
            bits.append(
                f"pairs P {s['avg_pair_precision']:.3f} / R {s['avg_pair_recall']:.3f}")
        if s.get('avg_start_latency_s') is not None:
            bits.append(f"start latency {s['avg_start_latency_s']:.2f}s")
        if s.get('avg_unlock_latency_s') is not None:
            bits.append(f"unlock latency {s['avg_unlock_latency_s']:.2f}s")
        parts.append('GT avg: ' + ', '.join(bits))
    return 'Summary: ' + '; '.join(parts)


# ------------------------------------------------------------------ run_eval


def run_eval(manifest=None, videos=None, out=None, step=1, quick=False, strict=False,
             repo_root=None, env=None, runner=None, cfg=None, quiet=False):
    """Прогнать оценку, написать eval_summary.json, вернуть сводку (dict)."""
    root = Path(repo_root or REPO_ROOT).resolve()
    env = os.environ if env is None else env
    out_dir = Path(out) if out else (root / 'out' / 'eval')
    specs, info = collect_cases(manifest=manifest, videos=videos, repo_root=root, env=env)
    cases_total = len(specs)
    selected = specs[:1] if quick else list(specs)
    skipped = cases_total - len(selected)
    for spec in selected:
        spec['video_display'] = _display_path(spec['video'], root)
        spec['gt_display'] = (
            _display_path(spec['ground_truth'], root)
            if spec.get('ground_truth') is not None else None)

    if not quiet:
        head = f"DarkCarnival eval: {len(selected)}/{cases_total} case(s), step={step}"
        if strict:
            head += ', strict'
        if info['manifest']:
            head += f", manifest={info['manifest']}"
        print(head, flush=True)

    results = []
    for spec in selected:
        res = evaluate_case(spec, step=step, strict=strict, cfg=cfg, runner=runner)
        results.append(res)
        if not quiet:
            print(f"  [{res['status']}] {res['id']} ({res['runtime']['wall_s']:.1f}s)",
                  flush=True)

    summary = {
        'schema': SCHEMA,
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'manifest': info['manifest'],
        'videos_dir': info['explicit_videos_dir'],
        'scan_dirs': [_display_path(d, root) for d in info['existing_scan_dirs']],
        'step': int(step),
        'strict': bool(strict),
        'quick': bool(quick),
        'cases_total': cases_total,
        'skipped': skipped,
        'summary': aggregate(results),
        'cases': results,
        'errors': [],
    }
    summary_path = _write_summary(out_dir, summary)

    if not quiet:
        if not results:
            print('No videos found. Add clips to demos/ or dataset/videos/ '
                  'and/or a manifest - see docs/DEMOS.md.')
            print('  manifest: ' + (info['manifest'] or 'none'))
            print('  manifests checked: ' + ', '.join(DEFAULT_MANIFESTS)
                  + (', DC_DATASET' if env.get('DC_DATASET') else ''))
            dirs = [_display_path(d, root) for d in info['scan_dirs']]
            print('  video dirs checked: ' + (', '.join(dirs) if dirs else 'none'))
            print(f'Summary JSON: {summary_path} (empty)')
            return summary
        print()
        print(format_table(results))
        details = format_details(results)
        if details:
            print()
            print('\n'.join(details))
        print()
        print(format_aggregate(summary))
        print(f'Summary JSON: {summary_path}')
    return summary


# ------------------------------------------------------------------ CLI


def _positive_int(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError('must be an integer')
    if value < 1:
        raise argparse.ArgumentTypeError('must be >= 1')
    return value


def build_parser():
    ap = argparse.ArgumentParser(
        prog='python tools/eval.py',
        description='DarkCarnival: автоматическая оценка трекера на наборе демо-записей.')
    ap.add_argument('--manifest', help='путь к manifest.json (по умолчанию dataset/ или demos/)')
    ap.add_argument('--videos', help='папка с видео (и подпапкой videos/); sidecar *.json рядом')
    ap.add_argument('--out', help='куда писать eval_summary.json (по умолчанию out/eval/)')
    ap.add_argument('--step', type=_positive_int, default=1,
                    help='брать каждый N-й кадр (по умолчанию 1)')
    ap.add_argument('--quick', action='store_true',
                    help='прогнать только первую запись набора')
    ap.add_argument('--strict', action='store_true',
                    help='для GT-кейсов требовать ещё и точного совпадения пар во всех волнах')
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    root = Path(REPO_ROOT).resolve()
    out_dir = Path(args.out) if args.out else (root / 'out' / 'eval')
    try:
        summary = run_eval(
            manifest=args.manifest, videos=args.videos, out=args.out,
            step=args.step, quick=args.quick, strict=args.strict,
            repo_root=root, env=os.environ)
    except EvalConfigError as exc:
        print(f'eval: {exc}')
        summary = empty_summary(step=args.step, strict=args.strict, quick=args.quick,
                                errors=[str(exc)])
        try:
            sp = _write_summary(out_dir, summary)
            print(f'Summary JSON: {sp} (error)')
        except OSError as exc2:
            print(f'eval: cannot write summary: {exc2}')
        return 2
    except OSError as exc:
        print(f'eval: {exc}')
        return 2
    return 1 if summary['summary']['failed'] else 0


if __name__ == '__main__':
    sys.exit(main())
