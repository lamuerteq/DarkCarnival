"""Тесты tools/eval.py: манифест, поиск видео/GT, правила PASS/FAIL, агрегаты, CLI.

Видео не требуется: analyzer.run_frames/compare_gt либо подменяются лёгкими
заглушками, либо вызываются на синтетических объектах сессии.
"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
_MOD_PATH = ROOT / 'tools' / 'eval.py'
_spec = importlib.util.spec_from_file_location('dc_tools_eval', _MOD_PATH)
ev = importlib.util.module_from_spec(_spec)
sys.modules['dc_tools_eval'] = ev
_spec.loader.exec_module(ev)

N = 24
REVEAL = ['B'] * 12 + ['S'] * 7 + ['T'] * 4 + ['H']
FINAL = list(reversed(REVEAL))
GT_LOG = [
    (0.0, 'ожидание мини-игры'),
    (5.25, 'СТАРТ: обратный отсчёт закончился, на табличке «САЙДШОУ»'),
    (5.25, 'мышь заблокирована (симуляция); F8 — разблокировать и поставить на паузу'),
    (16.7, 'мышь разблокирована (симуляция): волна 7 подтверждена — перемешивание окончено'),
    (20.0, 'ИГРА ЗАКОНЧИЛАСЬ (симуляция): ящики открыты / поле исчезло'),
]


def make_gt(**over):
    """Синтетический GT в формате tools/ground_truth*.json (7 волн по паре [0,1])."""
    gt = {
        'video': 'clip.mp4',
        'fps': 60,
        'reveal': {'time_s': [4.0, 9.0], 'loot': list(over.pop('reveal', REVEAL))},
        'bursts': over.pop('bursts', None) or [
            {'n': i + 1, 'time_s': [10.0 + i, 10.5 + i], 'pairs': [[0, 1]],
             'static': list(range(2, N))}
            for i in range(7)
        ],
        'final': {'loot': list(over.pop('final', FINAL))},
        'timeline': {'title_only_first_visible': {'frame': 300, 'time_s': 5.0}},
    }
    gt.update(over)
    return gt


def make_watcher(log=(), stage='idle', games=1):
    return types.SimpleNamespace(log=list(log), stage=stage, games=games, finished=True)


def sess_for_gt(gt, labels=None, reveal=None, conf=None, decoder_pairs=None,
                log=(), **attrs):
    code = ev.analyzer.GT_CODE
    rev = [code[c] for c in gt['reveal']['loot']]
    fin = [code[c] for c in gt['final']['loot']]
    if decoder_pairs is None:
        decoder_pairs = [list(b['pairs']) for b in gt['bursts']]
    bursts = [{'pairs': [tuple(p) for p in pairs], 't0': 0.0, 't1': 1.0, 'margin': 0.5}
              for pairs in decoder_pairs]
    sess = types.SimpleNamespace(
        log=list(log),
        reveal=list(reveal) if reveal is not None else rev,
        labels=list(labels) if labels is not None else fin,
        reveal_conf=0.9, reveal_slot_conf=[1.0] * N, opened=set(),
        decoder=types.SimpleNamespace(bursts=bursts),
        phase='opening', has_answer=True, finished=True,
    )
    c = [1.0] * N if conf is None else list(conf)
    sess.slot_conf = lambda: list(c)
    for k, v in attrs.items():
        setattr(sess, k, v)
    return sess


def idle_sess(log=(), labels=None, conf=None):
    sess = types.SimpleNamespace(
        log=list(log), reveal=['unknown'] * N,
        labels=list(labels) if labels is not None else ['unknown'] * N,
        reveal_conf=0.0, reveal_slot_conf=[0.0] * N, opened=set(),
        decoder=types.SimpleNamespace(bursts=[]),
        phase='idle', has_answer=False, finished=False,
    )
    c = [0.0] * N if conf is None else list(conf)
    sess.slot_conf = lambda: list(c)
    return sess


def make_runner(table):
    """table: имя_файла -> (sess, watcher, frames) или callable(path, cfg, step)."""
    calls = []

    def runner(video_path, cfg, step, watcher_out):
        name = Path(video_path).name
        calls.append({'name': name, 'step': step, 'cfg': cfg})
        item = table[name]
        if callable(item):
            item = item(video_path, cfg, step)
        sess, watcher, frames = item
        if watcher is not None:
            watcher_out.append(watcher)
        last_res = types.SimpleNamespace(
            stage=getattr(watcher, 'stage', None),
            phase=getattr(sess, 'phase', None),
            conf=None,
            has_answer=getattr(sess, 'has_answer', None),
            reveal_conf=getattr(sess, 'reveal_conf', 0.0),
        )
        return sess, last_res, frames

    return runner, calls


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding='utf-8')


def touch(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'')


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k != 'DC_DATASET'}
    env.update(extra)
    return env


class BaseCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)


# ====================================================================== manifest


class ManifestTests(BaseCase):
    def test_manifest_entries_accepts_list_dict_and_strings(self):
        entries = ev.manifest_entries([{'video': 'a.mp4'}, 'b.mkv'])
        self.assertEqual([e['video'] for e in entries], ['a.mp4', 'b.mkv'])
        for key in ('videos', 'cases', 'entries', 'clips', 'items'):
            self.assertEqual(len(ev.manifest_entries({key: ['a.mp4']})), 1)
        self.assertEqual(ev.manifest_entries({'video': 'solo.mp4'})[0]['video'], 'solo.mp4')

    def test_manifest_entries_rejects_bad_shapes(self):
        for bad in ({}, {'videos': 'nope'}, [{'video': ''}], [123], {'videos': [{}]}):
            with self.assertRaises(ValueError):
                ev.manifest_entries(bad)

    def test_load_manifest_errors_and_ok(self):
        missing = self.tmp / 'missing.json'
        with self.assertRaises(ev.EvalConfigError):
            ev.load_manifest(missing)
        broken = self.tmp / 'broken.json'
        broken.write_text('{oops', encoding='utf-8')
        with self.assertRaises(ev.EvalConfigError):
            ev.load_manifest(broken)
        empty = self.tmp / 'empty.json'
        write_json(empty, {'nothing': []})
        with self.assertRaises(ev.EvalConfigError):
            ev.load_manifest(empty)
        good = self.tmp / 'good.json'
        write_json(good, {'videos': [{'video': 'x.mp4'}]})
        self.assertEqual(ev.load_manifest(good)[0]['video'], 'x.mp4')


# ====================================================================== discovery


class DiscoveryTests(BaseCase):
    def test_build_gt_index_scans_tools_ground_truth(self):
        root = self.tmp / 'repo'
        write_json(root / 'tools' / 'ground_truth.json', {**make_gt(), 'video': 'Ref One.mp4'})
        write_json(root / 'tools' / 'ground_truth_2.json', {**make_gt(), 'video': 'ref two.mp4'})
        (root / 'tools' / 'ground_truth_bad.json').write_text('{broken', encoding='utf-8')
        no_video = make_gt()
        no_video.pop('video')
        write_json(root / 'tools' / 'ground_truth_novideo.json', no_video)
        write_json(root / 'tools' / 'other.json', {**make_gt(), 'video': 'nope.mp4'})
        index = ev.build_gt_index(root)
        self.assertEqual(set(index), {'ref one.mp4', 'ref two.mp4'})
        self.assertEqual(index['ref one.mp4'].name, 'ground_truth.json')

    def test_discover_videos_sidecars_and_errors(self):
        vdir = self.tmp / 'videos'
        vdir.mkdir()
        gt = make_gt(notes='gt notes', camera='fixed', expected={'lock_window': [1.0, 2.0]})
        touch(vdir / 'good.mp4')
        write_json(vdir / 'good.json', gt)
        touch(vdir / 'neg.mkv')
        write_json(vdir / 'neg.json', {'expected': {'start': False, 'lock': False},
                                       'notes': 'desktop'})
        touch(vdir / 'plain.mp4')
        touch(vdir / 'bad.mp4')
        (vdir / 'bad.json').write_text('{not json', encoding='utf-8')
        touch(vdir / 'weird.mp4')
        write_json(vdir / 'weird.json', {'hello': 'world'})
        (vdir / 'readme.txt').write_text('x', encoding='utf-8')
        touch(vdir / '.hidden.mp4')
        touch(vdir / 'sub' / 'nested.mp4')

        specs, info = ev.collect_cases(videos=str(vdir), repo_root=self.tmp / 'empty',
                                       env={})
        by_name = {Path(s['video']).name: s for s in specs}
        self.assertEqual(set(by_name), {'good.mp4', 'neg.mkv', 'plain.mp4',
                                        'bad.mp4', 'weird.mp4'})
        self.assertEqual([Path(s['video']).name for s in specs],
                         ['bad.mp4', 'good.mp4', 'neg.mkv', 'plain.mp4', 'weird.mp4'])

        good = by_name['good.mp4']
        self.assertEqual(Path(good['ground_truth']), vdir / 'good.json')
        self.assertEqual(good['expected'], {'lock_window': [1.0, 2.0]})
        self.assertEqual(good['camera'], 'fixed')
        self.assertEqual(good['notes'], 'gt notes')
        self.assertFalse(good['negative'])
        self.assertIsNone(good['config_error'])

        neg = by_name['neg.mkv']
        self.assertIsNone(neg['ground_truth'])
        self.assertEqual(neg['expected'], {'start': False, 'lock': False})
        self.assertEqual(neg['notes'], 'desktop')
        self.assertIsNone(neg['config_error'])

        plain = by_name['plain.mp4']
        self.assertIsNone(plain['ground_truth'])
        self.assertIsNone(plain['expected'])
        self.assertIsNone(plain['config_error'])

        self.assertIn('cannot read sidecar', by_name['bad.mp4']['config_error'])
        self.assertIn('neither ground truth', by_name['weird.mp4']['config_error'])
        self.assertEqual(Path(info['explicit_videos_dir']).resolve(), vdir.resolve())

    def test_discover_videos_picks_gt_from_tools_index(self):
        root = self.tmp / 'repo'
        vdir = self.tmp / 'clips'
        vdir.mkdir()
        gt_path = root / 'tools' / 'ground_truth_7.json'
        write_json(gt_path, {**make_gt(), 'video': 'ref clip.mp4'})
        touch(vdir / 'ref clip.mp4')
        specs, _ = ev.collect_cases(videos=str(vdir), repo_root=root, env={})
        self.assertEqual(len(specs), 1)
        self.assertEqual(Path(specs[0]['ground_truth']).resolve(), gt_path.resolve())
        self.assertEqual(specs[0]['id'], 'ref clip')

    def test_manifest_priority_env_and_dedup(self):
        root = self.tmp / 'repo'
        write_json(root / 'dataset' / 'manifest.json',
                   {'videos': [{'id': 'ds', 'video': 'videos/a.mp4'}]})
        touch(root / 'dataset' / 'videos' / 'a.mp4')
        write_json(root / 'demos' / 'manifest.json',
                   {'videos': [{'id': 'dm', 'video': 'videos/b.mp4'}]})
        touch(root / 'demos' / 'videos' / 'b.mp4')
        touch(root / 'demos' / 'auto.mp4')

        specs, info = ev.collect_cases(repo_root=root, env={})
        self.assertEqual(info['manifest'], 'dataset/manifest.json')
        self.assertEqual([s['id'] for s in specs], ['ds', 'auto', 'b'])
        self.assertEqual([s['source'] for s in specs], ['manifest', 'auto', 'auto'])

        (root / 'dataset' / 'manifest.json').unlink()
        specs, info = ev.collect_cases(repo_root=root, env={})
        self.assertEqual(info['manifest'], 'demos/manifest.json')
        self.assertEqual(specs[0]['id'], 'dm')
        # b.mp4 из манифеста не дублируется автопоиском
        self.assertEqual([Path(s['video']).name for s in specs].count('b.mp4'), 1)

        (root / 'demos' / 'manifest.json').unlink()
        specs, info = ev.collect_cases(repo_root=root, env={})
        self.assertIsNone(info['manifest'])
        self.assertEqual([s['id'] for s in specs], ['auto', 'b', 'a'])

        # DC_DATASET (папка и файл манифеста) перекрывает манифесты по умолчанию
        ds2 = root / 'ds2'
        write_json(ds2 / 'manifest.json', {'videos': [{'id': 'envcase', 'video': 'clip.mp4'}]})
        touch(ds2 / 'clip.mp4')
        specs, info = ev.collect_cases(repo_root=root, env={'DC_DATASET': str(ds2)})
        self.assertEqual(info['manifest'], 'ds2/manifest.json')
        self.assertEqual(specs[0]['id'], 'envcase')
        specs, info = ev.collect_cases(repo_root=root,
                                       env={'DC_DATASET': str(ds2 / 'manifest.json')})
        self.assertEqual(info['manifest'], 'ds2/manifest.json')
        # явный manifest важнее DC_DATASET
        write_json(root / 'explicit.json', {'videos': [{'id': 'explicit', 'video': 'demos/auto.mp4'}]})
        specs, info = ev.collect_cases(manifest=str(root / 'explicit.json'), repo_root=root,
                                       env={'DC_DATASET': str(ds2)})
        self.assertEqual(info['manifest'], 'explicit.json')
        self.assertEqual(specs[0]['id'], 'explicit')

    def test_explicit_videos_overrides_default_scan_and_supports_subdir(self):
        root = self.tmp / 'repo'
        touch(root / 'demos' / 'default_scan.mp4')
        vdir = self.tmp / 'myclips'
        touch(vdir / 'top.mp4')
        touch(vdir / 'videos' / 'nested.mp4')
        specs, info = ev.collect_cases(videos=str(vdir), repo_root=root, env={})
        self.assertEqual([Path(s['video']).name for s in specs], ['top.mp4', 'nested.mp4'])
        self.assertIsNone(info['manifest'])

    def test_duplicate_ids_get_suffix(self):
        vdir = self.tmp / 'v'
        touch(vdir / 'a' / 'clip.mp4')
        touch(vdir / 'b' / 'clip.mp4')
        write_json(self.tmp / 'm.json', {'videos': [
            {'video': str(vdir / 'a' / 'clip.mp4')},
            {'video': str(vdir / 'b' / 'clip.mp4')},
        ]})
        specs, _ = ev.collect_cases(manifest=str(self.tmp / 'm.json'),
                                    repo_root=self.tmp / 'empty', env={})
        self.assertEqual([s['id'] for s in specs], ['clip', 'clip-2'])

    def test_missing_explicit_manifest_raises(self):
        with self.assertRaises(ev.EvalConfigError):
            ev.collect_cases(manifest=str(self.tmp / 'nope.json'),
                             repo_root=self.tmp, env={})

    def test_manifest_entry_config_errors_are_kept_for_scoring(self):
        root = self.tmp / 'repo'
        write_json(root / 'm.json', {'videos': [
            {'id': 'bad_exp', 'video': 'x.mp4', 'expected': 'nope'},
            {'id': 'bad_gt_type', 'video': 'x.mp4', 'ground_truth': 123},
        ]})
        specs, _ = ev.collect_cases(manifest=str(root / 'm.json'), repo_root=root, env={})
        self.assertIn('"expected" must be an object', specs[0]['config_error'])
        self.assertIn('ground_truth', specs[1]['config_error'])


# ====================================================================== expected


class ExpectedTests(BaseCase):
    def test_normalize_expected_negative_defaults(self):
        exp = ev.normalize_expected({'lock_window': [1, 2.5]}, negative=True)
        self.assertEqual(exp, {'start': False, 'lock': False, 'unlock': False,
                               'finish': False, 'lock_window': [1.0, 2.5]})
        self.assertTrue(ev.is_negative_expected(exp))
        exp2 = ev.normalize_expected({'start': True, 'negative_like': 1},
                                     negative=True, base={'finish': True})
        self.assertTrue(exp2['start'])
        self.assertFalse(exp2['lock'])
        self.assertTrue(exp2['finish'])
        self.assertTrue(ev.is_negative_expected(exp2))  # lock всё ещё False

    def test_normalize_expected_validation(self):
        self.assertEqual(ev.normalize_expected(None, negative=True)['start'], False)
        for bad in ([1], [1, 2, 3], ['a', 2], [True, 2], [5, 1]):
            with self.assertRaises(ValueError):
                ev.normalize_expected({'start_window': bad})
        with self.assertRaises(ValueError):
            ev.normalize_expected('nope')
        with self.assertRaises(ValueError):
            ev.normalize_expected({'start_ref_s': 'x'})
        exp = ev.normalize_expected({'start': 'false', 'lock': 'true'})
        self.assertIs(exp['start'], False)
        self.assertIs(exp['lock'], True)
        self.assertEqual(ev.normalize_expected({'start_ref_s': 3})['start_ref_s'], 3.0)

    def test_merge_expected_precedence(self):
        gt = {'expected': {'start': True, 'start_window': [5.0, 5.5]}}
        exp = ev.merge_expected(gt, {'expected': {'start': False}})
        self.assertIs(exp['start'], False)
        self.assertEqual(exp['start_window'], [5.0, 5.5])
        exp = ev.merge_expected(None, {'negative': True, 'expected': {'unlock': True}})
        self.assertEqual(exp, {'start': False, 'lock': False, 'unlock': True, 'finish': False})
        exp = ev.merge_expected({'negative': True}, {})
        self.assertEqual(exp, {'start': False, 'lock': False, 'unlock': False, 'finish': False})


# ====================================================================== scoring


def gt_result(**over):
    gt = {
        'reveal_ok': 24, 'reveal_total': 24,
        'final_ok': 24, 'final_total': 24,
        'n_bursts': [7, 7],
        'pairs': {'matched': 70, 'total': 70, 'extra': 0, 'missed': 0,
                  'precision': 1.0, 'recall': 1.0},
        'flagged': [], 'wrong_flagged': [], 'wrong_unflagged': [],
    }
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(gt.get(k), dict):
            gt[k] = {**gt[k], **v}
        else:
            gt[k] = v
    return {'error': None, 'expected': {}, 'trigger': {}, 'gt': gt}


class ScoreTests(BaseCase):
    def test_gt_pass_when_all_criteria_hold(self):
        self.assertEqual(ev.score_case(gt_result()), ('PASS', []))
        # ошибка только в слотах, помеченных «?» (wrong_flagged), не FAIL
        res = gt_result(wrong_flagged=[3, 7], flagged=[3, 7], final_ok=22)
        self.assertEqual(ev.score_case(res), ('FAIL', ['final 22/24']))
        res = gt_result(wrong_flagged=[3], flagged=[3])
        self.assertEqual(ev.score_case(res), ('PASS', []))

    def test_gt_each_criterion_fails(self):
        cases = [
            (gt_result(reveal_ok=23), 'reveal 23/24'),
            (gt_result(final_ok=23), 'final 23/24'),
            (gt_result(n_bursts=[6, 7]), 'bursts 6/7'),
            (gt_result(n_bursts=[8, 7]), 'bursts 8/7'),
            (gt_result(wrong_unflagged=[5, 9]), 'wrong unflagged slots: 5,9'),
        ]
        for res, reason in cases:
            status, reasons = ev.score_case(res)
            self.assertEqual(status, 'FAIL')
            self.assertIn(reason, reasons)

    def test_strict_requires_exact_pairs(self):
        res = gt_result(pairs={'matched': 68, 'total': 70, 'extra': 2, 'missed': 2})
        self.assertEqual(ev.score_case(res), ('PASS', []))
        status, reasons = ev.score_case(res, strict=True)
        self.assertEqual(status, 'FAIL')
        self.assertEqual(reasons, ['pairs 68/70 (extra 2, missed 2)'])
        # лишняя волна дополнительно увеличивает extra, но ловится и n_bursts
        res = gt_result(n_bursts=[8, 7], pairs={'extra': 10, 'missed': 0})
        self.assertIn('pairs 70/70 (extra 10, missed 0)', ev.score_case(res, strict=True)[1])

    def test_negative_expected_pass_fail_and_false_start(self):
        trig = ev.extract_events(None, make_watcher([(0.0, 'ожидание мини-игры')]))
        exp = ev.merge_expected(None, {'negative': True})
        ev.apply_trigger_expectations(trig, exp)
        self.assertFalse(trig['false_start'])
        res = {'error': None, 'expected': exp, 'trigger': trig, 'gt': None}
        self.assertEqual(ev.score_case(res), ('PASS', []))

        log = [(1.0, 'СТАРТ: x'), (1.0, 'мышь заблокирована (симуляция); F8'),
               (2.0, 'мышь разблокирована (симуляция): ок')]
        trig = ev.extract_events(None, make_watcher(log))
        ev.apply_trigger_expectations(trig, exp)
        self.assertTrue(trig['false_start'])
        res = {'error': None, 'expected': exp, 'trigger': trig, 'gt': None}
        status, reasons = ev.score_case(res)
        self.assertEqual(status, 'FAIL')
        self.assertIn('unexpected start at 1.00s', reasons)
        self.assertIn('unexpected lock at 1.00s', reasons)
        self.assertIn('unexpected unlock at 2.00s', reasons)

        # явный expected без unlock: неожиданная разблокировка не проверяется
        exp2 = ev.merge_expected(None, {'expected': {'start': False, 'lock': False}})
        trig = {'starts': [], 'locks': [], 'unlocks': [3.0], 'finishes': [],
                'aborts': [], 'stage': 'idle', 'games': 0, 'false_start': False}
        status, reasons = ev.score_case({'error': None, 'expected': exp, 'trigger': trig,
                                         'gt': None})
        self.assertEqual(status, 'FAIL')
        self.assertIn('unexpected unlock at 3.00s', reasons)

    def test_positive_expected_and_windows(self):
        trig = {'starts': [6.2], 'locks': [6.2], 'unlocks': [25.0], 'finishes': [],
                'aborts': [], 'stage': 'idle', 'games': 1, 'false_start': False}
        exp = {'start': True, 'lock': True, 'start_window': [6.0, 6.6],
               'lock_window': [6.0, 6.6], 'unlock_window': [24.7, 25.6], 'finish': True}
        res = {'error': None, 'expected': exp, 'trigger': trig, 'gt': None}
        status, reasons = ev.score_case(res)
        self.assertEqual(status, 'FAIL')
        self.assertEqual(reasons, ['expected finish, none seen'])

        trig2 = dict(trig, starts=[6.9], finishes=[40.0], unlocks=[])
        res = {'error': None, 'expected': exp, 'trigger': trig2, 'gt': None}
        _, reasons = ev.score_case(res)
        self.assertIn('start not in [6.00, 6.60]s (got 6.90)', reasons)
        self.assertIn('unlock not in [24.70, 25.60]s (got none)', reasons)

        exp_ok = {k: v for k, v in exp.items() if k != 'finish'}
        trig3 = dict(trig, unlocks=[24.7])  # граница окна включительно
        res = {'error': None, 'expected': exp_ok, 'trigger': trig3, 'gt': None}
        self.assertEqual(ev.score_case(res), ('PASS', []))

    def test_info_without_gt_and_expectations(self):
        res = {'error': None, 'expected': {}, 'trigger': {'starts': []}, 'gt': None}
        self.assertEqual(ev.score_case(res), ('INFO', []))
        res = {'error': None, 'expected': {}, 'trigger': {'starts': []}, 'gt': 'nope'}
        self.assertEqual(ev.score_case(res), ('INFO', []))

    def test_error_always_fails(self):
        res = {'error': 'video not found: x.mp4', 'expected': {}, 'trigger': {},
               'gt': gt_result()['gt']}
        self.assertEqual(ev.score_case(res), ('FAIL', ['error: video not found: x.mp4']))


# ====================================================================== trigger/log


class TriggerMetricsTests(BaseCase):
    def test_extract_events_and_latencies(self):
        log = GT_LOG + [
            (30.0, 'ложный старт — снова жду'),
            (30.0, 'мышь разблокирована (симуляция): лут так и не показали — ложный старт'),
        ]
        trig = ev.extract_events(None, make_watcher(log, stage='idle', games=1))
        self.assertEqual(trig['starts'], [5.25])
        self.assertEqual(trig['locks'], [5.25])
        self.assertEqual(trig['unlocks'], [16.7, 30.0])
        self.assertEqual(trig['finishes'], [20.0])
        self.assertEqual(trig['aborts'], [30.0])
        self.assertEqual(trig['stage'], 'idle')
        self.assertEqual(trig['games'], 1)
        gt = make_gt()
        ev.apply_trigger_expectations(trig, {}, gt)
        # старт: 5.25 - 5.0 (timeline.title_only_first_visible); разблокировка: 30.0 - 16.5
        self.assertEqual(trig['start_latency_s'], 0.25)
        self.assertEqual(trig['unlock_latency_s'], 13.5)
        self.assertEqual(trig['lock_to_unlock_s'], 24.75)
        self.assertFalse(trig['false_start'])

    def test_extract_events_fallbacks(self):
        log = [(1.0, 'СТАРТ: x'), (1.0, 'мышь заблокирована (симуляция); F8'),
               (2.345, 'мышь разблокирована (симуляция): ок')]
        sess = types.SimpleNamespace(log=log, finished=True)
        last = types.SimpleNamespace(stage='game', phase='opening')
        trig = ev.extract_events(sess, None, last)
        self.assertEqual(trig['starts'], [1.0])
        self.assertEqual(trig['unlocks'], [2.345])
        self.assertEqual(trig['stage'], 'game')
        self.assertEqual(trig['games'], 1)  # sess.finished
        ev.apply_trigger_expectations(trig, {})
        self.assertEqual(trig['unlocks'], [2.35])
        self.assertEqual(trig['lock_to_unlock_s'], 1.35)

    def test_gt_start_reference_variants(self):
        self.assertIsNone(ev.gt_start_reference(None))
        self.assertIsNone(ev.gt_start_reference({'fps': 60}))
        gt = {'fps': 60, 'timeline': {'title_only_first_visible': {'frame': 300}}}
        self.assertEqual(ev.gt_start_reference(gt), 5.0)
        gt = {'fps': 60, 'timeline': {'pregame_countdown_last_visible': {'time_s': 6.02}}}
        self.assertEqual(ev.gt_start_reference(gt), 6.02)
        self.assertEqual(ev.gt_start_reference({}, {'start_ref_s': 4.5}), 4.5)
        self.assertEqual(ev.gt_start_reference({'title_time_s': 2.5}), 2.5)
        self.assertEqual(ev.gt_unlock_reference({'bursts': [{'time_s': [1, 2.5]}]}), 2.5)
        self.assertEqual(ev.gt_unlock_reference(
            {'timeline': {'shuffle': {'time_s': [1, 3.5]}}}), 3.5)
        self.assertIsNone(ev.gt_unlock_reference({}))

    def test_session_summary_without_gt(self):
        labels = ['unknown'] * N
        labels[0], labels[1], labels[2] = 'big', 'heart', 'other'
        conf = [1.0] * N
        conf[5] = 0.2
        sess = idle_sess(labels=labels, conf=conf)
        sess.decoder = types.SimpleNamespace(bursts=[{'pairs': []}, {'pairs': []}])
        sess.reveal_conf = 0.42
        sess.phase = 'shuffle'
        sess.has_answer = False
        summary = ev.session_summary(sess)
        self.assertEqual(summary['rounds_decoded'], 2)
        self.assertEqual(summary['phase_final'], 'shuffle')
        self.assertIs(summary['has_answer'], False)
        self.assertEqual(summary['reveal_conf'], 0.42)
        self.assertEqual(summary['final_labels'][:4], ['B', 'H', 'o', '?'])
        self.assertEqual(summary['picks'], [1, 0])
        self.assertEqual(summary['low_conf_slots'], [5])
        self.assertEqual(summary['low_conf_count'], 1)
        self.assertEqual(len(summary['slot_conf']), N)

    def test_gt_metrics_and_picks(self):
        cmp = {
            'reveal_ok': 23, 'final_ok': 22, 'n_bursts': (8, 7),
            'bursts': [(1, 2, 2, [], []),
                       (2, 3, 3, [(4, 5)], [(6, 7)])],
            'flagged': [1, 4], 'final_wrong_flagged': [1],
            'final_wrong_unflagged': [9],
        }
        sess = types.SimpleNamespace(
            decoder=types.SimpleNamespace(bursts=[{'pairs': []}] * 7
                                          + [{'pairs': [[0, 1], [2, 3]]}]))
        m = ev.gt_metrics(sess, make_gt(), cmp)
        self.assertEqual(m['reveal_ok'], 23)
        self.assertEqual(m['reveal_total'], 24)
        self.assertEqual(m['final_ok'], 22)
        self.assertEqual(m['n_bursts'], [8, 7])
        self.assertEqual(m['extra_bursts'], 1)
        self.assertEqual([b['matched'] for b in m['bursts']], [2, 3])
        self.assertEqual(m['bursts'][1]['extra'], [[4, 5]])
        self.assertEqual(m['bursts'][1]['missed'], [[6, 7]])
        # matched 5, total 5, extra 1 + 2 пары лишней волны = 3, missed 1
        self.assertEqual(m['pairs'], {'matched': 5, 'total': 5, 'extra': 3, 'missed': 1,
                                      'precision': 0.625, 'recall': 1.0})
        self.assertEqual(m['flagged'], [1, 4])
        self.assertEqual(m['wrong_flagged'], [1])
        self.assertEqual(m['wrong_unflagged'], [9])

        gt = {'final': {'loot': ['B'] + ['S'] * 6 + ['H'] + ['B'] + ['S'] * 15}}
        labels = ['big'] + ['other'] * 6 + ['heart', 'big'] + ['unknown'] * 15
        picks = ev.picks_metrics(gt, labels, [1.0] * N)
        self.assertEqual(picks['slots'], [7, 0, 8])
        self.assertEqual(picks['good'], 3)
        self.assertTrue(picks['top3_ok'])
        labels2 = list(labels)
        labels2[8] = 'other'
        labels2[5] = 'big'  # слот 5 в GT — S, значит подсказка неверная
        picks2 = ev.picks_metrics(gt, labels2, [1.0] * N)
        self.assertIn(5, picks2['slots'])
        self.assertEqual(picks2['good'], 2)
        self.assertFalse(picks2['top3_ok'])


# ====================================================================== end-to-end


class EndToEndTests(BaseCase):
    def _write_case_files(self, root):
        demos = root / 'demos'
        vdir = demos / 'videos'
        for name in ('pos.mp4', 'bad.mp4', 'neg.mp4', 'free.mp4'):
            touch(vdir / name)
        gt = make_gt()
        write_json(vdir / 'pos.json', gt)
        write_json(vdir / 'bad.json', make_gt())

    def test_run_eval_mixed_cases_with_fake_runner(self):
        root = self.tmp / 'repo'
        self._write_case_files(root)
        vdir = root / 'demos' / 'videos'
        gt = make_gt()
        manifest = {'videos': [
            {'id': 'pos', 'video': 'videos/pos.mp4', 'ground_truth': 'videos/pos.json',
             'expected': {'start': True, 'lock': True, 'unlock': True,
                          'start_window': [5.0, 5.5], 'lock_window': [5.0, 5.5],
                          'unlock_window': [16.5, 17.0]},
             'camera': 'fixed', 'split': 'dev', 'notes': 'positive clip'},
            {'id': 'bad', 'video': 'videos/bad.mp4', 'ground_truth': 'videos/bad.json'},
            {'id': 'neg', 'video': 'videos/neg.mp4',
             'expected': {'start': False, 'lock': False}, 'notes': 'negative clip'},
            {'id': 'free', 'video': 'videos/free.mp4', 'notes': 'unlabeled'},
        ]}
        write_json(root / 'demos' / 'manifest.json', manifest)

        w_pos = make_watcher(GT_LOG, stage='idle', games=1)
        w_bad = make_watcher(GT_LOG, stage='idle', games=1)
        w_neg = make_watcher([(0.0, 'ожидание мини-игры')], stage='idle', games=0)
        free_log = [(1.0, 'ожидание мини-игры')]
        w_free = make_watcher(free_log, stage='idle', games=0)
        bad_labels = list(sess_for_gt(gt).labels)
        bad_labels[0] = 'other'  # GT FINAL[0] == 'H'; уверенность 1.0 -> wrong unflagged
        table = {
            'pos.mp4': (sess_for_gt(gt, log=GT_LOG), w_pos, 120),
            'bad.mp4': (sess_for_gt(gt, labels=bad_labels, log=GT_LOG), w_bad, 100),
            'neg.mp4': (idle_sess([(0.0, 'ожидание мини-игры')]), w_neg, 60),
            'free.mp4': (idle_sess(free_log), w_free, 30),
        }
        runner, calls = make_runner(table)
        out = self.tmp / 'out'
        summary = ev.run_eval(out=str(out), repo_root=root, env={}, runner=runner, quiet=True)
        self.assertEqual(len(calls), 4)
        self.assertEqual(summary['manifest'], 'demos/manifest.json')
        self.assertEqual(summary['cases_total'], 4)
        self.assertEqual(summary['skipped'], 0)

        cases = {c['id']: c for c in summary['cases']}
        pos = cases['pos']
        self.assertEqual(pos['status'], 'PASS')
        self.assertEqual(pos['error'], None)
        self.assertEqual(pos['camera'], 'fixed')
        self.assertEqual(pos['split'], 'dev')
        self.assertEqual(pos['notes'], 'positive clip')
        self.assertEqual(pos['video'], 'demos/videos/pos.mp4')
        self.assertEqual(pos['ground_truth'], 'demos/videos/pos.json')
        self.assertEqual(pos['gt']['reveal_ok'], 24)
        self.assertEqual(pos['gt']['final_ok'], 24)
        self.assertEqual(pos['gt']['n_bursts'], [7, 7])
        self.assertEqual(pos['gt']['pairs']['matched'], 7)
        self.assertEqual(pos['gt']['pairs']['precision'], 1.0)
        self.assertTrue(pos['picks']['top3_ok'])
        self.assertEqual(pos['picks']['good'], 3)
        self.assertEqual(pos['trigger']['starts'], [5.25])
        self.assertEqual(pos['trigger']['locks'], [5.25])
        self.assertEqual(pos['trigger']['unlocks'], [16.7])
        self.assertEqual(pos['trigger']['start_latency_s'], 0.25)
        self.assertEqual(pos['trigger']['unlock_latency_s'], 0.2)
        self.assertEqual(pos['trigger']['lock_to_unlock_s'], 11.45)
        self.assertFalse(pos['trigger']['false_start'])
        self.assertEqual(pos['runtime']['frames'], 120)
        self.assertEqual(pos['runtime']['step'], 1)
        self.assertGreater(pos['runtime']['fps'], 0)

        bad = cases['bad']
        self.assertEqual(bad['status'], 'FAIL')
        self.assertEqual(bad['gt']['reveal_ok'], 24)
        self.assertEqual(bad['gt']['final_ok'], 23)
        self.assertEqual(bad['gt']['wrong_unflagged'], [0])
        self.assertIn('final 23/24', bad['reasons'])
        self.assertIn('wrong unflagged slots: 0', bad['reasons'])

        neg = cases['neg']
        self.assertEqual(neg['status'], 'PASS')
        self.assertTrue(neg['negative'])
        self.assertEqual(neg['expected'], {'start': False, 'lock': False})
        self.assertFalse(neg['trigger']['false_start'])
        self.assertIsNone(neg['gt'])

        free = cases['free']
        self.assertEqual(free['status'], 'INFO')
        self.assertIsNone(free['gt'])
        self.assertFalse(free['negative'])
        self.assertEqual(free['log']['phase_final'], 'idle')
        self.assertEqual(free['log']['picks'], [])
        self.assertEqual(free['log']['low_conf_count'], 24)
        self.assertEqual(free['log']['final_labels'], ['?'] * 24)
        self.assertEqual(free['trigger']['stage'], 'idle')

        agg = summary['summary']
        self.assertEqual(agg['total'], 4)
        self.assertEqual(agg['passed'], 2)
        self.assertEqual(agg['failed'], 1)
        self.assertEqual(agg['info'], 1)
        self.assertEqual(agg['gt_cases'], 2)
        self.assertEqual(agg['negative_cases'], 1)
        self.assertEqual(agg['total_frames'], 310)
        self.assertEqual(agg['avg_reveal_ok'], 24.0)
        self.assertEqual(agg['avg_final_ok'], 23.5)
        self.assertEqual(agg['avg_pair_precision'], 1.0)
        self.assertEqual(agg['avg_pair_recall'], 1.0)
        self.assertEqual(agg['avg_start_latency_s'], 0.25)
        self.assertEqual(agg['avg_unlock_latency_s'], 0.2)
        self.assertEqual(agg['avg_lock_to_unlock_s'], 11.45)

        path = out / 'eval_summary.json'
        self.assertTrue(path.is_file())
        on_disk = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(on_disk['schema'], 'darkcarnival-eval/1')
        self.assertEqual(on_disk['summary'], agg)
        self.assertEqual([c['status'] for c in on_disk['cases']],
                         ['PASS', 'FAIL', 'PASS', 'INFO'])

    def test_failures_before_run_are_reported_not_raised(self):
        root = self.tmp / 'repo'
        demos = root / 'demos'
        touch(demos / 'videos' / 'missing_gt.mp4')
        touch(demos / 'videos' / 'malformed_gt.mp4')
        (demos / 'videos' / 'malformed_gt.json').write_text('{bad', encoding='utf-8')
        touch(demos / 'videos' / 'invalid_gt.mp4')
        write_json(demos / 'videos' / 'invalid_gt.json', {'reveal': {'loot': ['B']}})
        touch(demos / 'videos' / 'bad_exp.mp4')
        write_json(demos / 'manifest.json', {'videos': [
            {'id': 'missing_video', 'video': 'videos/nope.mp4'},
            {'id': 'missing_gt', 'video': 'videos/missing_gt.mp4',
             'ground_truth': 'videos/nope.json'},
            {'id': 'malformed_gt', 'video': 'videos/malformed_gt.mp4',
             'ground_truth': 'videos/malformed_gt.json'},
            {'id': 'invalid_gt', 'video': 'videos/invalid_gt.mp4',
             'ground_truth': 'videos/invalid_gt.json'},
            {'id': 'bad_exp', 'video': 'videos/bad_exp.mp4',
             'expected': {'start_window': [5, 1]}},
        ]})

        def runner(*args, **kwargs):
            raise AssertionError('runner must not be called for config/GT errors')

        out = self.tmp / 'out'
        summary = ev.run_eval(out=str(out), repo_root=root, env={}, runner=runner, quiet=True)
        self.assertEqual(summary['summary']['total'], 5)
        self.assertEqual(summary['summary']['failed'], 5)
        cases = {c['id']: c for c in summary['cases']}
        self.assertIn('video not found', cases['missing_video']['error'])
        self.assertIn('ground truth not found', cases['missing_gt']['error'])
        self.assertIn('cannot read ground truth', cases['malformed_gt']['error'])
        self.assertIn('invalid ground truth', cases['invalid_gt']['error'])
        self.assertIn('start_window', cases['bad_exp']['error'])
        for c in cases.values():
            self.assertEqual(c['status'], 'FAIL')
            self.assertTrue(c['reasons'][0].startswith('error: '))
            self.assertIsNone(c['trigger'])
        self.assertTrue((out / 'eval_summary.json').is_file())

    def test_sidecar_errors_fail_in_eval(self):
        root = self.tmp / 'repo'
        vdir = root / 'demos'
        touch(vdir / 'broken.mp4')
        (vdir / 'broken.json').write_text('{oops', encoding='utf-8')
        touch(vdir / 'weird.mp4')
        write_json(vdir / 'weird.json', {'hello': 1})
        summary = ev.run_eval(out=str(self.tmp / 'out'), repo_root=root, env={},
                              runner=lambda *a, **k: (_ for _ in ()).throw(AssertionError()),
                              quiet=True)
        cases = {c['id']: c for c in summary['cases']}
        self.assertEqual(cases['broken']['status'], 'FAIL')
        self.assertIn('cannot read sidecar', cases['broken']['error'])
        self.assertEqual(cases['weird']['status'], 'FAIL')
        self.assertIn('neither ground truth', cases['weird']['error'])

    def test_quick_limits_cases_and_reports_skipped(self):
        root = self.tmp / 'repo'
        vdir = root / 'demos' / 'videos'
        for name in ('a.mp4', 'b.mp4'):
            touch(vdir / name)
            write_json(vdir / (Path(name).stem + '.json'),
                       {'expected': {'start': False, 'lock': False}})
        logs = [(0.0, 'ожидание мини-игры')]
        table = {n: (idle_sess(logs), make_watcher(logs, games=0), 10)
                 for n in ('a.mp4', 'b.mp4')}
        runner, calls = make_runner(table)
        summary = ev.run_eval(out=str(self.tmp / 'out'), repo_root=root, env={},
                              quick=True, runner=runner, quiet=True)
        self.assertTrue(summary['quick'])
        self.assertEqual(summary['cases_total'], 2)
        self.assertEqual(summary['skipped'], 1)
        self.assertEqual(len(summary['cases']), 1)
        self.assertEqual([c['name'] for c in calls], ['a.mp4'])
        self.assertEqual(summary['cases'][0]['status'], 'PASS')

    def test_strict_flag_changes_pair_scoring(self):
        root = self.tmp / 'repo'
        vdir = root / 'demos' / 'videos'
        touch(vdir / 'clip.mp4')
        gt = make_gt()
        write_json(vdir / 'clip.json', gt)
        # 6 волн совпадают, в 7-й пара не та: reveal/final/7 волн — верно, но 6/7 пар
        pairs = [list(b['pairs']) for b in gt['bursts']]
        pairs[-1] = [[2, 3]]
        sess = sess_for_gt(gt, decoder_pairs=pairs, log=GT_LOG)
        watcher = make_watcher(GT_LOG, stage='idle', games=1)
        runner, _ = make_runner({'clip.mp4': (sess, watcher, 50)})
        soft = ev.run_eval(out=str(self.tmp / 'out_soft'), repo_root=root, env={},
                           runner=runner, quiet=True)
        c = soft['cases'][0]
        self.assertEqual(c['status'], 'PASS')
        self.assertEqual(c['gt']['pairs']['matched'], 6)
        self.assertEqual(c['gt']['pairs']['missed'], 1)
        self.assertEqual(c['gt']['pairs']['extra'], 1)
        hard = ev.run_eval(out=str(self.tmp / 'out_hard'), repo_root=root, env={},
                           runner=runner, strict=True, quiet=True)
        c2 = hard['cases'][0]
        self.assertEqual(c2['status'], 'FAIL')
        self.assertIn('pairs 6/7 (extra 1, missed 1)', c2['reasons'])
        self.assertTrue(hard['strict'])

    def test_default_runner_calls_run_frames_and_counts_frames(self):
        vfile = self.tmp / 'clip.mp4'
        vfile.write_bytes(b'not a real video')
        calls = {}

        def fake_iter(path, step=1):
            calls['iter'] = (str(path), step)
            yield 0.0, 'f0'
            yield 0.5, 'f1'
            yield 1.0, 'f2'

        def fake_run_frames(frames, cfg, on_frame=None, background=True, watcher_out=None):
            calls['cfg'] = dict(cfg)
            calls['watcher_out'] = watcher_out
            w = make_watcher([], stage='idle', games=0)
            if watcher_out is not None:
                watcher_out.append(w)
            calls['n_frames'] = sum(1 for _ in frames)
            sess = idle_sess([])
            return sess, None, None, types.SimpleNamespace(
                stage='idle', phase='idle', conf=None, has_answer=False, reveal_conf=0.0)

        spec = {'id': 'x', 'video': vfile, 'ground_truth': None, 'expected': None,
                'negative': False}
        with mock.patch.object(ev.analyzer, 'iter_video', side_effect=fake_iter), \
                mock.patch.object(ev.analyzer, 'run_frames', side_effect=fake_run_frames):
            res = ev.evaluate_case(spec, step=2)
        self.assertEqual(res['status'], 'INFO')
        self.assertEqual(calls['iter'], (str(vfile), 2))
        self.assertEqual(calls['n_frames'], 3)
        self.assertEqual(calls['cfg'], ev.config.default_config())
        self.assertEqual(len(calls['watcher_out']), 1)
        self.assertEqual(res['runtime']['frames'], 3)
        self.assertEqual(res['runtime']['step'], 2)
        self.assertGreater(res['runtime']['fps'], 0)

    def test_default_runner_exception_becomes_fail(self):
        vfile = self.tmp / 'clip.mp4'
        vfile.write_bytes(b'')

        def broken_iter(path, step=1):
            raise RuntimeError('не открывается видео: boom')
            yield  # pragma: no cover

        spec = {'id': 'x', 'video': vfile, 'ground_truth': None, 'expected': None,
                'negative': False}
        with mock.patch.object(ev.analyzer, 'iter_video', side_effect=broken_iter):
            res = ev.evaluate_case(spec)
        self.assertEqual(res['status'], 'FAIL')
        self.assertIn('RuntimeError: не открывается видео: boom', res['error'])
        self.assertEqual(res['reasons'], ['error: RuntimeError: не открывается видео: boom'])

    def test_console_formatters(self):
        res_pass = {
            'id': 'pos', 'status': 'PASS', 'error': None, 'reasons': [],
            'expected': {}, 'runtime': {'wall_s': 1.25, 'frames': 60, 'fps': 48.0, 'step': 1},
            'trigger': {'starts': [6.2], 'locks': [6.2], 'unlocks': [25.0], 'finishes': [],
                        'aborts': [], 'start_latency_s': 0.17, 'unlock_latency_s': 0.1,
                        'lock_to_unlock_s': 18.8},
            'log': {'phase_final': 'opening', 'has_answer': True, 'reveal_conf': 0.8,
                    'rounds_decoded': 7, 'final_labels': ['B'] * 24, 'picks': [0, 1, 2],
                    'low_conf_slots': [], 'low_conf_count': 0},
            'gt': {'reveal_ok': 24, 'reveal_total': 24, 'final_ok': 24, 'final_total': 24,
                   'n_bursts': [7, 7],
                   'pairs': {'matched': 70, 'total': 70, 'extra': 0, 'missed': 0,
                             'precision': 1.0, 'recall': 1.0},
                   'bursts': [{'n': 1, 'matched': 10, 'total': 10, 'extra': [], 'missed': []}],
                   'flagged': [], 'wrong_flagged': [], 'wrong_unflagged': []},
            'picks': {'slots': [0, 1, 2], 'good': 3, 'total': 3, 'top3_ok': True},
        }
        res_fail = {
            'id': 'bad', 'status': 'FAIL', 'error': None,
            'reasons': ['reveal 23/24', 'bursts 6/7'],
            'expected': {},
            'runtime': {'wall_s': 2.0, 'frames': 50, 'fps': 25.0, 'step': 1},
            'trigger': {'starts': [], 'locks': [], 'unlocks': [], 'finishes': [], 'aborts': []},
            'log': {}, 'picks': {'slots': [0, 5, 9], 'good': 2, 'total': 3, 'top3_ok': False},
            'gt': {'reveal_ok': 23, 'reveal_total': 24, 'final_ok': 24, 'final_total': 24,
                   'n_bursts': [6, 7],
                   'pairs': {'matched': 60, 'total': 70, 'extra': 0, 'missed': 10,
                             'precision': 1.0, 'recall': 0.857},
                   'bursts': [{'n': 7, 'matched': 0, 'total': 10, 'extra': [],
                               'missed': [[0, 1]]}],
                   'flagged': [], 'wrong_flagged': [], 'wrong_unflagged': []},
        }
        res_info = {
            'id': 'free', 'status': 'INFO', 'error': None, 'reasons': [], 'expected': {},
            'runtime': {'wall_s': 0.5, 'frames': 20, 'fps': 40.0, 'step': 1},
            'trigger': {'starts': [], 'locks': [], 'unlocks': [], 'finishes': [],
                        'aborts': [], 'stage': 'idle', 'games': 0},
            'log': {'phase_final': 'idle', 'has_answer': False, 'rounds_decoded': 0,
                    'reveal_conf': 0.0, 'low_conf_count': 24, 'picks': [],
                    'final_labels': ['?'] * 24, 'low_conf_slots': list(range(24))},
            'gt': None, 'picks': None,
        }
        res_err = {
            'id': 'oops', 'status': 'FAIL', 'error': 'video not found: x.mp4',
            'reasons': ['error: video not found: x.mp4'], 'expected': {},
            'runtime': {'wall_s': 0.0, 'frames': 0, 'fps': 0.0, 'step': 1},
            'trigger': None, 'log': None, 'gt': None, 'picks': None,
        }
        results = [res_pass, res_fail, res_info, res_err]
        table = ev.format_table(results)
        for token in ('STATUS', 'REVEAL', 'WRONG!', 'PICKS', '24/24', '23/24',
                      '70/70+0', '3/3', 'PASS', 'FAIL', 'INFO', '1.2s'):
            self.assertIn(token, table)
        details = '\n'.join(ev.format_details(results))
        self.assertIn('FAIL bad: reveal 23/24; bursts 6/7', details)
        self.assertIn('bad burst 7: 0/10 pairs missed [[0, 1]]', details)
        self.assertIn('bad picks [0, 5, 9]: good 2/3', details)
        self.assertIn('pos times: start_latency 0.17s', details)
        self.assertIn('INFO free: stage=idle games=0', details)
        self.assertIn('ERROR oops: video not found: x.mp4', details)

        agg = ev.aggregate(results)
        self.assertEqual((agg['total'], agg['passed'], agg['failed'], agg['info']), (4, 1, 2, 1))
        self.assertEqual(agg['gt_cases'], 2)
        self.assertEqual(agg['avg_reveal_ok'], 23.5)
        self.assertEqual(agg['avg_final_ok'], 24.0)
        self.assertEqual(agg['avg_wall_s'], 0.94)  # (1.25+2.0+0.5+0.0)/4
        self.assertEqual(agg['avg_fps'], 37.7)     # (48+25+40)/3
        self.assertEqual(agg['avg_lock_to_unlock_s'], 18.8)
        summary = {'summary': agg}
        text = ev.format_aggregate(summary)
        self.assertIn('4 case(s): 1 PASS, 2 FAIL, 1 INFO', text)
        self.assertIn('reveal 23.50/24', text)
        self.assertIn('start latency 0.17s', text)


# ====================================================================== CLI main


class MainTests(BaseCase):
    def _run_main(self, argv, root, env=None):
        buf = io.StringIO()
        env = clean_env() if env is None else env
        with mock.patch.object(ev, 'REPO_ROOT', Path(root)), \
                mock.patch.dict(os.environ, env, clear=True), \
                contextlib.redirect_stdout(buf), \
                contextlib.redirect_stderr(io.StringIO()):
            rc = ev.main(argv)
        return rc, buf.getvalue()

    def test_main_no_videos_returns_zero_and_writes_empty_summary(self):
        root = self.tmp / 'empty_repo'
        root.mkdir()
        out = self.tmp / 'out'
        rc, text = self._run_main(['--out', str(out)], root)
        self.assertEqual(rc, 0)
        self.assertIn('No videos found', text)
        data = json.loads((out / 'eval_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(data['schema'], 'darkcarnival-eval/1')
        self.assertEqual(data['errors'], [])
        self.assertEqual(data['cases'], [])
        self.assertIsNone(data['manifest'])
        self.assertEqual(data['summary']['total'], 0)
        self.assertEqual(data['summary']['failed'], 0)

        # явный пустой --videos: тоже 0 и пустая сводка
        empty_dir = self.tmp / 'empty_videos'
        empty_dir.mkdir()
        out2 = self.tmp / 'out2'
        rc, text = self._run_main(['--videos', str(empty_dir), '--out', str(out2)], root)
        self.assertEqual(rc, 0)
        self.assertIn('No videos found', text)
        data2 = json.loads((out2 / 'eval_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(data2['summary']['total'], 0)
        self.assertEqual(data2['cases'], [])

        # пустой манифест без видео
        write_json(root / 'demos' / 'manifest.json', {'videos': []})
        out3 = self.tmp / 'out3'
        rc, text = self._run_main(['--out', str(out3)], root)
        self.assertEqual(rc, 0)
        data3 = json.loads((out3 / 'eval_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(data3['manifest'], 'demos/manifest.json')
        self.assertEqual(data3['summary']['total'], 0)
        self.assertEqual(data3['errors'], [])

    def test_main_config_errors_return_two_with_summary(self):
        root = self.tmp / 'repo'
        root.mkdir()
        out = self.tmp / 'out'
        rc, text = self._run_main(['--manifest', str(root / 'nope.json'), '--out', str(out)],
                                  root)
        self.assertEqual(rc, 2)
        self.assertIn('eval:', text)
        data = json.loads((out / 'eval_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(data['cases'], [])
        self.assertEqual(data['summary']['total'], 0)
        self.assertTrue(data['errors'])
        self.assertIn('manifest not found', data['errors'][0])

        broken = root / 'broken.json'
        broken.write_text('{oops', encoding='utf-8')
        out2 = self.tmp / 'out2'
        rc, _ = self._run_main(['--manifest', str(broken), '--out', str(out2)], root)
        self.assertEqual(rc, 2)
        data2 = json.loads((out2 / 'eval_summary.json').read_text(encoding='utf-8'))
        self.assertIn('cannot read manifest', data2['errors'][0])

        bad_shape = root / 'bad_shape.json'
        write_json(bad_shape, {'videos': 'nope'})
        rc, _ = self._run_main(['--manifest', str(bad_shape), '--out', str(self.tmp / 'o3')],
                               root)
        self.assertEqual(rc, 2)

        with mock.patch.object(ev, 'REPO_ROOT', root), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                ev.main(['--step', '0'])
        self.assertEqual(cm.exception.code, 2)

    def test_main_returns_one_when_case_fails(self):
        root = self.tmp / 'repo'
        write_json(root / 'demos' / 'manifest.json',
                   {'videos': [{'id': 'gone', 'video': 'videos/gone.mp4'}]})
        out = self.tmp / 'out'
        rc, text = self._run_main(['--out', str(out)], root)
        self.assertEqual(rc, 1)
        data = json.loads((out / 'eval_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(data['summary']['failed'], 1)
        self.assertEqual(data['cases'][0]['status'], 'FAIL')
        self.assertIn('video not found', data['cases'][0]['error'])
        self.assertIn('Summary JSON:', text)
        self.assertIn('1 FAIL', text)

    def test_main_dc_dataset_env_manifest_used(self):
        root = self.tmp / 'repo'
        root.mkdir()
        ds = root / 'ds'
        write_json(ds / 'manifest.json', {'videos': [
            {'id': 'gone', 'video': 'x.mp4'}]})
        out = self.tmp / 'out'
        # Отсутствующее видео из DC_DATASET-манифеста -> FAIL без запуска runner.
        rc, _ = self._run_main(['--out', str(out)], root, env=clean_env(DC_DATASET=str(ds)))
        self.assertEqual(rc, 1)
        data = json.loads((out / 'eval_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(data['manifest'], 'ds/manifest.json')
        self.assertEqual(data['cases'][0]['id'], 'gone')
        self.assertIn('video not found', data['cases'][0]['error'])


if __name__ == '__main__':
    unittest.main()
