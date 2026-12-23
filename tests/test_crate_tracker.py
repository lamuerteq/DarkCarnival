"""Synthetic-frame tests for the overlay crate tracker (no real video).

Frames are dark backgrounds with filled low-saturation grey-pink rectangles
(HSV S < 100, 45 < V < 170) drawn at known slot positions/sizes.
"""
import unittest

import cv2
import numpy as np

from darkcarnaval.crate_tracker import (
    CrateTracker,
    TrackerState,
    _LID_FILL_MIN,
    _LID_PINK_FRAC_MIN,
    _LID_S_LO,
    _LID_S_LO_FRAC_MIN,
    _LID_S_MEAN_MAX,
)
from darkcarnaval.vision import LID_S_MAX, LID_V_MAX, LID_V_MIN, N_SLOTS, Grid

W, H = 1440, 810
BG = (18, 18, 18)
LID_BGR = (150, 145, 150)      # S ~ 8, V = 150: inside the lid mask

# Distractor colors inside the old broad HSV lid mask (S < 100, 45 < V < 170)
# but outside the appearance gate.
WARM_PEDESTAL_BGR = [
    (84, 100, 130),    # S 90, V 130: warm brown, B < G
    (63, 78, 100),     # S 94, V 100: dark pedestal wood
    (75, 92, 118),     # S 93, V 118: warm brown
]
PARCHMENT_BGR = [
    (105, 130, 150),   # S 76, V 150: beige parchment
    (118, 145, 162),   # S 69, V 162: light parchment
    (120, 142, 155),   # S 58, V 155: borderline beige (just above mean S)
]
REAL_LID_SHADES = [
    LID_BGR,
    (148, 143, 150),   # S 12, V 150
    (152, 148, 152),   # S 7, V 152
    (140, 136, 143),   # S 12, V 143
]
LOW_SAT_WARM_BGR = (100, 110, 120)     # S 43, V 120: fails only the pink gate
SATURATED_PINK_GREY_BGR = (110, 110, 160)  # S 80, V 160: fails only sat gates


def draw_sparse_lid(frame, x, y, side, color=LID_BGR, arm=35):
    """Lid-colored filled square extended by thin cross arms (low fill ratio)."""
    draw_lid(frame, x, y, side, color=color)
    xi, yi = int(round(x)), int(round(y))
    cv2.line(frame, (xi - arm, yi), (xi + arm, yi), color, 3)
    cv2.line(frame, (xi, yi - arm), (xi, yi + arm), color, 3)


def make_grid():
    return Grid.from_config({}, W, H)


def make_frame(h=H, w=W):
    return np.full((h, w, 3), BG, np.uint8)


def draw_lid(frame, x, y, side, color=LID_BGR, angle_deg=0.0):
    """Filled lid-like square; optional rotation for camera rotation tests."""
    if abs(angle_deg) < 1e-9:
        x0 = int(round(x - side / 2.0))
        y0 = int(round(y - side / 2.0))
        x1 = int(round(x + side / 2.0))
        y1 = int(round(y + side / 2.0))
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, -1)
        return
    th = np.deg2rad(angle_deg)
    c, s = np.cos(th), np.sin(th)
    r = side / 2.0
    pts = np.array([[x + c * dx - s * dy, y + s * dx + c * dy]
                    for dx, dy in ((-r, -r), (r, -r), (r, r), (-r, r))])
    cv2.fillPoly(frame, [np.round(pts).astype(np.int32)], color)


def draw_lids(frame, centers, sides, color=LID_BGR, angle_deg=0.0):
    for (x, y), side in zip(centers, sides):
        draw_lid(frame, float(x), float(y), float(side), color=color, angle_deg=angle_deg)


def nominal_frame(grid):
    frame = make_frame(grid.h, grid.w)
    draw_lids(frame, grid.slots, grid.side)
    return frame


def frame_with(grid, centers, sides, angle_deg=0.0):
    frame = make_frame(grid.h, grid.w)
    draw_lids(frame, centers, sides, angle_deg=angle_deg)
    return frame


def similarity(points, scale, angle_deg, center=(W / 2.0, H / 2.0)):
    pts = np.asarray(points, dtype=np.float64)
    th = np.deg2rad(angle_deg)
    rot = scale * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    c = np.asarray(center, dtype=np.float64)
    return (pts - c) @ rot.T + c


def project(Hm, pts):
    pts = np.asarray(pts, dtype=np.float64)
    q = pts @ Hm[:, :2].T + Hm[:, 2]
    return q[:, :2] / q[:, 2:3]


class CrateTrackerTest(unittest.TestCase):
    def setUp(self):
        self.grid = make_grid()
        self.tracker = CrateTracker(self.grid)

    # ------------------------------------------------------------- helpers

    def assert_points_near(self, state, expected, tol=2.5):
        self.assertEqual(set(state.points), set(expected))
        for k, (ex, ey) in expected.items():
            px, py = state.points[k]
            self.assertLessEqual(float(np.hypot(px - ex, py - ey)), tol,
                                 f"slot {k}: {(px, py)} vs {(ex, ey)}")

    def assert_h_projects(self, state, expected, tol=2.0):
        self.assertIsNotNone(state.homography)
        self.assertEqual(state.homography.shape, (3, 3))
        self.assertTrue(np.all(np.isfinite(state.homography)))
        self.assertAlmostEqual(float(state.homography[2, 2]), 1.0, places=6)
        err = np.linalg.norm(project(state.homography, self.grid.slots) - expected, axis=1)
        self.assertLessEqual(float(err.max()), tol)

    def assert_nominal_h(self, state):
        Hm = state.homography
        self.assertIsNotNone(Hm)
        self.assertLess(float(np.abs(Hm[:2, :2] - np.eye(2)).max()), 0.03)
        # translation is in pixels: allow sub-pixel centroid rounding jitter
        self.assertLess(float(np.abs(Hm[:2, 2]).max()), 1.0)
        self.assertLess(float(np.abs(Hm[2, :2]).max()), 1e-4)
        self.assertAlmostEqual(float(Hm[2, 2]), 1.0, places=6)

    def nominal_expected(self):
        return {k: tuple(self.grid.slots[k]) for k in range(N_SLOTS)}

    def color_stats(self, color):
        """Gate statistics for a uniform BGR color."""
        px = np.full((16, 1, 3), color, np.uint8)
        s = cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[:, :, 1].reshape(-1)
        bgr = px.reshape(-1, 3).astype(np.int16)
        pink = ((bgr[:, 2] >= bgr[:, 1] - 1) & (bgr[:, 0] >= bgr[:, 1] - 1))
        return float(s.mean()), float((s < _LID_S_LO).mean()), float(pink.mean())

    def assert_old_mask_accepts(self, color):
        hsv = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_BGR2HSV)[0, 0]
        s, v = int(hsv[1]), int(hsv[2])
        self.assertLess(s, LID_S_MAX, color)
        self.assertGreater(v, LID_V_MIN, color)
        self.assertLess(v, LID_V_MAX, color)

    # --------------------------------------------------------------- tests

    def test_nominal_frame_finds_all_24_crates(self):
        st = self.tracker.update(nominal_frame(self.grid))
        self.assertIsInstance(st, TrackerState)
        self.assertEqual(st.count, 24)
        self.assertEqual(st.count, len(st.points))
        self.assertEqual(set(st.points), set(range(N_SLOTS)))
        self.assertEqual(set(st.sides), set(range(N_SLOTS)))
        self.assert_points_near(st, self.nominal_expected(), tol=1.5)
        for k in range(N_SLOTS):
            self.assertAlmostEqual(st.sides[k], float(self.grid.side[k]), delta=1.5)
        self.assert_h_projects(st, self.grid.slots, tol=1.0)
        self.assert_nominal_h(st)
        self.assertIs(self.tracker.state, st)

    def test_pan_shift_follows_all_crates(self):
        self.assertEqual(self.tracker.update(nominal_frame(self.grid)).count, 24)
        shift = np.array([40.0, 18.0])
        expected = self.grid.slots + shift
        st = self.tracker.update(frame_with(self.grid, expected, self.grid.side))
        self.assertGreaterEqual(st.count, 20)
        self.assertEqual(st.count, 24)
        self.assert_points_near(st, {k: tuple(expected[k]) for k in range(N_SLOTS)}, tol=2.5)
        self.assert_h_projects(st, expected, tol=2.0)

        # second, smaller move is tracked through the fitted homography
        expected2 = self.grid.slots + shift + np.array([12.0, -6.0])
        st2 = self.tracker.update(frame_with(self.grid, expected2, self.grid.side))
        self.assertEqual(st2.count, 24)
        self.assert_points_near(st2, {k: tuple(expected2[k]) for k in range(N_SLOTS)}, tol=2.5)
        self.assert_h_projects(st2, expected2, tol=2.0)

    def test_scale_and_rotation_followed(self):
        self.tracker.update(nominal_frame(self.grid))
        scale, angle = 0.9, 3.0
        expected = similarity(self.grid.slots, scale, angle)
        frame = frame_with(self.grid, expected, self.grid.side * scale, angle_deg=angle)
        st = self.tracker.update(frame)
        self.assertEqual(st.count, 24)
        self.assert_points_near(st, {k: tuple(expected[k]) for k in range(N_SLOTS)}, tol=2.5)
        self.assert_h_projects(st, expected, tol=2.5)
        for k in range(N_SLOTS):
            self.assertAlmostEqual(st.sides[k], float(self.grid.side[k]) * scale, delta=2.0)

    def test_empty_and_clutter_frames_give_empty_state(self):
        st = self.tracker.update(make_frame())
        self.assertEqual(st.count, 0)
        self.assertEqual(st.points, {})
        self.assertEqual(st.sides, {})
        self.assertIsNone(st.homography)

        # saturated colored clutter: never inside the lid mask
        rng = np.random.default_rng(7)
        clutter = make_frame()
        palette = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
                   (255, 0, 255), (255, 255, 0), (0, 128, 255), (255, 128, 0)]
        for _ in range(45):
            x = int(rng.integers(10, W - 80))
            y = int(rng.integers(10, H - 80))
            sd = int(rng.integers(14, 70))
            col = palette[int(rng.integers(len(palette)))]
            cv2.rectangle(clutter, (x, y), (x + sd, y + sd), col, -1)
        st = self.tracker.update(clutter)
        self.assertEqual(st.count, 0)
        self.assertEqual(st.points, {})
        self.assertEqual(st.sides, {})
        self.assertIsNone(st.homography)

        # after a tracked frame the overlay disappears on an empty frame ...
        self.assertEqual(self.tracker.update(nominal_frame(self.grid)).count, 24)
        st = self.tracker.update(make_frame())
        self.assertEqual(st.count, 0)
        self.assertEqual(st.points, {})
        self.assertIsNone(st.homography)
        # ... and re-acquires on the next nominal frame
        st = self.tracker.update(nominal_frame(self.grid))
        self.assertEqual(st.count, 24)
        self.assert_points_near(st, self.nominal_expected(), tol=1.5)

    def test_fewer_than_min_visible_hides_overlay(self):
        vis = [0, 1, 6]
        frame = frame_with(self.grid, self.grid.slots[vis], self.grid.side[vis])
        st = self.tracker.update(frame)
        self.assertEqual(st.count, 0)
        self.assertEqual(st.points, {})
        self.assertEqual(st.sides, {})
        self.assertIsNone(st.homography)

    def test_eight_visible_crates_returns_only_those_slots(self):
        vis = [0, 1, 6, 7, 12, 13, 18, 19]
        st = self.tracker.update(frame_with(self.grid, self.grid.slots[vis], self.grid.side[vis]))
        self.assertEqual(st.count, len(vis))
        self.assert_points_near(st, {k: tuple(self.grid.slots[k]) for k in vis}, tol=2.0)
        self.assertEqual(set(st.sides), set(vis))

        vis2 = [0, 1, 3, 7, 10, 14, 18, 23]
        frame2 = frame_with(self.grid, self.grid.slots[vis2], self.grid.side[vis2])
        st2 = self.tracker.update(frame2)
        self.assertEqual(st2.count, len(vis2))
        self.assert_points_near(st2, {k: tuple(self.grid.slots[k]) for k in vis2}, tol=2.0)
        self.assertEqual(set(st2.sides), set(vis2))
        self.assertEqual(set(st2.points), set(vis2))

        # from a full tracked frame, hiding all but 8 crates shows exactly 8
        self.assertEqual(self.tracker.update(nominal_frame(self.grid)).count, 24)
        st3 = self.tracker.update(frame2)
        self.assertEqual(st3.count, len(vis2))
        self.assertEqual(set(st3.points), set(vis2))
        self.assert_points_near(st3, {k: tuple(self.grid.slots[k]) for k in vis2}, tol=2.0)

        # only 3 visible crates: overlay disappears completely
        vis3 = [0, 7, 23]
        st4 = self.tracker.update(frame_with(self.grid, self.grid.slots[vis3], self.grid.side[vis3]))
        self.assertEqual(st4.count, 0)
        self.assertEqual(st4.points, {})
        self.assertEqual(st4.sides, {})
        self.assertIsNone(st4.homography)

    def test_saturated_blobs_and_grey_distractors_do_not_break_tracking(self):
        frame = make_frame()
        # saturated blobs between crates (rejected by the lid mask)
        cv2.rectangle(frame, (590, 228), (745, 262), (0, 0, 255), -1)
        cv2.circle(frame, (1000, 245), 26, (0, 255, 0), -1)
        cv2.rectangle(frame, (760, 520), (940, 600), (255, 0, 0), -1)
        cv2.rectangle(frame, (120, 560), (210, 640), (0, 255, 255), -1)
        # real crates on top
        draw_lids(frame, self.grid.slots, self.grid.side)
        # lid-colored off-grid distractors
        draw_lid(frame, 70, 700, 45)
        draw_lid(frame, 1380, 90, 30)
        draw_lid(frame, 1320, 700, 55)
        draw_lid(frame, 90, 250, 22)
        # huge grey background blob, thin grey bar and tiny grey speck
        cv2.rectangle(frame, (1220, 560), (1420, 780), LID_BGR, -1)
        cv2.rectangle(frame, (1000, 515), (1180, 527), LID_BGR, -1)
        cv2.rectangle(frame, (700, 720), (703, 723), LID_BGR, -1)
        st = self.tracker.update(frame)
        self.assertEqual(st.count, 24)
        self.assert_points_near(st, self.nominal_expected(), tol=2.0)
        self.assert_h_projects(st, self.grid.slots, tol=1.5)

    def test_grey_distractors_alone_do_not_invent_a_grid(self):
        frame = make_frame()
        for x, y, sd in [(70, 700, 45), (1380, 90, 30), (1320, 700, 55),
                         (90, 250, 22), (720, 40, 26), (720, 660, 40)]:
            draw_lid(frame, x, y, sd)
        st = self.tracker.update(frame)
        self.assertEqual(st.count, 0)
        self.assertEqual(st.points, {})
        self.assertEqual(st.sides, {})
        self.assertIsNone(st.homography)

    def test_warm_brown_pedestal_blobs_rejected_as_phantoms(self):
        for c in WARM_PEDESTAL_BGR:
            self.assert_old_mask_accepts(c)
            mean_s, s_lo_frac, pink_frac = self.color_stats(c)
            self.assertGreater(mean_s, _LID_S_MEAN_MAX, c)
            self.assertLess(s_lo_frac, _LID_S_LO_FRAC_MIN, c)
            self.assertLess(pink_frac, _LID_PINK_FRAC_MIN, c)

        frame = make_frame()
        for k in range(N_SLOTS):
            x, y = self.grid.slots[k]
            draw_lid(frame, float(x), float(y), float(self.grid.side[k]),
                     color=WARM_PEDESTAL_BGR[k % len(WARM_PEDESTAL_BGR)])
        st = CrateTracker(self.grid).update(frame)
        self.assertEqual(st.count, 0)
        self.assertEqual(st.points, {})
        self.assertEqual(st.sides, {})
        self.assertIsNone(st.homography)

        # A tracked frame switches to hidden (not stale overlay) on pedestals.
        self.assertEqual(self.tracker.update(nominal_frame(self.grid)).count, 24)
        st = self.tracker.update(frame)
        self.assertEqual(st.count, 0)
        self.assertEqual(st.points, {})
        self.assertEqual(st.sides, {})
        self.assertIsNone(st.homography)

    def test_parchment_ui_slabs_rejected(self):
        for c in PARCHMENT_BGR:
            self.assert_old_mask_accepts(c)
            mean_s, s_lo_frac, pink_frac = self.color_stats(c)
            self.assertGreater(mean_s, _LID_S_MEAN_MAX, c)
            self.assertLess(s_lo_frac, _LID_S_LO_FRAC_MIN, c)
            self.assertLess(pink_frac, _LID_PINK_FRAC_MIN, c)

        frame = make_frame()
        # Parchment slabs bright enough for old mask, shaped like lid blobs,
        # placed on grid slots so a gate leak would produce phantom crates.
        vis = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
        for i, k in enumerate(vis):
            x, y = self.grid.slots[k]
            draw_lid(frame, float(x), float(y), float(self.grid.side[k]),
                     color=PARCHMENT_BGR[i % len(PARCHMENT_BGR)])
        ui_slabs = [(70, 50, 90, 50), (1250, 60, 100, 45), (70, 700, 120, 45),
                    (1220, 700, 90, 55), (660, 20, 70, 35)]
        for i, (x, y, bw, bh) in enumerate(ui_slabs):
            cv2.rectangle(frame, (x, y), (x + bw, y + bh),
                          PARCHMENT_BGR[i % len(PARCHMENT_BGR)], -1)
        st = CrateTracker(self.grid).update(frame)
        self.assertEqual(st.count, 0)
        self.assertEqual(st.points, {})
        self.assertEqual(st.sides, {})
        self.assertIsNone(st.homography)

    def test_pinkish_grey_lid_tones_still_pass_appearance_gate(self):
        for c in REAL_LID_SHADES:
            self.assert_old_mask_accepts(c)
            mean_s, s_lo_frac, pink_frac = self.color_stats(c)
            self.assertLessEqual(mean_s, _LID_S_MEAN_MAX, c)
            self.assertGreaterEqual(s_lo_frac, _LID_S_LO_FRAC_MIN, c)
            self.assertGreaterEqual(pink_frac, _LID_PINK_FRAC_MIN, c)

        frame = make_frame()
        for k in range(N_SLOTS):
            x, y = self.grid.slots[k]
            draw_lid(frame, float(x), float(y), float(self.grid.side[k]),
                     color=REAL_LID_SHADES[k % len(REAL_LID_SHADES)])
        st = self.tracker.update(frame)
        self.assertEqual(st.count, 24)
        self.assert_points_near(st, self.nominal_expected(), tol=1.5)
        self.assert_h_projects(st, self.grid.slots, tol=1.0)
        self.assert_nominal_h(st)

    def test_mixed_frame_keeps_true_lids_and_ignores_distractors(self):
        vis = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
        hidden = [k for k in range(N_SLOTS) if k not in vis]
        frame = make_frame()
        for i, k in enumerate(vis):
            x, y = self.grid.slots[k]
            draw_lid(frame, float(x), float(y), float(self.grid.side[k]),
                     color=REAL_LID_SHADES[i % len(REAL_LID_SHADES)])
        # Warm pedestal-colored phantoms on the remaining (unlit) grid slots.
        for i, k in enumerate(hidden):
            x, y = self.grid.slots[k]
            draw_lid(frame, float(x), float(y), float(self.grid.side[k]),
                     color=WARM_PEDESTAL_BGR[i % len(WARM_PEDESTAL_BGR)])
        # Bright parchment UI slabs off the grid.
        for i, (x, y, bw, bh) in enumerate([(70, 50, 90, 50), (1250, 60, 100, 45),
                                            (70, 700, 120, 45), (1220, 700, 90, 55),
                                            (660, 20, 70, 35)]):
            cv2.rectangle(frame, (x, y), (x + bw, y + bh),
                          PARCHMENT_BGR[i % len(PARCHMENT_BGR)], -1)
        st = self.tracker.update(frame)
        self.assertEqual(st.count, len(vis))
        self.assertEqual(set(st.points), set(vis))
        self.assertEqual(set(st.sides), set(vis))
        self.assert_points_near(st, {k: tuple(self.grid.slots[k]) for k in vis}, tol=2.0)
        self.assert_h_projects(st, self.grid.slots, tol=2.0)

    def test_appearance_gate_rejects_remaining_failure_modes(self):
        vis = [0, 1, 6, 7, 12, 13, 18, 19]

        with self.subTest(case='low_sat_warm_fails_pink_gate_only'):
            c = LOW_SAT_WARM_BGR
            self.assert_old_mask_accepts(c)
            mean_s, s_lo_frac, pink_frac = self.color_stats(c)
            self.assertLessEqual(mean_s, _LID_S_MEAN_MAX)
            self.assertGreaterEqual(s_lo_frac, _LID_S_LO_FRAC_MIN)
            self.assertLess(pink_frac, _LID_PINK_FRAC_MIN)
            frame = make_frame()
            draw_lids(frame, self.grid.slots[vis], self.grid.side[vis], color=c)
            st = CrateTracker(self.grid).update(frame)
            self.assertEqual(st.count, 0)
            self.assertIsNone(st.homography)

        with self.subTest(case='saturated_pink_grey_fails_saturation_gates'):
            c = SATURATED_PINK_GREY_BGR
            self.assert_old_mask_accepts(c)
            mean_s, s_lo_frac, pink_frac = self.color_stats(c)
            self.assertGreater(mean_s, _LID_S_MEAN_MAX)
            self.assertLess(s_lo_frac, _LID_S_LO_FRAC_MIN)
            self.assertGreaterEqual(pink_frac, _LID_PINK_FRAC_MIN)
            frame = make_frame()
            draw_lids(frame, self.grid.slots[vis], self.grid.side[vis], color=c)
            st = CrateTracker(self.grid).update(frame)
            self.assertEqual(st.count, 0)
            self.assertIsNone(st.homography)

        with self.subTest(case='sparse_lid_colored_blobs_fail_fill_gate'):
            # Two top rows have small lids, so the sparse cross-arm blob keeps
            # a lid-compatible detected side while its fill ratio drops below 0.25.
            sparse_vis = [0, 2, 4, 6, 8, 10]
            frame = make_frame()
            for k in sparse_vis:
                x, y = self.grid.slots[k]
                draw_sparse_lid(frame, float(x), float(y), float(self.grid.side[k]))
            # Confirm the shape passes colour gates but is below the fill minimum.
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, (0, 0, LID_V_MIN + 1),
                               (179, LID_S_MAX - 1, LID_V_MAX - 1))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            self.assertEqual(n - 1, len(sparse_vis))
            for ci in range(1, n):
                bw, bh, area = stats[ci][2], stats[ci][3], stats[ci][4]
                self.assertLess(area / float(bw * bh), _LID_FILL_MIN)
            st = CrateTracker(self.grid).update(frame)
            self.assertEqual(st.count, 0)
            self.assertIsNone(st.homography)

    def test_saturated_occluders_remove_only_covered_crates(self):
        self.assertEqual(self.tracker.update(nominal_frame(self.grid)).count, 24)
        frame = nominal_frame(self.grid)
        hidden = [2, 9, 15, 20]
        for k in hidden:
            x, y = self.grid.slots[k]
            cv2.rectangle(frame, (int(x - 45), int(y - 30)), (int(x + 45), int(y + 30)),
                          (0, 0, 255), -1)
        st = self.tracker.update(frame)
        visible = [k for k in range(N_SLOTS) if k not in hidden]
        self.assertEqual(st.count, N_SLOTS - len(hidden))
        self.assertEqual(set(st.points), set(visible))
        self.assertEqual(set(st.sides), set(visible))
        self.assert_points_near(st, {k: tuple(self.grid.slots[k]) for k in visible}, tol=2.0)

    def test_large_jump_recovery(self):
        self.assertEqual(self.tracker.update(nominal_frame(self.grid)).count, 24)
        for shift in [(200.0, 0.0), (130.0, 0.0), (-150.0, 40.0)]:
            with self.subTest(shift=shift):
                expected = self.grid.slots + np.array(shift)
                st = self.tracker.update(frame_with(self.grid, expected, self.grid.side))
                self.assertEqual(st.count, 24)
                self.assert_points_near(st, {k: tuple(expected[k]) for k in range(N_SLOTS)}, tol=2.5)
                self.assert_h_projects(st, expected, tol=2.5)
        # one big jump back to the nominal position
        st = self.tracker.update(nominal_frame(self.grid))
        self.assertEqual(st.count, 24)
        self.assert_points_near(st, self.nominal_expected(), tol=2.0)
        self.assert_nominal_h(st)

    def test_large_jump_recovery_from_fresh_tracker(self):
        expected = self.grid.slots + np.array([200.0, 0.0])
        st = CrateTracker(self.grid).update(frame_with(self.grid, expected, self.grid.side))
        self.assertEqual(st.count, 24)
        self.assert_points_near(st, {k: tuple(expected[k]) for k in range(N_SLOTS)}, tol=2.5)
        self.assert_h_projects(st, expected, tol=2.5)

    def test_small_pan_after_large_jump_follows_all_slots(self):
        # A strong nominal frame arms the steady-state fast path; the following
        # jump must reject the partial/sheared shortcut fit, recover all 24
        # crates, and keep tracking them on the next small pan frame.
        self.assertEqual(self.tracker.update(nominal_frame(self.grid)).count, 24)
        shift = np.array([200.0, 0.0])
        expected = self.grid.slots + shift
        st = self.tracker.update(frame_with(self.grid, expected, self.grid.side))
        self.assertEqual(st.count, 24)
        self.assert_points_near(st, {k: tuple(expected[k]) for k in range(N_SLOTS)}, tol=2.5)
        expected2 = expected + np.array([5.0, -3.0])
        st2 = self.tracker.update(frame_with(self.grid, expected2, self.grid.side))
        self.assertEqual(st2.count, 24)
        self.assert_points_near(st2, {k: tuple(expected2[k]) for k in range(N_SLOTS)}, tol=2.5)
        self.assert_h_projects(st2, expected2, tol=2.5)

    def test_partial_view_jump_keeps_correct_slots(self):
        # 8 crates in two adjacent columns: a one-column periodic lock would
        # accept the same number of blobs, but with wrong slot indices.
        vis = [1, 2, 7, 8, 13, 14, 19, 20]
        fresh = CrateTracker(self.grid)
        st_nom = fresh.update(frame_with(self.grid, self.grid.slots[vis], self.grid.side[vis]))
        self.assertEqual(st_nom.count, 8)
        self.assert_points_near(st_nom, {k: tuple(self.grid.slots[k]) for k in vis}, tol=2.0)

        shift = np.array([200.0, 0.0])
        expected = self.grid.slots + shift
        frame = frame_with(self.grid, expected[vis], self.grid.side[vis])
        st = fresh.update(frame)
        self.assertEqual(st.count, 8)
        self.assert_points_near(st, {k: tuple(expected[k]) for k in vis}, tol=2.5)
        self.assert_h_projects(st, expected, tol=2.5)

        st2 = CrateTracker(self.grid).update(frame)
        self.assertEqual(st2.count, 8)
        self.assert_points_near(st2, {k: tuple(expected[k]) for k in vis}, tol=2.5)

    def test_abrupt_combined_scale_rotation_shift_recovery(self):
        # One-frame camera jump: scale 0.8, rotation 7 degrees, vertical shift.
        # Neither the previous homography nor pure translation explains it, so
        # the global similarity search must re-acquire all 24 crates.
        nominal = nominal_frame(self.grid)
        self.assertEqual(self.tracker.update(nominal).count, 24)
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), 7.0, 0.8)
        M[0, 2] += 0.0
        M[1, 2] += 15.0
        warped = cv2.warpAffine(nominal, M, (W, H), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=BG)
        expected = self.grid.slots @ M[:, :2].T + M[:, 2]
        st = self.tracker.update(warped)
        self.assertEqual(st.count, 24)
        self.assert_points_near(st, {k: tuple(expected[k]) for k in range(N_SLOTS)}, tol=2.5)
        self.assert_h_projects(st, expected, tol=2.5)

    def test_tracked_partial_view_combined_jump_keeps_slots(self):
        vis = [1, 2, 7, 8, 13, 14, 19, 20]
        st0 = self.tracker.update(
            frame_with(self.grid, self.grid.slots[vis], self.grid.side[vis]))
        self.assertEqual(st0.count, 8)
        scale, angle = 0.8, 7.0
        expected = similarity(self.grid.slots, scale, angle) + np.array([150.0, 0.0])
        frame = frame_with(self.grid, expected[vis], self.grid.side[vis] * scale,
                           angle_deg=angle)
        st = self.tracker.update(frame)
        self.assertEqual(st.count, 8)
        self.assert_points_near(st, {k: tuple(expected[k]) for k in vis}, tol=2.5)
        self.assert_h_projects(st, expected, tol=2.5)

    def test_state_snapshots_are_new_objects_and_reset_restores_nominal(self):
        nominal = nominal_frame(self.grid)
        s1 = self.tracker.update(nominal)
        self.assertEqual(s1.count, 24)
        shift = np.array([40.0, 18.0])
        expected = self.grid.slots + shift
        s2 = self.tracker.update(frame_with(self.grid, expected, self.grid.side))
        self.assertEqual(s2.count, 24)

        self.assertIsNot(s1, s2)
        self.assertIsNot(s1.points, s2.points)
        self.assertIsNot(s1.sides, s2.sides)
        self.assertIsNot(s1.homography, s2.homography)
        # the old snapshot still describes the first frame
        self.assert_points_near(s1, self.nominal_expected(), tol=1.5)
        self.assert_nominal_h(s1)
        # the new snapshot describes the shifted frame
        self.assert_points_near(s2, {k: tuple(expected[k]) for k in range(N_SLOTS)}, tol=2.5)

        self.tracker.reset()
        st = self.tracker.state
        self.assertEqual(st.count, 0)
        self.assertEqual(st.points, {})
        self.assertEqual(st.sides, {})
        self.assertIsNone(st.homography)
        self.assertIsNot(st, s2)

        # after reset predictions start from the nominal grid again
        s3 = self.tracker.update(nominal)
        self.assertEqual(s3.count, 24)
        self.assert_points_near(s3, self.nominal_expected(), tol=1.5)
        self.assert_nominal_h(s3)

        # every update returns its own snapshot, including empty ones
        e1 = self.tracker.update(make_frame())
        e2 = self.tracker.update(make_frame())
        self.assertIsNot(e1, e2)
        self.assertIsNot(e1.points, e2.points)
        self.assertEqual(e1.count, 0)
        self.assertEqual(e1.points, {})
        self.assertEqual(e2.count, 0)
        self.assertEqual(e2.points, {})

    def test_resized_frame_scales_reference_grid(self):
        fw, fh = 1280, 720
        frame = make_frame(fh, fw)
        centers = self.grid.slots * np.array([fw / self.grid.w, fh / self.grid.h])
        sides = self.grid.side * (fw / float(self.grid.w))
        draw_lids(frame, centers, sides)
        st = self.tracker.update(frame)
        self.assertEqual(st.count, 24)
        self.assert_points_near(st, {k: tuple(centers[k]) for k in range(N_SLOTS)}, tol=2.0)
        self.assertIsNotNone(st.homography)
        err = np.linalg.norm(project(st.homography, self.grid.slots) - centers, axis=1)
        self.assertLessEqual(float(err.max()), 2.5)
        self.assertAlmostEqual(float(st.sides[0]), float(self.grid.side[0]) * fw / self.grid.w,
                               delta=1.6)

    def test_tiny_zero_size_and_invalid_frames_do_not_crash(self):
        self.tracker.update(nominal_frame(self.grid))
        shapes = [(0, 0, 3), (0, W, 3), (H, 0, 3), (1, 1, 3), (2, 2, 3),
                  (3, 5, 3), (8, 8, 3), (2, 2), (10, 10, 4)]
        for shape in shapes:
            with self.subTest(shape=shape):
                st = self.tracker.update(np.zeros(shape, np.uint8))
                self.assertEqual(st.count, 0)
                self.assertEqual(st.points, {})
                self.assertEqual(st.sides, {})
                self.assertIsNone(st.homography)
        with self.subTest(shape='None'):
            st = self.tracker.update(None)
            self.assertEqual(st.count, 0)
            self.assertEqual(st.points, {})
            self.assertIsNone(st.homography)
        # still usable afterwards
        st = self.tracker.update(nominal_frame(self.grid))
        self.assertEqual(st.count, 24)
        self.assert_points_near(st, self.nominal_expected(), tol=1.5)


if __name__ == '__main__':
    unittest.main()
