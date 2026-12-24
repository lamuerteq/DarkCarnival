"""Announcement detection («НАЧАЛИ» / «BEGIN») without video or OCR dependencies."""
import unittest
from pathlib import Path

import cv2
import numpy as np

from darkcarnival import vision

FIX = Path(__file__).resolve().parent / 'fixtures'
ROI_X0, ROI_Y0, ROI_X1, ROI_Y1 = 600, 130, 845, 195
ROI_W, ROI_H = 245, 65
W, H = 1440, 810


def fixture(name):
    img = cv2.imread(str(FIX / name))
    if img is None:
        raise RuntimeError(f'missing fixture: {FIX / name}')
    if img.shape[:2] != (ROI_H, ROI_W):
        raise AssertionError(f'{name}: unexpected crop size {img.shape[:2]}')
    return img


def frame_with(crop, x=ROI_X0, y=ROI_Y0):
    frame = np.zeros((H, W, 3), np.uint8)
    frame[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
    return frame


class StartSignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ru = fixture('start_ru.png')        # «НАЧАЛИ» (RU UI)
        cls.en = fixture('start_en.png')        # «BEGIN»  (EN UI)
        cls.other = fixture('start_other.png')  # «ЗАПОМИНАЙТЕ...» banner, not a start

    def test_russian_announcement_detected(self):
        frame = frame_with(self.ru)
        self.assertGreater(vision.start_signal_score(frame), 0.85)
        self.assertIs(vision.start_signal(frame), True)

    def test_english_announcement_detected(self):
        frame = frame_with(self.en)
        self.assertGreater(vision.start_signal_score(frame), 0.85)
        self.assertIs(vision.start_signal(frame), True)

    def test_only_in_announcement_roi(self):
        # Same real crop outside the announcement area must not trigger.
        for crop in (self.en, self.ru):
            for x, y in ((ROI_X0, ROI_Y0 + ROI_H + 5),
                         (ROI_X0, 20),
                         (ROI_X0 - ROI_W - 5, ROI_Y0),
                         (ROI_X0 + ROI_W + 5, ROI_Y0),
                         (300, 400)):
                with self.subTest(shape=crop.shape, x=x, y=y):
                    frame = frame_with(crop, x, y)
                    self.assertFalse(vision.start_signal(frame))
                    self.assertLessEqual(vision.start_signal_score(frame), vision.START_SIGNAL_MIN)

    def test_other_banners_and_noise_rejected(self):
        # Real «ЗАПОМИНАЙТЕ...» banner is visually close but must stay below threshold.
        other = frame_with(self.other)
        self.assertLess(vision.start_signal_score(other), 0.60)
        self.assertIs(vision.start_signal(other), False)

        rng = np.random.default_rng(1234)
        noise = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
        flat = [np.zeros((H, W, 3), np.uint8),
                np.full((H, W, 3), 255, np.uint8),
                np.full((H, W, 3), 128, np.uint8),
                noise]
        for i, frame in enumerate(flat):
            with self.subTest(kind=i):
                self.assertIs(vision.start_signal(frame), False)

        # Synthetic white text in the ROI, but not the start word.
        text_frame = np.zeros((H, W, 3), np.uint8)
        cv2.putText(text_frame, 'READY', (int(600 * W / 1440) + 30, int(130 * H / 810) + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        self.assertIs(vision.start_signal(text_frame), False)

    def test_resized_720p_and_1080p(self):
        cases = ((self.ru, 'ru'), (self.en, 'en'))
        for crop, name in cases:
            native = frame_with(crop)
            for size, interp in (((1280, 720), cv2.INTER_AREA),
                                 ((1920, 1080), cv2.INTER_LINEAR)):
                with self.subTest(name=name, size=size):
                    scaled = cv2.resize(native, size, interpolation=interp)
                    self.assertGreater(vision.start_signal_score(scaled), vision.START_SIGNAL_MIN)
                    self.assertIs(vision.start_signal(scaled), True)
        # Negative banner stays negative after scaling too.
        other = frame_with(self.other)
        for size, interp in (((1280, 720), cv2.INTER_AREA),
                             ((1920, 1080), cv2.INTER_LINEAR)):
            scaled = cv2.resize(other, size, interpolation=interp)
            self.assertIs(vision.start_signal(scaled), False)

    def test_degenerate_frames_and_return_type(self):
        tiny = np.zeros((20, 20, 3), np.uint8)
        self.assertEqual(vision.start_signal_score(tiny), 0.0)
        self.assertIs(vision.start_signal(tiny), False)
        self.assertIs(type(vision.start_signal(frame_with(self.en))), bool)


if __name__ == '__main__':
    unittest.main()
