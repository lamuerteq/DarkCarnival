"""Синтетические препятствия и окклюдеры для кадров и видео.

Пример:
    python tools/augment.py --input in.mp4 --output out.mp4 --obstacles 3 \\
        --occlude-slots "0,5,12" --occluder-mode moving --from 2 --to 10 --seed 7

Использует только cv2/numpy; исходный кадр не изменяется.
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

N_SLOTS_DEFAULT = 24
DEFAULT_COLS = 8
DEFAULT_ROWS = 3

# BGR-палитра «эффектоподобных» цветов для препятствий и окклюдеров.
PALETTE = [
    (40, 40, 225),    # красный
    (225, 70, 40),    # синий
    (50, 200, 70),    # зелёный
    (30, 210, 235),   # жёлтый
    (210, 60, 210),   # пурпурный
    (235, 235, 235),  # белый
    (95, 95, 95),     # серый
    (25, 25, 25),     # тёмный
]


@dataclass
class AugmentParams:
    """Параметры синтетической аугментации кадра."""

    obstacles: int = 0
    occlude_slots: List[int] = field(default_factory=list)
    occlude_fraction: float = 0.0
    occluder_mode: str = "static"          # "static" | "moving"
    occluder_opacity: float = 0.92         # 0..1 (1.0 = полностью непрозрачный)
    noise: float = 0.0                     # сигма гауссова шума в единицах 0..255
    brightness: float = 0.0                # аддитивная добавка к яркости
    scale: float = 1.0                     # цифровой зум с сохранением размера кадра
    seed: int = 0
    from_s: float = 0.0                    # окно действия эффектов, сек
    to_s: Optional[float] = None


# ---------------------------------------------------------------------------
# Парсинг / выбор слотов сетки
# ---------------------------------------------------------------------------

def _parse_slot_token(tok: str, n_slots: int) -> List[int]:
    tok = tok.strip()
    if not tok:
        return []
    if "-" in tok[1:]:
        a, b = tok.split("-", 1)
        if a.strip().isdigit() and b.strip().isdigit():
            lo, hi = int(a), int(b)
            if lo > hi:
                lo, hi = hi, lo
            return [v for v in range(lo, hi + 1) if 0 <= v < n_slots]
    return [int(tok)]


def parse_occlude_slots(spec: Any, n_slots: int = N_SLOTS_DEFAULT, seed: int = 0) -> List[int]:
    """Разбирает ``--occlude-slots``.

    Поддерживает:
      * список индексов: ``"0,5,12"`` (также диапазоны ``"2-5"`` и пробелы);
      * долю слотов: ``"0.25"`` — случайные 25% слотов (детерминированно по seed);
      * ``"1.0"`` — все слоты; пустую строку — ничего.
    Индексы вне ``[0, n_slots)`` отбрасываются.
    """
    if spec is None:
        return []
    if isinstance(spec, (list, tuple, set, np.ndarray)):
        return sorted({int(v) for v in spec if 0 <= int(v) < n_slots})
    s = str(spec).strip()
    if not s:
        return []
    s = s.replace(";", ",")
    if "," in s or any(ch.isspace() for ch in s):
        out: List[int] = []
        for tok in s.replace(",", " ").split():
            out.extend(_parse_slot_token(tok, n_slots))
        return sorted({v for v in out if 0 <= v < n_slots})
    # Одиночный токен: диапазон ("2-5"), индекс ("5") или дробь ("0.25", "1.0").
    if "-" in s[1:] and "." not in s:
        return sorted({v for v in _parse_slot_token(s, n_slots) if 0 <= v < n_slots})
    if "." in s:
        frac = float(s)
        if not np.isfinite(frac) or frac <= 0.0:
            return []
        frac = min(1.0, frac)
        k = int(round(frac * n_slots))
        k = max(1, min(n_slots, k))
        rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 7919])
        return sorted(int(x) for x in rng.choice(n_slots, size=k, replace=False))
    v = int(s)
    return [v] if 0 <= v < n_slots else []


def _resolve_occluder_slots(p: AugmentParams, n_slots: int) -> List[int]:
    chosen = set()
    for item in (p.occlude_slots or []):
        try:
            idx = int(item)
        except (TypeError, ValueError):
            continue
        if 0 <= idx < n_slots:
            chosen.add(idx)
    frac = float(p.occlude_fraction or 0.0)
    if np.isfinite(frac) and frac > 0.0:
        frac = min(1.0, frac)
        k = int(round(frac * n_slots))
        k = max(1, min(n_slots, k))
        rng = np.random.default_rng([int(p.seed) & 0xFFFFFFFF, 7919])
        chosen.update(int(x) for x in rng.choice(n_slots, size=k, replace=False))
    return sorted(chosen)


def _slot_circles(grid: Any, w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
    """Возвращает центры слотов (N,2) и их радиусы (N,).

    ``grid`` может быть объектом с атрибутом ``.slots`` (например Grid проекта),
    массивом координат (N,2) или None — тогда используется простая сетка 8x3
    (24 слота) в центральной части кадра.
    """
    slots = None
    if grid is not None:
        raw = getattr(grid, "slots", None)
        if raw is None and isinstance(grid, (np.ndarray, list, tuple)):
            raw = grid
        if raw is not None:
            arr = np.asarray(raw, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] >= 2 and arr.shape[0] > 0:
                slots = arr[:, :2].astype(np.float32)
    if slots is None:
        xs = np.linspace(0.08 * w, 0.92 * w, DEFAULT_COLS)
        ys = np.linspace(0.32 * h, 0.84 * h, DEFAULT_ROWS)
        cx, cy = np.meshgrid(xs, ys)
        slots = np.stack([cx.ravel(), cy.ravel()], axis=1).astype(np.float32)
    n = len(slots)
    if n == 1:
        radii = np.array([max(4.0, 0.10 * min(w, h))], dtype=np.float32)
        return slots, radii
    d = np.linalg.norm(slots[:, None, :] - slots[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    nearest = d.min(axis=1)
    nearest = nearest[np.isfinite(nearest) & (nearest > 0)]
    spacing = float(np.median(nearest)) if nearest.size else 0.1 * min(w, h)
    radii = np.full(n, max(4.0, 0.42 * spacing), dtype=np.float32)
    return slots, radii


# ---------------------------------------------------------------------------
# Отрисовка
# ---------------------------------------------------------------------------

def _blend_mask(bgr: np.ndarray, mask: np.ndarray, color: Any, alpha: float) -> None:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    if alpha <= 0.0:
        return
    a = (mask.astype(np.float32) * (alpha / 255.0))[..., None]
    col = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
    bgr *= (1.0 - a)
    bgr += col * a


def _draw_obstacles(bgr: np.ndarray, count: int, rng: np.random.Generator, w: int, h: int) -> None:
    m = float(min(w, h))
    for _ in range(count):
        kind = int(rng.integers(0, 3))  # 0 эллипс, 1 прямоугольник, 2 многоугольник
        if rng.random() < 0.7:
            color = PALETTE[int(rng.integers(0, len(PALETTE)))]
        else:
            v = int(rng.integers(35, 225))
            color = (v, v, v)
        alpha = float(rng.uniform(0.70, 0.95))
        cx = float(rng.uniform(0.06, 0.94) * w)
        cy = float(rng.uniform(0.08, 0.92) * h)
        size = float(rng.uniform(0.055, 0.15) * m)
        aspect = float(rng.uniform(0.45, 0.95))
        angle = float(rng.uniform(0.0, 180.0))
        mask = np.zeros((h, w), np.uint8)
        if kind == 0:
            axes = (max(3, int(round(size))), max(3, int(round(size * aspect))))
            cv2.ellipse(mask, (int(round(cx)), int(round(cy))), axes, angle, 0, 360, 255, -1, cv2.LINE_AA)
        elif kind == 1:
            rad = np.deg2rad(angle)
            cs, sn = float(np.cos(rad)), float(np.sin(rad))
            hw, hh = size, size * aspect
            corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
            pts = np.array([[cx + x * cs - y * sn, cy + x * sn + y * cs] for x, y in corners], dtype=np.float32)
            cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 255, cv2.LINE_AA)
        else:
            n_vert = int(rng.integers(3, 7))
            base = np.sort(rng.uniform(0.0, 2.0 * np.pi, size=n_vert))
            rr = size * rng.uniform(0.65, 1.0, size=n_vert)
            pts = np.stack([cx + rr * np.cos(base), cy + rr * np.sin(base)], axis=1)
            cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 255, cv2.LINE_AA)
        _blend_mask(bgr, mask, color, alpha)


def _draw_occluders(bgr: np.ndarray, p: AugmentParams, slot_pts: np.ndarray, radii: np.ndarray,
                    selected: List[int], t: float, w: int, h: int) -> None:
    seed32 = int(p.seed) & 0xFFFFFFFF
    r = np.random.default_rng([seed32, 424242])
    opacity = float(np.clip(p.occluder_opacity, 0.0, 1.0))
    moving = p.occluder_mode == "moving"
    selected_set = set(selected)
    for idx in range(len(slot_pts)):
        rad = float(radii[idx])
        # Параметры генерируются для всех слотов, чтобы выбор подмножества
        # не сдвигал форму/цвет конкретного окклюдера.
        rx = rad * float(0.95 + 0.25 * r.random())
        ry = rad * float(0.75 + 0.35 * r.random())
        ang0 = float(180.0 * r.random())
        if r.random() < 0.65:
            color = PALETTE[int(r.integers(0, len(PALETTE)))]
        else:
            v = int(r.integers(25, 215))
            color = (v, v, v)
        amp_x = rad * float(1.0 + 0.7 * r.random())
        amp_y = rad * float(0.8 + 0.6 * r.random())
        wx = 2.0 * np.pi / float(1.4 + 1.2 * r.random())
        wy = 2.0 * np.pi / float(1.1 + 1.3 * r.random())
        phx = float(2.0 * np.pi * r.random())
        phy = float(2.0 * np.pi * r.random())
        pha = float(2.0 * np.pi * r.random())
        if idx not in selected_set:
            continue
        cx0, cy0 = float(slot_pts[idx][0]), float(slot_pts[idx][1])
        if moving:
            cx = cx0 + amp_x * np.sin(wx * t + phx)
            cy = cy0 + amp_y * np.sin(wy * t + phy)
            ang = ang0 + 20.0 * np.sin(0.7 * t + pha)
        else:
            cx, cy, ang = cx0, cy0, ang0
        cx = float(np.clip(cx, 0.0, w - 1.0))
        cy = float(np.clip(cy, 0.0, h - 1.0))
        mask = np.zeros((h, w), np.uint8)
        axes = (max(2, int(round(rx))), max(2, int(round(ry))))
        cv2.ellipse(mask, (int(round(cx)), int(round(cy))), axes, ang, 0, 360, 255, -1, cv2.LINE_AA)
        _blend_mask(bgr, mask, color, opacity)


def _apply_scale(bgr: np.ndarray, scale: float) -> np.ndarray:
    """Цифровой зум: масштабирует и центрирует/дополняет до исходного (h, w)."""
    h, w = bgr.shape[:2]
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    src = np.clip(np.rint(bgr), 0, 255).astype(np.uint8)
    interp = cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA
    resized = cv2.resize(src, (nw, nh), interpolation=interp)
    fill = np.clip(np.rint(src.reshape(-1, 3).mean(axis=0)), 0, 255).astype(np.uint8)
    canvas = np.empty((h, w, 3), np.uint8)
    canvas[:] = fill
    cw, ch = min(w, nw), min(h, nh)
    sx0 = max(0, (nw - w) // 2)
    sy0 = max(0, (nh - h) // 2)
    dx0 = max(0, (w - nw) // 2)
    dy0 = max(0, (h - nh) // 2)
    canvas[dy0:dy0 + ch, dx0:dx0 + cw] = resized[sy0:sy0 + ch, sx0:sx0 + cw]
    return canvas.astype(np.float32)


def _to_bgr_float(frame: np.ndarray) -> Tuple[np.ndarray, str]:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR).astype(np.float32), "gray"
    if frame.ndim != 3:
        raise ValueError(f"ожидается кадр HxW или HxWxC, получено {frame.shape}")
    ch = frame.shape[2]
    if ch == 1:
        return cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR).astype(np.float32), "gray1"
    if ch == 3:
        return frame.astype(np.float32), "bgr"
    if ch == 4:
        return frame[:, :, :3].astype(np.float32), "bgra"
    raise ValueError(f"неподдерживаемое число каналов кадра: {ch}")


def _restore_frame(out3: np.ndarray, frame: np.ndarray, mode: str) -> np.ndarray:
    clipped = np.clip(out3, 0.0, 255.0)
    if np.issubdtype(frame.dtype, np.integer):
        clipped = np.rint(clipped)
    res3 = clipped.astype(frame.dtype)
    if mode == "bgr":
        return res3
    if mode == "gray":
        u8 = np.clip(np.rint(clipped), 0, 255).astype(np.uint8)
        return cv2.cvtColor(u8, cv2.COLOR_BGR2GRAY).astype(frame.dtype)
    if mode == "gray1":
        u8 = np.clip(np.rint(clipped), 0, 255).astype(np.uint8)
        return cv2.cvtColor(u8, cv2.COLOR_BGR2GRAY).astype(frame.dtype)[:, :, None]
    if mode == "bgra":
        return np.concatenate([res3, frame[:, :, 3:4]], axis=2)
    return res3


def _is_active(p: AugmentParams, t: float) -> bool:
    t = float(t)
    if t < float(p.from_s) - 1e-9:
        return False
    if p.to_s is not None and t > float(p.to_s) + 1e-9:
        return False
    return True


# ---------------------------------------------------------------------------
# Публичный helper
# ---------------------------------------------------------------------------

def augment_frame(frame: np.ndarray, t: float, grid: Any = None,
                  params: Optional[AugmentParams] = None,
                  rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Добавляет синтетические препятствия/окклюдеры/шум к одному кадру.

    Args:
        frame: HxW (grayscale), HxWx1, HxWx3 (BGR) или HxWx4 (BGRA), обычно uint8.
        t: время кадра в секундах (для движения окклюдеров, шума и окна from/to).
        grid: объект с ``.slots`` (N,2), массив координат (N,2) или None —
              тогда используется простая сетка 8x3 (24 слота).
        params: AugmentParams; None — значения по умолчанию (без эффектов).
        rng: необязательный numpy Generator; при None случайность
             детерминирована ``params.seed`` и ``t``.

    Returns:
        Новый кадр той же формы и dtype, значения обрезаны в 0..255
        (для uint8 — округление до целых).
    """
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("frame должен быть непустым numpy-массивом")
    p = params if params is not None else AugmentParams()
    if p.occluder_mode not in ("static", "moving"):
        raise ValueError(f"occluder_mode должен быть 'static' или 'moving', получено {p.occluder_mode!r}")

    bgr, mode = _to_bgr_float(frame)
    h, w = bgr.shape[:2]

    try:
        scale = float(p.scale)
    except (TypeError, ValueError):
        scale = 1.0
    if np.isfinite(scale) and scale > 0.0 and abs(scale - 1.0) > 1e-6:
        bgr = _apply_scale(bgr, scale)

    if _is_active(p, t):
        seed32 = int(p.seed) & 0xFFFFFFFF
        if rng is not None:
            static_rng = rng
            frame_rng = rng
        else:
            static_rng = np.random.default_rng(seed32)
            time_key = int(round(float(t) * 1000.0)) & 0x7FFFFFFF
            frame_rng = np.random.default_rng([seed32, time_key])

        obstacles = max(0, int(p.obstacles or 0))
        if obstacles > 0:
            _draw_obstacles(bgr, obstacles, static_rng, w, h)

        # Слоты нужны и для явных индексов, и для доли; при grid=None это 24 слота.
        frac = float(p.occlude_fraction or 0.0)
        has_slots = bool(p.occlude_slots) or (np.isfinite(frac) and frac > 0.0)
        if has_slots:
            slot_pts, radii = _slot_circles(grid, w, h)
            selected = _resolve_occluder_slots(p, len(slot_pts))
            if selected:
                _draw_occluders(bgr, p, slot_pts, radii, selected, float(t), w, h)

        try:
            brightness = float(p.brightness or 0.0)
        except (TypeError, ValueError):
            brightness = 0.0
        if np.isfinite(brightness) and brightness != 0.0:
            bgr += brightness

        try:
            noise = float(p.noise or 0.0)
        except (TypeError, ValueError):
            noise = 0.0
        if np.isfinite(noise) and noise > 0.0:
            bgr += frame_rng.normal(0.0, noise, size=bgr.shape).astype(np.float32)

    return _restore_frame(bgr, frame, mode)


# ---------------------------------------------------------------------------
# Видео и CLI
# ---------------------------------------------------------------------------

def _open_writer(output_path: str, fps: float, size: Tuple[int, int]) -> Tuple[cv2.VideoWriter, str]:
    """Открывает VideoWriter: mp4v, при неудаче — XVID с расширением .avi."""
    ext = os.path.splitext(output_path)[1].lower()
    base, _ = os.path.splitext(output_path)
    if ext == ".avi":
        attempts = [(output_path, "XVID"), (base + ".mp4", "mp4v")]
    else:
        attempts = [(output_path, "mp4v"), (base + ".avi", "XVID")]
    for path, codec in attempts:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(path, fourcc, float(fps), (int(size[0]), int(size[1])))
        if writer.isOpened():
            return writer, path
        writer.release()
    raise RuntimeError("не удалось открыть VideoWriter (mp4v/XVID): " + output_path)


def _to_uint8_frame(frame: np.ndarray) -> np.ndarray:
    if frame.dtype == np.uint8:
        return frame
    return np.clip(np.rint(frame), 0, 255).astype(np.uint8)


def augment_video(input_path: str, output_path: str, params: Optional[AugmentParams] = None,
                  start: float = 0.0, end: Optional[float] = None, fps: float = 0.0,
                  grid: Any = None) -> dict:
    """Аугментирует отрезок видео [start, end] и сохраняет результат.

    Returns:
        dict с ключами output (фактический путь), frames, fps, width, height.
    """
    p = params if params is not None else AugmentParams()
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"не удалось открыть видео: {input_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not np.isfinite(src_fps) or src_fps <= 0.0:
        src_fps = 0.0
    try:
        out_fps = float(fps)
    except (TypeError, ValueError):
        out_fps = 0.0
    if not np.isfinite(out_fps) or out_fps <= 0.0:
        out_fps = src_fps if src_fps > 0.0 else 30.0

    start = max(0.0, float(start or 0.0))
    if start > 0.0:
        if src_fps > 0.0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * src_fps)))
        else:
            cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)

    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    writer = None
    actual_out = output_path
    frames = 0
    width = height = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = start + frames / out_fps
            if end is not None and t >= float(end) - 1e-9:
                break
            out_frame = augment_frame(frame, t, grid=grid, params=p)
            u8 = _to_uint8_frame(out_frame)
            if writer is None:
                height, width = u8.shape[:2]
                writer, actual_out = _open_writer(output_path, out_fps, (width, height))
            writer.write(u8)
            frames += 1
    finally:
        if writer is not None:
            writer.release()
        cap.release()

    return {
        "output": actual_out,
        "frames": frames,
        "fps": out_fps,
        "width": width,
        "height": height,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Добавление синтетических препятствий/окклюдеров в видео для тестов распознавания."
    )
    parser.add_argument("--input", required=True, help="входное видео")
    parser.add_argument("--output", required=True, help="выходное видео (mp4; при сбое mp4v — .avi/XVID)")
    parser.add_argument("--obstacles", type=int, default=0, help="число синтетических препятствий (эллипсы/прямоугольники/многоугольники)")
    parser.add_argument("--occlude-slots", default="", help='слоты сетки: "0,5,12", диапазон "2-5" или доля "0.25"')
    parser.add_argument("--occlude-fraction", type=float, default=0.0, help="дополнительно перекрыть долю слотов (0..1)")
    parser.add_argument("--occluder-mode", choices=("static", "moving"), default="static", help="статичный или движущийся блоб")
    parser.add_argument("--opacity", type=float, default=0.92, help="непрозрачность окклюдеров 0..1 (по умолчанию 0.92)")
    parser.add_argument("--from", dest="from_s", type=float, default=0.0, help="начало окна действия эффектов, сек (по умолчанию 0)")
    parser.add_argument("--to", dest="to_s", type=float, default=None, help="конец окна действия эффектов, сек (по умолчанию до конца)")
    parser.add_argument("--noise", type=float, default=0.0, help="сигма гауссова шума (0..255)")
    parser.add_argument("--brightness", type=float, default=0.0, help="аддитивное изменение яркости (-255..255)")
    parser.add_argument("--scale", type=float, default=1.0, help="цифровой зум с сохранением размера кадра (например 1.15 или 0.9)")
    parser.add_argument("--fps", type=float, default=0.0, help="FPS выходного видео (0 — как в исходном, иначе 30)")
    parser.add_argument("--start", type=float, default=0.0, help="начало отрезка входного видео, сек")
    parser.add_argument("--end", type=float, default=None, help="конец отрезка входного видео, сек (не включая)")
    parser.add_argument("--seed", type=int, default=0, help="зерно генератора (детерминированность)")
    return parser


def params_from_args(args: argparse.Namespace) -> AugmentParams:
    seed = int(getattr(args, "seed", 0))
    slots = parse_occlude_slots(getattr(args, "occlude_slots", ""), N_SLOTS_DEFAULT, seed=seed)
    frac = float(getattr(args, "occlude_fraction", 0.0) or 0.0)
    if not np.isfinite(frac) or frac < 0.0:
        frac = 0.0
    return AugmentParams(
        obstacles=max(0, int(getattr(args, "obstacles", 0) or 0)),
        occlude_slots=slots,
        occlude_fraction=frac,
        occluder_mode=str(getattr(args, "occluder_mode", "static")),
        occluder_opacity=float(np.clip(float(getattr(args, "opacity", 0.92)), 0.0, 1.0)),
        noise=max(0.0, float(getattr(args, "noise", 0.0) or 0.0)),
        brightness=float(getattr(args, "brightness", 0.0) or 0.0),
        scale=float(getattr(args, "scale", 1.0) or 1.0),
        seed=seed,
        from_s=float(getattr(args, "from_s", 0.0) or 0.0),
        to_s=None if getattr(args, "to_s", None) is None else float(args.to_s),
    )


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    params = params_from_args(args)
    try:
        res = augment_video(args.input, args.output, params,
                            start=args.start, end=args.end, fps=args.fps)
    except Exception as exc:  # noqa: BLE001 — CLI должен вернуть код, а не traceback
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    if res["frames"] <= 0:
        print("Предупреждение: не обработано ни одного кадра (проверьте --start/--end и входной файл).", file=sys.stderr)
        return 1
    print(f"Готово: {res['frames']} кадров, {res['fps']:.2f} fps -> {res['output']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
