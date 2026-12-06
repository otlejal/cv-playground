#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CV Playground — интерактивная песочница компьютерного зрения.

Что умеет:
  * берёт видео с веб-камеры и показывает его в отдельном окне;
  * рисует контур лица, брови, нос, глаза с радужкой, губы;
  * считает «улыбку» по blendshape-модели MediaPipe;
  * находит руки (21 точка на каждую) и позу (туловище, руки, ноги);
  * всё это можно включать/выключать кнопками во втором окне.

Запуск:
  python cv_playground.py

Горячие клавиши:
  1 — лицо, 2 — глаза, 3 — улыбка, 4 — руки, 5 — поза,
  6 — сетка лица, 7 — зеркало, S — скриншот, Q / Esc — выход.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

try:
    from PIL import Image, ImageDraw, ImageFont

    PIL_OK = True
except Exception:  # Pillow не обязателен, просто будет некрасивый шрифт
    PIL_OK = False


# ---------------------------------------------------------------------------
# Пути и модели
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
SHOT_DIR = BASE_DIR / "screenshots"
CONFIG_PATH = BASE_DIR / "config.json"

MODELS = {
    "face": (
        "face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task",
    ),
    "hand": (
        "hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task",
    ),
    "pose": (
        "pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    ),
}

_PROGRESS: dict[str, str] = {}
_PROGRESS_LOCK = threading.Lock()


def _set_progress(key: str, text: str) -> None:
    with _PROGRESS_LOCK:
        _PROGRESS[key] = text


def _get_progress(key: str) -> str:
    with _PROGRESS_LOCK:
        return _PROGRESS.get(key, "")


def _download(url: str, dest: Path, key: str) -> None:
    """Скачивает модель с прогрессом в _PROGRESS."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "cv-playground/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if total:
                    _set_progress(key, f"{done * 100 // total}%")
                else:
                    _set_progress(key, f"{done // 1024} КБ")
        tmp.replace(dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def load_config() -> dict:
    """Читает config.json (если файла нет или он битый — пустой словарь)."""
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_config(data: dict) -> None:
    try:
        CONFIG_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    except OSError:
        pass


def _ascii_safe(path: Path) -> Path:
    """MediaPipe на Windows не любит не-ASCII пути (а у нас папка на кириллице).

    Поэтому модель при необходимости копируется в %LOCALAPPDATA%\\cv_playground.
    """
    try:
        str(path).encode("ascii")
        return path
    except UnicodeEncodeError:
        pass

    root = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir())
    cache = root / "cv_playground" / "models"
    cache.mkdir(parents=True, exist_ok=True)
    dst = cache / path.name
    if not dst.exists() or dst.stat().st_size != path.stat().st_size:
        shutil.copyfile(path, dst)
    return dst


def imwrite_unicode(path: Path | str, image: np.ndarray) -> bool:
    """cv2.imwrite на Windows не понимает кириллицу в пути (пишет молча в никуда),
    поэтому кодируем картинку в память и сохраняем обычным Python."""
    path = Path(path)
    suffix = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(suffix, image)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_bytes(buf.tobytes())
        return True
    except OSError:
        return False


def screen_size() -> tuple[int, int]:
    if os.name == "nt":
        try:
            import ctypes

            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
        except Exception:
            pass
    return 1920, 1080


def model_path(key: str) -> Path:
    """Возвращает локальный путь к .task-модели, скачивая её при первом запуске."""
    filename, url = MODELS[key]
    dest = MODEL_DIR / filename
    if not (dest.exists() and dest.stat().st_size > 100_000):
        _set_progress(key, "0%")
        _download(url, dest, key)
    _set_progress(key, "")
    return _ascii_safe(dest)


# ---------------------------------------------------------------------------
# Ленивая загрузка моделей (чтобы окно не замирало при старте)
# ---------------------------------------------------------------------------


def create_face_landmarker():
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path("face"))),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,  # из них берём «улыбку»
    )
    return vision.FaceLandmarker.create_from_options(options)


def create_hand_landmarker():
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path("hand"))),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def create_pose_landmarker():
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path("pose"))),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


class LazyTask:
    """Загружает модель в фоне: UI продолжает рисоваться и не зависает."""

    def __init__(self, key: str, title: str, factory):
        self.key = key
        self.title = title
        self._factory = factory
        self._task = None
        self._state = "idle"  # idle -> loading -> ready | error
        self._error = ""
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        return self._state

    @property
    def task(self):
        return self._task

    @property
    def error(self) -> str:
        return self._error

    def start(self) -> None:
        with self._lock:
            if self._state != "idle":
                return
            self._state = "loading"
        threading.Thread(target=self._run, name=f"load-{self.key}", daemon=True).start()

    def _run(self) -> None:
        try:
            task = self._factory()
        except Exception as exc:  # сеть/WinError и т.п. — покажем на экране
            with self._lock:
                self._state = "error"
                self._error = f"{type(exc).__name__}: {exc}"
            return
        with self._lock:
            self._task = task
            self._state = "ready"


# ---------------------------------------------------------------------------
# Связи между точками (лицо / руки / поза)
# ---------------------------------------------------------------------------

_FC = vision.FaceLandmarksConnections
_HC = vision.HandLandmarksConnections
_PC = vision.PoseLandmarksConnections


def _segments(connections) -> list[tuple[int, int]]:
    return [(c.start, c.end) for c in connections]


FACE_TESSELATION = _segments(_FC.FACE_LANDMARKS_TESSELATION)
FACE_OVAL = _segments(_FC.FACE_LANDMARKS_FACE_OVAL)
FACE_LEFT_EYE = _segments(_FC.FACE_LANDMARKS_LEFT_EYE)
FACE_RIGHT_EYE = _segments(_FC.FACE_LANDMARKS_RIGHT_EYE)
FACE_LEFT_IRIS = _segments(_FC.FACE_LANDMARKS_LEFT_IRIS)
FACE_RIGHT_IRIS = _segments(_FC.FACE_LANDMARKS_RIGHT_IRIS)
FACE_LEFT_BROW = _segments(_FC.FACE_LANDMARKS_LEFT_EYEBROW)
FACE_RIGHT_BROW = _segments(_FC.FACE_LANDMARKS_RIGHT_EYEBROW)
FACE_LIPS = _segments(_FC.FACE_LANDMARKS_LIPS)

HAND_CONNECTIONS = _segments(getattr(_HC, "HAND_CONNECTIONS", _HC.HAND_PALM_CONNECTIONS))
POSE_CONNECTIONS = _segments(_PC.POSE_LANDMARKS)

# нос: переносица + крылья носа
NOSE_SEGMENTS = [
    (168, 6), (6, 197), (197, 195), (195, 5), (5, 4), (4, 1), (1, 2),
    (2, 94), (94, 98), (98, 97), (97, 2), (2, 326), (326, 327),
]

# цвета в BGR (как у OpenCV)
FACE_COLOR = (0, 200, 255)
EYE_COLOR = (255, 200, 0)
LIP_COLOR = (70, 70, 255)
HAND_COLOR = (90, 230, 120)
POSE_COLOR = (255, 150, 90)
MESH_COLOR = (145, 145, 145)

CAM_WIN = "CV Playground - Camera"
CTRL_WIN = "CV Playground - Controls"


# ---------------------------------------------------------------------------
# Текст с кириллицей (OpenCV putText её не умеет, поэтому рисуем через Pillow)
# ---------------------------------------------------------------------------

_FONT_REGULAR = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_FONT_BOLD = [
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


@lru_cache(maxsize=64)
def load_font(size: int, bold: bool = False):
    if not PIL_OK:
        return None
    for candidate in _FONT_BOLD if bold else _FONT_REGULAR:
        if os.path.exists(candidate):
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _alpha_blit(frame: np.ndarray, rgba: np.ndarray, org: tuple[int, int]) -> None:
    """Накладывает RGBA-картинку на кадр BGR в точке org (левый верхний угол)."""
    x, y = int(org[0]), int(org[1])
    h, w = frame.shape[:2]
    hh, ww = rgba.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + ww), min(h, y + hh)
    if x1 <= x0 or y1 <= y0:
        return
    sub = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = sub[..., 3:4].astype(np.float32) / 255.0
    rgb = sub[..., :3].astype(np.float32)
    bgr = rgb[..., ::-1]
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (bgr * alpha + roi * (1.0 - alpha)).astype(np.uint8)


def put_label(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    size: int = 15,
    color: tuple[int, int, int] = (240, 242, 246),
    bg: tuple[int, int, int] | None = (14, 16, 20),
    bg_alpha: int = 185,
    pad: tuple[int, int] = (8, 4),
) -> None:
    """Текст с подложкой. color/bg — в BGR."""
    if not text:
        return
    if not PIL_OK:
        cv2.putText(
            frame, text, (org[0], org[1] + size + 2),
            cv2.FONT_HERSHEY_SIMPLEX, size / 30.0, color, 1, cv2.LINE_AA,
        )
        return

    font = load_font(size)
    bbox = font.getbbox(text)  # (left, top, right, bottom)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    w, h = tw + pad[0] * 2, max(th, size) + pad[1] * 2
    if w <= 0 or h <= 0:
        return

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    if bg is not None:
        draw.rounded_rectangle(
            (0, 0, w - 1, h - 1), radius=min(8, h // 2),
            fill=(bg[2], bg[1], bg[0], bg_alpha),
        )
    draw.text(
        (pad[0] - bbox[0], pad[1] - bbox[1]), text, font=font,
        fill=(color[2], color[1], color[0], 255),
    )
    _alpha_blit(frame, np.asarray(img), org)


# ---------------------------------------------------------------------------
# Рисование скелетов
# ---------------------------------------------------------------------------


def to_px(landmarks, shape) -> list[tuple[int, int]]:
    h, w = shape[:2]
    return [(int(round(p.x * w)), int(round(p.y * h))) for p in landmarks]


def draw_segments(frame, pts, segments, color, thickness: int = 1) -> None:
    n = len(pts)
    for a, b in segments:
        if a < n and b < n:
            cv2.line(frame, pts[a], pts[b], color, thickness, cv2.LINE_AA)


def draw_dots(frame, pts, color, radius: int = 2, visibility=None, thr: float = 0.4) -> None:
    for i, (x, y) in enumerate(pts):
        if visibility is not None and visibility[i] < thr:
            continue
        cv2.circle(frame, (x, y), radius, color, -1, cv2.LINE_AA)


def _line_scale(frame) -> float:
    """Толщина линий должна выглядеть одинаково и на 640, и на 1920 px."""
    return max(0.8, min(2.0, frame.shape[1] / 900.0))


def draw_face(frame, landmarks, show: dict, smile: float | None) -> None:
    pts = to_px(landmarks, frame.shape)
    k = _line_scale(frame)
    thin = max(1, int(round(k)))
    thick = max(2, int(round(2 * k)))
    iris_dot = max(2, int(round(2 * k)))

    if show["mesh"]:
        draw_segments(frame, pts, FACE_TESSELATION, MESH_COLOR, thin)

    if show["face"]:
        draw_segments(frame, pts, FACE_OVAL, FACE_COLOR, thick)
        draw_segments(frame, pts, FACE_LEFT_BROW, FACE_COLOR, thick)
        draw_segments(frame, pts, FACE_RIGHT_BROW, FACE_COLOR, thick)
        draw_segments(frame, pts, NOSE_SEGMENTS, FACE_COLOR, thin)

    if show["eyes"]:
        draw_segments(frame, pts, FACE_LEFT_EYE, EYE_COLOR, thick)
        draw_segments(frame, pts, FACE_RIGHT_EYE, EYE_COLOR, thick)
        draw_segments(frame, pts, FACE_LEFT_IRIS, EYE_COLOR, thin)
        draw_segments(frame, pts, FACE_RIGHT_IRIS, EYE_COLOR, thin)
        for idx in (468, 473):  # центры радужек
            if idx < len(pts):
                cv2.circle(frame, pts[idx], iris_dot, EYE_COLOR, -1, cv2.LINE_AA)

    if show["mouth"]:
        draw_segments(frame, pts, FACE_LIPS, LIP_COLOR, thick)
        if smile is not None:
            _draw_smile_bar(frame, smile)


def _draw_smile_bar(frame, value: float) -> None:
    value = max(0.0, min(1.0, value))
    h, w = frame.shape[:2]
    bar_w, bar_h = 200, 10
    x, y = 24, h - 42
    cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (55, 58, 64), -1, cv2.LINE_AA)
    if value > 0.02:
        color = LIP_COLOR if value >= 0.35 else (160, 160, 170)
        cv2.rectangle(frame, (x, y), (x + int(bar_w * value), y + bar_h), color, -1, cv2.LINE_AA)
    put_label(frame, f"Улыбка {value * 100:3.0f}%", (x, y - 30), size=15,
              color=(210, 215, 225) if value < 0.35 else (120, 120, 255))


def draw_pose(frame, landmarks) -> None:
    pts = to_px(landmarks, frame.shape)
    k = _line_scale(frame)
    thickness = max(2, int(round(3 * k)))
    dot = max(2, int(round(4 * k)))
    vis = [float(getattr(p, "visibility", 1.0) or 1.0) for p in landmarks]
    for a, b in POSE_CONNECTIONS:
        if a < len(pts) and b < len(pts) and vis[a] >= 0.4 and vis[b] >= 0.4:
            cv2.line(frame, pts[a], pts[b], POSE_COLOR, thickness, cv2.LINE_AA)
    draw_dots(frame, pts, (255, 255, 255), dot, vis)


def draw_hand(frame, landmarks) -> None:
    pts = to_px(landmarks, frame.shape)
    k = _line_scale(frame)
    thickness = max(1, int(round(2 * k)))
    dot = max(2, int(round(3 * k)))
    fingertip = max(3, int(round(5 * k)))
    draw_segments(frame, pts, HAND_CONNECTIONS, HAND_COLOR, thickness)
    draw_dots(frame, pts, (235, 255, 240), dot)
    # кончики пальцев чуть крупнее
    for idx in (4, 8, 12, 16, 20):
        if idx < len(pts):
            cv2.circle(frame, pts[idx], fingertip, HAND_COLOR, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Панель управления (второе окно)
# ---------------------------------------------------------------------------

PANEL_W = 380
ROW_H = 34
MODE_H = 30
MODE_GAP = 6
GAP = 7
PAD = 18

RGB_BG = (22, 24, 29)
RGB_BTN = (36, 39, 46)
RGB_BORDER = (58, 62, 72)
CAM_ACCENT = (110, 160, 255)

ROWS = [
    ("face", "1", "Лицо", (255, 190, 70)),
    ("eyes", "2", "Глаза", (70, 200, 255)),
    ("mouth", "3", "Улыбка и губы", (255, 96, 96)),
    ("hands", "4", "Руки", (80, 220, 140)),
    ("pose", "5", "Поза: тело и ноги", (100, 150, 255)),
    ("mesh", "6", "Сетка лица", (170, 170, 180)),
    ("mirror", "7", "Зеркало", (200, 130, 255)),
]

# (подпись, ширина, высота, fps); 0×0 = нативный режим камеры
CAMERA_MODES = [
    ("Нативное 640×480", 0, 0, 30),
    ("1280×720", 1280, 720, 30),
    ("1920×1080", 1920, 1080, 30),
    ("1920×1080 @ 60", 1920, 1080, 60),
    ("2592×1520 (макс.)", 2592, 1520, 30),
]


def _mix(c1, c2, t: float):
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))


class ControlPanel:
    def __init__(self, state: dict[str, bool], modes, mode_index: int = 0):
        self.state = state
        self.modes = modes
        self.mode_index = mode_index
        self._img: np.ndarray | None = None
        self._dirty = True
        self.rects: list[tuple[str, tuple[int, int, int, int]]] = []
        self.height = (
            PAD + 30 + 26
            + len(ROWS) * (ROW_H + GAP) - GAP
            + 12 + 1 + 14 + 20
            + len(modes) * (MODE_H + MODE_GAP) - MODE_GAP
            + 40
        )

    def set_mode(self, index: int) -> None:
        if index != self.mode_index:
            self.mode_index = index
            self._dirty = True

    def invalidate(self) -> None:
        self._dirty = True

    def render(self) -> np.ndarray:
        if not self._dirty and self._img is not None:
            return self._img

        h = self.height
        img = Image.new("RGB", (PANEL_W, h), RGB_BG)
        d = ImageDraw.Draw(img)

        d.text((PAD, PAD - 2), "CV Playground", font=load_font(23, bold=True), fill=(240, 242, 246))
        d.text((PAD, PAD + 30), "клик по строке или клавиши 1–7",
               font=load_font(13), fill=(140, 146, 156))

        y = PAD + 30 + 26
        self.rects = []
        f_label = load_font(16)
        f_status = load_font(13)

        for key, hotkey, label, accent in ROWS:
            on = bool(self.state[key])
            rect = (PAD, y, PANEL_W - PAD, y + ROW_H)
            fill = _mix(RGB_BTN, accent, 0.16) if on else RGB_BTN
            d.rounded_rectangle(rect, radius=9, fill=fill,
                                outline=accent if on else RGB_BORDER, width=1)
            d.rounded_rectangle((rect[0] + 6, y + 8, rect[0] + 10, y + ROW_H - 8),
                                radius=2, fill=accent if on else _mix(RGB_BTN, accent, 0.4))
            d.text((rect[0] + 22, y + (ROW_H - 16) // 2 - 1), f"{hotkey}  {label}",
                   font=f_label, fill=(236, 238, 242) if on else (168, 174, 184))

            status = "вкл" if on else "выкл"
            tw = d.textlength(status, font=f_status)
            d.text((rect[2] - 14 - tw, y + (ROW_H - 13) // 2), status,
                   font=f_status, fill=accent if on else (110, 116, 126))

            self.rects.append((key, rect))
            y += ROW_H + GAP

        # --- камера ---
        y += 2
        d.line([(PAD, y), (PANEL_W - PAD, y)], fill=(50, 54, 63), width=1)
        y += 12
        d.text((PAD, y), "Камера", font=load_font(13, bold=True), fill=(140, 146, 156))
        y += 20

        f_mode = load_font(14)
        for i, (label, _w, _h, _fps) in enumerate(self.modes):
            on = i == self.mode_index
            rect = (PAD, y, PANEL_W - PAD, y + MODE_H)
            fill = _mix(RGB_BTN, CAM_ACCENT, 0.18) if on else RGB_BTN
            d.rounded_rectangle(rect, radius=8, fill=fill,
                                outline=CAM_ACCENT if on else RGB_BORDER, width=1)
            d.text((rect[0] + 22, y + (MODE_H - 14) // 2 - 1), label,
                   font=f_mode, fill=(236, 238, 242) if on else (168, 174, 184))
            if on:
                cy = y + MODE_H // 2
                d.ellipse((rect[2] - 26, cy - 4, rect[2] - 18, cy + 4), fill=CAM_ACCENT)
            self.rects.append((f"mode:{i}", rect))
            y += MODE_H + MODE_GAP

        d.text((PAD, h - 30), "S — скриншот   Q — выход   [ ] — режим",
               font=load_font(13), fill=(120, 126, 136))

        self._img = np.asarray(img)[:, :, ::-1].copy()
        self._dirty = False
        return self._img

    def hit(self, x: int, y: int) -> str | None:
        for key, (x0, y0, x1, y1) in self.rects:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return key
        return None


# ---------------------------------------------------------------------------
# Приложение
# ---------------------------------------------------------------------------

FEATURE_TASK = {
    "face": "face",
    "eyes": "face",
    "mouth": "face",
    "mesh": "face",
    "hands": "hand",
    "pose": "pose",
}


class CameraOpener:
    """Открывает камеру в фоне, чтобы окно не висело 6–25 секунд.

    В фоновом потоке обязательна COM-инициализация: без неё MSMF молча
    не открывает устройство.
    """

    def __init__(self, opener):
        self._opener = opener
        self._done = threading.Event()
        self._cap = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._done.clear()
        self._cap = None
        self._thread = threading.Thread(target=self._run, name="camera-open", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        if os.name == "nt":
            try:
                ctypes.windll.ole32.CoInitializeEx(None, 2)
            except Exception:
                pass
        try:
            cap = self._opener()
        except Exception:
            cap = None
        self._cap = cap
        self._done.set()

    def poll(self):
        if self._done.is_set():
            return True, self._cap
        return False, None


class App:
    def __init__(self, args: argparse.Namespace):
        args.width = args.width or 0
        args.height = args.height or 0
        args.fps = args.fps or 30
        if args.camera is None:
            args.camera = 0
        self.args = args
        self.state = {
            "face": True,
            "eyes": True,
            "mouth": True,
            "hands": True,
            "pose": True,
            "mesh": False,
            "mirror": not args.no_mirror,
        }
        self.tasks = {
            "face": LazyTask("face", "лицо", create_face_landmarker),
            "hand": LazyTask("hand", "руки", create_hand_landmarker),
            "pose": LazyTask("pose", "поза", create_pose_landmarker),
        }

        self.mode_index = -1
        for i, (_label, w, h, fps) in enumerate(CAMERA_MODES):
            if (w, h, fps) == (args.width, args.height, args.fps):
                self.mode_index = i
                break
        self.panel = ControlPanel(self.state, CAMERA_MODES, self.mode_index)
        self._pending_mode: int | None = None
        self._switching = False

        # три нейросети считаются параллельно в отдельных потоках:
        # 32 мс последовательно -> ~17 мс в параллели
        self._pool = None if args.serial else ThreadPoolExecutor(
            max_workers=3, thread_name_prefix="cv-infer"
        )
        self._ts = {"face": 0, "hand": 0, "pose": 0}

        sw, sh = screen_size()
        self._screen = (sw, sh)
        self._max_view_w = max(480, min(1280, sw - PANEL_W - 100))
        self._arranged = False

        self._t0 = time.perf_counter()
        self._fps = 0.0
        self._last_frame_t = time.perf_counter()
        self._toast = ""
        self._toast_until = 0.0

    # ---------- служебное ----------

    def _next_ts(self, key: str) -> int:
        """Монотонный таймстамп для конкретной модели (у каждой свой счётчик)."""
        self._ts[key] = max(self._ts[key] + 1, int((time.perf_counter() - self._t0) * 1000))
        return self._ts[key]

    def _toast_msg(self, text: str, seconds: float = 2.0) -> None:
        self._toast = text
        self._toast_until = time.perf_counter() + seconds

    def _open_camera(self):
        # MSMF первым: на Windows DirectShow нередко отдаёт 15-20 к/с вместо 30
        if self.args.backend == "msmf":
            backends = [cv2.CAP_MSMF]
        elif self.args.backend == "dshow":
            backends = [cv2.CAP_DSHOW]
        else:
            backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(self.args.camera, backend)
            if not cap.isOpened():
                cap.release()
                continue
            # На MSMF каждый cap.set() перезапускает поток и стоит ~6 секунд,
            # поэтому по умолчанию берём нативное разрешение камеры без настроек.
            if self.args.width and self.args.height:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.height)
                cap.set(cv2.CAP_PROP_FPS, self.args.fps)
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            ok, _ = cap.read()
            if not ok:
                cap.release()
                continue
            return cap
        return None

    def _mp_image(self, frame):
        img = frame
        if self.args.infer_width and frame.shape[1] > self.args.infer_width:
            scale = self.args.infer_width / frame.shape[1]
            img = cv2.resize(
                frame,
                (self.args.infer_width, max(1, int(round(frame.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    def _fit(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if w <= self._max_view_w:
            return frame
        scale = self._max_view_w / w
        return cv2.resize(frame, (self._max_view_w, int(round(h * scale))), interpolation=cv2.INTER_AREA)

    def _arrange_windows(self, view_w: int) -> None:
        """Ставит панель справа от камеры (один раз, чтобы не дёргать окна)."""
        if self._arranged:
            return
        sw, _ = self._screen
        cam_x, cam_y = 24, 60
        ctrl_x = min(cam_x + view_w + 14, max(0, sw - PANEL_W - 14))
        try:
            cv2.moveWindow(CAM_WIN, cam_x, cam_y)
            cv2.moveWindow(CTRL_WIN, ctrl_x, cam_y)
            self._arranged = True
        except cv2.error:
            self._arranged = True

    # ---------- ввод ----------

    def _toggle(self, key: str) -> None:
        if key not in self.state:
            return
        self.state[key] = not self.state[key]
        self.panel.invalidate()

    def _on_mouse(self, event, x, y, flags, param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        action = self.panel.hit(x, y)
        if not action:
            return
        if action.startswith("mode:"):
            if self._switching:
                return
            index = int(action.split(":", 1)[1])
            if index != self.mode_index:
                self._pending_mode = index
        else:
            self._toggle(action)

    def _poll_key(self) -> int:
        """pollKey не спит, в отличие от waitKey(1) (~15.6 мс на Windows)."""
        if hasattr(cv2, "pollKey"):
            return cv2.pollKey() & 0xFF
        return cv2.waitKey(1) & 0xFF

    def _on_key(self, key: int) -> bool:
        """Возвращает False, если пора выходить."""
        if key in (27, ord("q"), ord("Q")):
            return False
        if key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5"), ord("6"), ord("7")):
            self._toggle(ROWS[key - ord("1")][0])
        elif key in (ord("s"), ord("S"), ord("ы"), ord("Ы")):
            self._screenshot()
        elif key in (ord("["), ord("х"), ord("Х")):
            self._pending_mode = (self.mode_index - 1) % len(CAMERA_MODES)
        elif key in (ord("]"), ord("ъ"), ord("Ъ")):
            self._pending_mode = (self.mode_index + 1) % len(CAMERA_MODES)
        return True

    # ---------- камера ----------

    def _apply_mode(self, index: int) -> None:
        _label, width, height, fps = CAMERA_MODES[index]
        self.args.width, self.args.height, self.args.fps = width, height, fps

    def _show_splash(self, title: str = "Открываю камеру…", note: str | None = None,
                     phase: int = 0) -> None:
        try:
            cv2.imshow(CAM_WIN, self._splash(title, note, phase))
        except cv2.error:
            pass

    def _await_camera(self, opener: "CameraOpener", title: str, note: str | None,
                      timeout: float):
        """Крутит заставку, пока камера открывается в фоне: (cap, quit_flag)."""
        deadline = time.perf_counter() + timeout
        phase = 0
        self._switching = True
        try:
            while True:
                done, cap = opener.poll()
                if done:
                    return cap, False
                if time.perf_counter() > deadline:
                    return None, False
                self._show_splash(title, note, phase)
                try:
                    cv2.imshow(CTRL_WIN, self.panel.render())
                except cv2.error:
                    pass
                key = self._poll_key()
                if key in (27, ord("q"), ord("Q"), ord("й"), ord("Й")):
                    return None, True
                if not self._windows_alive():
                    return None, True
                phase += 1
                time.sleep(0.06)
        finally:
            self._switching = False

    def _remember_mode(self, index: int) -> None:
        """Запоминает выбранный режим камеры в config.json."""
        cfg = load_config()
        cfg["camera"] = self.args.camera
        cfg["camera_mode"] = index
        save_config(cfg)

    def _restart_camera(self, index: int):
        old = (self.args.width, self.args.height, self.args.fps, self.mode_index)
        self._apply_mode(index)

        opener = CameraOpener(self._open_camera)
        opener.start()
        cap, quit_flag = self._await_camera(
            opener, "Переключаю режим камеры…", CAMERA_MODES[index][0], timeout=90)
        if quit_flag:
            return None
        if cap is not None:
            self.mode_index = index
            self.panel.set_mode(index)
            self._remember_mode(index)
            self._toast_msg("Режим камеры сохранён")
            return cap

        # не вышло — возвращаем прежний режим
        self.args.width, self.args.height, self.args.fps = old[0], old[1], old[2]
        opener = CameraOpener(self._open_camera)
        opener.start()
        cap, quit_flag = self._await_camera(
            opener, "Не получилось, возвращаю прежний режим…", None, timeout=60)
        if quit_flag:
            return None
        if cap is not None:
            self.mode_index = old[3]
            self.panel.set_mode(old[3])
        return cap

    def _screenshot(self) -> None:
        SHOT_DIR.mkdir(parents=True, exist_ok=True)
        name = time.strftime("shot_%Y%m%d_%H%M%S.png")
        self._pending_shot = SHOT_DIR / name

    # ---------- отрисовка ----------

    def _draw_results(self, frame, results: dict) -> None:
        show = self.state

        face_res = results.get("face")
        if face_res is not None:
            if face_res.face_landmarks:
                smile = self._smile_score(face_res)
                draw_face(frame, face_res.face_landmarks[0], show, smile)
            elif any(show[k] for k in ("face", "eyes", "mouth", "mesh")):
                put_label(frame, "Лицо не найдено", (16, 82), size=14,
                          color=(180, 185, 195))

        hand_res = results.get("hand")
        if hand_res is not None and show["hands"]:
            for hand in hand_res.hand_landmarks:
                draw_hand(frame, hand)

        pose_res = results.get("pose")
        if pose_res is not None and show["pose"]:
            for pose in pose_res.pose_landmarks:
                draw_pose(frame, pose)

    @staticmethod
    def _smile_score(face_res) -> float | None:
        if not face_res.face_blendshapes:
            return None
        scores = {c.category_name: c.score for c in face_res.face_blendshapes[0]}
        left = scores.get("mouthSmileLeft", 0.0)
        right = scores.get("mouthSmileRight", 0.0)
        return float((left + right) / 2.0)

    def _draw_hud(self, frame, results: dict) -> None:
        h, w = frame.shape[:2]

        # FPS и текущий режим камеры
        put_label(frame, f"FPS {self._fps:4.1f} · {w}×{h}", (16, 14), size=14,
                  color=(150, 240, 180) if self._fps >= 20 else (150, 200, 255))

        # что нашлось
        bits = []
        face_res = results.get("face")
        if face_res is not None and face_res.face_landmarks:
            bits.append("лицо")
        hand_res = results.get("hand")
        if hand_res is not None and hand_res.hand_landmarks:
            bits.append(f"руки: {len(hand_res.hand_landmarks)}")
        pose_res = results.get("pose")
        if pose_res is not None and pose_res.pose_landmarks:
            bits.append("поза")
        if bits:
            put_label(frame, " · ".join(bits), (16, 48), size=13, color=(200, 205, 215))

        # загрузка моделей
        y = 14
        for task in self.tasks.values():
            needed = any(self.state[f] and FEATURE_TASK[f] == task.key for f in FEATURE_TASK)
            if not needed:
                continue
            if task.state == "loading":
                progress = _get_progress(task.key)
                text = f"Загрузка модели: {task.title} {progress}".strip()
                put_label(frame, text, (w - 330, y), size=13, color=(150, 210, 255))
                y += 28
            elif task.state == "error":
                put_label(frame, f"Ошибка модели «{task.title}»: {task.error}",
                          (16, h - 78), size=13, color=(120, 120, 255), bg=(30, 12, 12), bg_alpha=210)
                break

        # тост (скриншот и т.п.)
        if self._toast and time.perf_counter() < self._toast_until:
            text_w = 0 if not PIL_OK else load_font(14).getlength(self._toast)
            put_label(frame, self._toast, (max(16, w - text_w - 50), h - 80), size=14,
                      color=(180, 240, 200))

    # ---------- главный цикл ----------

    def _startup_note(self) -> str:
        if self.args.width and self.args.height:
            return "MSMF: переключение режима — до ~25 секунд"
        return "MSMF на этом ПК стартует ~6 секунд"

    def _splash(self, title: str = "Открываю камеру…", note: str | None = None,
                phase: int = 0) -> np.ndarray:
        """Заставка, пока MSMF открывает камеру (окно при этом живое)."""
        if note is None:
            note = self._startup_note()
        img = np.full((480, 640, 3), 18, np.uint8)
        put_label(img, "CV Playground", (40, 176), size=34, color=(240, 242, 246), bg=None)
        put_label(img, title, (40, 232), size=20, color=(150, 210, 255), bg=None)
        put_label(img, note, (40, 272), size=13, color=(150, 156, 166), bg=None)
        for i in range(3):
            active = i == phase % 3
            cv2.circle(img, (40 + i * 18, 322), 4 if active else 2,
                       (110, 170, 255) if active else (72, 80, 94), -1, cv2.LINE_AA)
        return img

    def run(self) -> int:
        print(f"Открываю камеру… ({self._startup_note()})", flush=True)
        cv2.namedWindow(CAM_WIN, cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow(CTRL_WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(CTRL_WIN, self._on_mouse)
        self._show_splash("Открываю камеру…")
        cv2.imshow(CTRL_WIN, self.panel.render())
        cv2.pollKey()

        opener = CameraOpener(self._open_camera)
        opener.start()
        cap, quit_flag = self._await_camera(opener, "Открываю камеру…", None, timeout=40)
        if quit_flag:
            cv2.destroyAllWindows()
            if self._pool is not None:
                self._pool.shutdown(wait=False)
            return 0
        if cap is None:
            print("Не удалось открыть камеру. Проверь, что она не занята другим приложением,")
            print("и попробуй другой индекс: python cv_playground.py --camera 1")
            cv2.destroyAllWindows()
            if self._pool is not None:
                self._pool.shutdown(wait=False)
            return 1

        self._pending_shot: Path | None = None
        started = False
        last_ok = time.perf_counter()
        fails = 0

        print("Готово. Окна открыты: 1-7 — слои, [ ] — режим камеры, S — скриншот, Q — выход.")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    fails += 1
                    if fails > 120:
                        print("Камера перестала отдавать кадры.")
                        break
                    if time.perf_counter() - last_ok > 3:
                        cap.release()
                        time.sleep(0.2)
                        cap = self._open_camera() or cap
                        last_ok = time.perf_counter()
                    time.sleep(0.03)
                    continue
                fails = 0
                last_ok = time.perf_counter()

                if self.state["mirror"]:
                    frame = cv2.flip(frame, 1)

                # запускаем загрузку нужных моделей
                for feat, task_key in FEATURE_TASK.items():
                    if self.state[feat]:
                        self.tasks[task_key].start()

                results = self._process(frame)
                self._draw_results(frame, results)
                self._draw_hud(frame, results)

                if self._pending_shot is not None:
                    ok_shot = imwrite_unicode(self._pending_shot, frame)
                    if ok_shot:
                        self._toast_msg(f"Скриншот: {self._pending_shot.name}")
                    else:
                        self._toast_msg("Не удалось сохранить скриншот")
                    self._pending_shot = None

                view = self._fit(frame)
                cv2.imshow(CAM_WIN, view)
                cv2.imshow(CTRL_WIN, self.panel.render())
                if not started:
                    self._arrange_windows(view.shape[1])
                    started = True

                if not self._on_key(self._poll_key()):
                    break
                if not self._windows_alive():
                    break

                if self._pending_mode is not None:
                    index = self._pending_mode
                    self._pending_mode = None
                    if index != self.mode_index:
                        cap.release()
                        cap = self._restart_camera(index)
                        if cap is None:
                            print("Переключение режима камеры прервано.")
                            break
                        last_ok = time.perf_counter()
        finally:
            if cap is not None:
                cap.release()
            cv2.destroyAllWindows()
            if self._pool is not None:
                self._pool.shutdown(wait=False)
        return 0

    def _process(self, frame) -> dict:
        results: dict = {}
        need_face = any(self.state[k] for k in ("face", "eyes", "mouth", "mesh"))
        need_hand = self.state["hands"]
        need_pose = self.state["pose"]

        now = time.perf_counter()
        dt = now - self._last_frame_t
        self._last_frame_t = now
        if 0 < dt < 1.0:
            self._fps = self._fps * 0.9 + (1.0 / dt) * 0.1

        if not (need_face or need_hand or need_pose):
            return results

        plan: list[tuple[str, LazyTask]] = []
        if need_face:
            plan.append(("face", self.tasks["face"]))
        if need_hand:
            plan.append(("hand", self.tasks["hand"]))
        if need_pose:
            plan.append(("pose", self.tasks["pose"]))
        plan = [(key, task) for key, task in plan if task.state == "ready" and task.task is not None]
        if not plan:
            return results

        mp_img = self._mp_image(frame)

        try:
            if self._pool is None:
                for key, task in plan:
                    results[key] = task.task.detect_for_video(mp_img, self._next_ts(key))
            else:
                futures = {
                    key: self._pool.submit(task.task.detect_for_video, mp_img, self._next_ts(key))
                    for key, task in plan
                }
                for key, future in futures.items():
                    results[key] = future.result()
        except Exception as exc:
            self._toast_msg(f"Ошибка распознавания: {type(exc).__name__}")
        return results

    def _windows_alive(self) -> bool:
        for win in (CAM_WIN, CTRL_WIN):
            try:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    return False
            except cv2.error:
                return False
        return True


# ---------------------------------------------------------------------------
# Самопроверка установки (без камеры)
# ---------------------------------------------------------------------------


def selftest() -> int:
    print("== CV Playground: самопроверка ==")
    print(f"Python {sys.version.split()[0]} | OpenCV {cv2.__version__} | "
          f"MediaPipe {mp.__version__} | Pillow {'да' if PIL_OK else 'нет'}")

    for key in MODELS:
        path = model_path(key)
        print(f"  модель {key:5s}: {path} ({path.stat().st_size // 1024} КБ)")

    print("Создаю задачи…")
    t0 = time.perf_counter()
    face = create_face_landmarker()
    hand = create_hand_landmarker()
    pose = create_pose_landmarker()
    print(f"  готово за {time.perf_counter() - t0:.2f} с")

    blank = np.full((480, 640, 3), 120, np.uint8)
    rgb = np.ascontiguousarray(cv2.cvtColor(blank, cv2.COLOR_BGR2RGB))
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    t0 = time.perf_counter()
    face.detect_for_video(img, 0)
    hand.detect_for_video(img, 0)
    pose.detect_for_video(img, 0)
    print(f"  пустой кадр обработан за {(time.perf_counter() - t0) * 1000:.0f} мс")

    # Демо-кадр: пробуем взять официальную картинку MediaPipe.
    demo = None
    sample_url = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
    try:
        with urllib.request.urlopen(sample_url, timeout=20) as resp:
            data = np.frombuffer(resp.read(), np.uint8)
        demo = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception as exc:
        print(f"  демо-картинка недоступна: {exc}")

    if demo is not None:
        h, w = demo.shape[:2]
        if w > 1100:
            demo = cv2.resize(demo, (1100, int(h * 1100 / w)))
        rgb = np.ascontiguousarray(cv2.cvtColor(demo, cv2.COLOR_BGR2RGB))
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        fr = face.detect_for_video(img, 1)
        hr = hand.detect_for_video(img, 1)
        pr = pose.detect_for_video(img, 1)
        show = {"face": True, "eyes": True, "mouth": True, "mesh": True}
        if fr.face_landmarks:
            draw_face(demo, fr.face_landmarks[0], show, App._smile_score(fr))
        for hnd in hr.hand_landmarks:
            draw_hand(demo, hnd)
        for p in pr.pose_landmarks:
            draw_pose(demo, p)
        out = SHOT_DIR / "selftest_demo.png"
        ok_demo = imwrite_unicode(out, demo)
        print(f"  демо-кадр с разметкой: {out if ok_demo else 'НЕ СОХРАНЁН'} "
              f"(лицо: {len(fr.face_landmarks)}, руки: {len(hr.hand_landmarks)}, "
              f"поза: {len(pr.pose_landmarks)})")

    panel = ControlPanel({"face": True, "eyes": True, "mouth": True, "hands": True,
                          "pose": False, "mesh": False, "mirror": True}, CAMERA_MODES, 1)
    panel_img = panel.render()
    out_panel = SHOT_DIR / "selftest_panel.png"
    ok_panel = imwrite_unicode(out_panel, panel_img)
    print(f"  панель управления: {out_panel if ok_panel else 'НЕ СОХРАНЕНА'}")

    print("OK — всё работает.")
    return 0


# ---------------------------------------------------------------------------
# Замер FPS (окно открывается, но без панели управления)
# ---------------------------------------------------------------------------


def run_benchmark(args) -> int:
    app = App(args)
    print("Открываю камеру…", flush=True)
    cap = app._open_camera()
    if cap is None:
        print("Камера не открылась")
        return 1

    print("Загружаю модели…", flush=True)
    for task in app.tasks.values():
        task.start()
    deadline = time.perf_counter() + 120
    while any(t.state == "loading" for t in app.tasks.values()) and time.perf_counter() < deadline:
        time.sleep(0.05)
    print("  " + ", ".join(f"{k}: {v.state}" for k, v in app.tasks.items()), flush=True)

    cv2.namedWindow(CAM_WIN, cv2.WINDOW_AUTOSIZE)
    frames, t0 = 0, time.perf_counter()
    try:
        while time.perf_counter() - t0 < args.bench:
            ok, frame = cap.read()
            if not ok:
                continue
            if app.state["mirror"]:
                frame = cv2.flip(frame, 1)
            results = app._process(frame)
            app._draw_results(frame, results)
            app._draw_hud(frame, results)
            cv2.imshow(CAM_WIN, app._fit(frame))
            cv2.pollKey()
            frames += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if app._pool is not None:
            app._pool.shutdown(wait=False)

    dt = time.perf_counter() - t0
    print(f"FPS: {frames / dt:.1f} ({1000 * dt / max(frames, 1):.1f} мс/кадр, кадров {frames})",
          flush=True)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def apply_config(args: argparse.Namespace) -> None:
    """Подставляет сохранённый режим камеры, если его не переопределили флагами CLI."""
    cfg = load_config()
    if args.camera is None:
        args.camera = int(cfg.get("camera", 0))

    explicit = args.width is not None or args.height is not None or args.fps is not None
    mode = cfg.get("camera_mode")
    if not explicit and isinstance(mode, int) and 0 <= mode < len(CAMERA_MODES):
        _label, width, height, fps = CAMERA_MODES[mode]
        args.width, args.height, args.fps = width, height, fps
    else:
        args.width = args.width or 0
        args.height = args.height or 0
        args.fps = args.fps or 30


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CV Playground: веб-камера + MediaPipe")
    parser.add_argument("--camera", type=int, default=None, help="индекс камеры (по умолчанию 0)")
    parser.add_argument("--width", type=int, default=None,
                        help="ширина захвата (0 = нативная; на MSMF смена режима ~6 с)")
    parser.add_argument("--height", type=int, default=None,
                        help="высота захвата (0 = нативная)")
    parser.add_argument("--fps", type=int, default=None,
                        help="кадров в секунду для выбранного разрешения (по умолчанию 30)")
    parser.add_argument("--infer-width", type=int, default=0,
                        help="ширина кадра для нейросети (0 = без уменьшения)")
    parser.add_argument("--serial", action="store_true",
                        help="считать модели по очереди (диагностика, медленнее)")
    parser.add_argument("--backend", choices=["auto", "msmf", "dshow"], default="auto",
                        help="драйвер камеры: auto (MSMF->DSHOW), msmf или dshow")
    parser.add_argument("--no-mirror", action="store_true", help="не отражать картинку")
    parser.add_argument("--bench", type=float, default=0.0, metavar="СЕК",
                        help="прогнать цикл указанное число секунд и вывести FPS")
    parser.add_argument("--selftest", action="store_true",
                        help="проверить установку и модели без камеры")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    apply_config(args)
    if args.selftest:
        return selftest()
    if args.bench:
        return run_benchmark(args)
    return App(args).run()


if __name__ == "__main__":
    sys.exit(main())
