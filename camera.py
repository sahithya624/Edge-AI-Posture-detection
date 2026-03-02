"""Webcam capture module for Edge-AI posture monitoring."""

from __future__ import annotations

import os
from typing import Optional

import cv2


class Camera:
    """Thin wrapper around OpenCV VideoCapture with optional backend selection."""

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.backend_used = "ANY"
        self.fourcc_used = "default"
        self.cap = self._open_capture()
        self._apply_props(self.cap)

    def _open_capture(self) -> cv2.VideoCapture:
        backend = os.getenv("CAMERA_BACKEND", "").strip().upper()
        if backend == "DSHOW":
            self.backend_used = "DSHOW"
            return cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if backend == "MSMF":
            self.backend_used = "MSMF"
            return cv2.VideoCapture(self.index, cv2.CAP_MSMF)

        cap = cv2.VideoCapture(self.index)
        self.backend_used = "ANY"
        if cap.isOpened():
            return cap

        # Lightweight fallback if default backend fails.
        if os.name == "nt":
            cap.release()
            cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
            self.backend_used = "DSHOW"
            return cap

        return cap

    def _apply_props(self, cap: cv2.VideoCapture) -> None:
        fourcc = os.getenv("CAMERA_FOURCC", "").strip().upper()
        if len(fourcc) == 4:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            self.fourcc_used = fourcc

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)

    def read(self):
        return self.cap.read()

    @staticmethod
    def signal_is_valid(_frame) -> bool:
        # Keep method for compatibility with web_app; no aggressive filtering.
        return True

    def release(self) -> None:
        self.cap.release()
