"""OpenCV UI helpers for a cleaner monitoring screen."""

from __future__ import annotations

from typing import Dict, Tuple
import cv2
import numpy as np

from pose_detector import Keypoint
from risk_analyzer import RiskResult


def _draw_transparent_rect(frame, x1, y1, x2, y2, color, alpha=0.4):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_pose_skeleton(frame, k: Dict[str, Keypoint]) -> None:
    pairs = [
        ("left_shoulder", "right_shoulder"),
        ("left_hip", "right_hip"),
        ("left_shoulder", "left_hip"),
        ("right_shoulder", "right_hip"),
        ("neck", "nose"),
        ("nose", "left_ear"),
        ("nose", "right_ear"),
    ]

    for a, b in pairs:
        if a in k and b in k:
            p1 = (int(k[a].x), int(k[a].y))
            p2 = (int(k[b].x), int(k[b].y))
            cv2.line(frame, p1, p2, (82, 237, 255), 2, cv2.LINE_AA)

    for name in ["nose", "left_ear", "right_ear", "neck", "left_shoulder", "right_shoulder", "left_hip", "right_hip"]:
        if name in k:
            cv2.circle(frame, (int(k[name].x), int(k[name].y)), 4, (255, 255, 255), -1, cv2.LINE_AA)


def draw_dashboard(frame, posture: str, risk: RiskResult, fps: float, connected: bool) -> None:
    h, w = frame.shape[:2]

    # Top bar
    _draw_transparent_rect(frame, 0, 0, w, 64, (20, 20, 20), 0.5)
    cv2.putText(frame, "Edge-AI Smart Bed Posture Monitor", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.9, (242, 242, 242), 2)

    # Right metrics panel
    panel_w = 420
    x1 = max(0, w - panel_w - 16)
    y1 = 84
    x2 = w - 16
    y2 = h - 16
    _draw_transparent_rect(frame, x1, y1, x2, y2, (10, 10, 10), 0.58)

    status_color = (0, 220, 120) if risk.status == "Correct" else (0, 75, 255)
    cv2.putText(frame, f"Posture: {posture}", (x1 + 18, y1 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (236, 236, 236), 2)
    cv2.putText(frame, f"Status: {risk.status}", (x1 + 18, y1 + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

    lines = [
        f"Neck deviation: {risk.neck_angle:.1f} deg",
        f"Spine deviation: {risk.spine_deviation:.1f} deg",
        f"Shoulder diff: {risk.shoulder_diff:.1f} px",
        f"Immobile: {risk.immobile_seconds // 60} min {risk.immobile_seconds % 60} sec",
        f"FPS: {fps:.1f}",
        f"Supabase: {'Connected' if connected else 'Local-only'}",
    ]

    row_y = y1 + 120
    for line in lines:
        cv2.putText(frame, line, (x1 + 18, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (226, 226, 226), 1)
        row_y += 32

    cv2.putText(frame, "Risk Reason", (x1 + 18, row_y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 240, 240), 2)
    cv2.putText(frame, risk.risk_reason, (x1 + 18, row_y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.57, status_color, 2)

    cv2.putText(frame, "Medical Impact", (x1 + 18, row_y + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 240, 240), 2)
    cv2.putText(frame, risk.medical_impact, (x1 + 18, row_y + 114), cv2.FONT_HERSHEY_SIMPLEX, 0.57, status_color, 2)

    if risk.status == "Risky":
        _draw_transparent_rect(frame, 20, h - 90, w - panel_w - 34, h - 20, (0, 0, 120), 0.45)
        cv2.putText(frame, "WARNING: RISKY POSTURE DETECTED", (34, h - 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(frame, risk.medical_impact, (34, h - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 225, 225), 2)


def render(frame, keypoints: Dict[str, Keypoint], posture: str, risk: RiskResult, fps: float, connected: bool) -> np.ndarray:
    canvas = frame.copy()
    draw_pose_skeleton(canvas, keypoints)
    draw_dashboard(canvas, posture, risk, fps, connected)
    return canvas
