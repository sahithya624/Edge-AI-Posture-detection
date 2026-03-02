"""Posture classification logic for supine/side/prone."""

from __future__ import annotations

from typing import Dict

from pose_detector import Keypoint


class PostureClassifier:
    """Classifies sleeping posture using depth and face visibility heuristics."""

    def __init__(self, side_depth_threshold: float = 0.10) -> None:
        self.side_depth_threshold = side_depth_threshold

    @staticmethod
    def _avg(*vals: float) -> float:
        return sum(vals) / len(vals)

    def classify(self, k: Dict[str, Keypoint]) -> str:
        required = [
            "nose",
            "left_ear",
            "right_ear",
            "left_shoulder",
            "right_shoulder",
            "left_hip",
            "right_hip",
        ]
        if not all(name in k for name in required):
            return "Unknown"

        left_side_depth = self._avg(k["left_shoulder"].z, k["left_hip"].z)
        right_side_depth = self._avg(k["right_shoulder"].z, k["right_hip"].z)
        depth_gap = abs(left_side_depth - right_side_depth)

        if depth_gap > self.side_depth_threshold:
            # In MediaPipe normalized world, lower z means closer to camera.
            return "Side Left" if left_side_depth < right_side_depth else "Side Right"

        face_vis = self._avg(k["nose"].visibility, k["left_ear"].visibility, k["right_ear"].visibility)
        if face_vis > 0.60:
            return "Supine"

        return "Prone"
