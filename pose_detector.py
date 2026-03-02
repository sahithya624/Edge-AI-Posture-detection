"""MediaPipe pose detector that extracts required keypoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import cv2
import mediapipe as mp


@dataclass
class Keypoint:
    x: float
    y: float
    z: float
    visibility: float


class PoseDetector:
    """Detects pose keypoints from a single frame."""

    def __init__(self, min_detection_conf: float = 0.55, min_tracking_conf: float = 0.55) -> None:
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            smooth_landmarks=True,
            min_detection_confidence=min_detection_conf,
            min_tracking_confidence=min_tracking_conf,
        )

    def detect(self, frame_bgr) -> Optional[Dict[str, Keypoint]]:
        h, w, _ = frame_bgr.shape
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(frame_rgb)

        if not result.pose_landmarks:
            return None

        landmarks = result.pose_landmarks.landmark

        def kp(landmark_id):
            lm = landmarks[landmark_id]
            return Keypoint(
                x=lm.x * w,
                y=lm.y * h,
                z=lm.z,
                visibility=lm.visibility,
            )

        keypoints: Dict[str, Keypoint] = {
            "nose": kp(self.mp_pose.PoseLandmark.NOSE),
            "left_ear": kp(self.mp_pose.PoseLandmark.LEFT_EAR),
            "right_ear": kp(self.mp_pose.PoseLandmark.RIGHT_EAR),
            "left_shoulder": kp(self.mp_pose.PoseLandmark.LEFT_SHOULDER),
            "right_shoulder": kp(self.mp_pose.PoseLandmark.RIGHT_SHOULDER),
            "left_hip": kp(self.mp_pose.PoseLandmark.LEFT_HIP),
            "right_hip": kp(self.mp_pose.PoseLandmark.RIGHT_HIP),
        }

        # Derived point used by risk analyzer and UI.
        keypoints["neck"] = Keypoint(
            x=(keypoints["left_shoulder"].x + keypoints["right_shoulder"].x) / 2.0,
            y=(keypoints["left_shoulder"].y + keypoints["right_shoulder"].y) / 2.0,
            z=(keypoints["left_shoulder"].z + keypoints["right_shoulder"].z) / 2.0,
            visibility=min(keypoints["left_shoulder"].visibility, keypoints["right_shoulder"].visibility),
        )

        return keypoints

    def close(self) -> None:
        self.pose.close()
