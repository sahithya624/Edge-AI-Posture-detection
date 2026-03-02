"""Risk analysis: neck/spine/shoulder/immobility."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import math

from pose_detector import Keypoint


def calculate_angle(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    """Returns angle ABC in degrees."""
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])

    dot = ba[0] * bc[0] + ba[1] * bc[1]
    mag_ba = math.hypot(ba[0], ba[1])
    mag_bc = math.hypot(bc[0], bc[1])
    if mag_ba == 0 or mag_bc == 0:
        return 0.0

    cos_val = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
    return math.degrees(math.acos(cos_val))


def _line_angle_deviation_from_vertical(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Angle in degrees between line p1->p2 and vertical axis."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    # 0 degrees means perfectly vertical.
    return abs(math.degrees(math.atan2(dx, dy)))


@dataclass
class RiskResult:
    posture: str
    status: str
    risk_reason: str
    medical_impact: str
    neck_angle: float
    spine_deviation: float
    shoulder_diff: float
    immobile_seconds: int


class ImmobilityTracker:
    """Tracks how long body has remained almost unchanged."""

    def __init__(self, movement_px_threshold: float = 6.0) -> None:
        self.movement_px_threshold = movement_px_threshold
        self.last_anchor: Optional[Tuple[float, float]] = None
        self.last_motion_ts = datetime.now(timezone.utc)

    def update(self, neck_point: Tuple[float, float], now: datetime) -> int:
        if self.last_anchor is None:
            self.last_anchor = neck_point
            self.last_motion_ts = now
            return 0

        delta = math.hypot(neck_point[0] - self.last_anchor[0], neck_point[1] - self.last_anchor[1])
        if delta >= self.movement_px_threshold:
            self.last_anchor = neck_point
            self.last_motion_ts = now
            return 0

        return int((now - self.last_motion_ts).total_seconds())


class RiskAnalyzer:
    """Calculates posture risk and medical impact text."""

    def __init__(
        self,
        neck_threshold_deg: float = 30.0,
        spine_threshold_deg: float = 20.0,
        shoulder_diff_threshold_px: float = 45.0,
        immobility_threshold_sec: int = 45 * 60,
    ) -> None:
        self.neck_threshold_deg = neck_threshold_deg
        self.spine_threshold_deg = spine_threshold_deg
        self.shoulder_diff_threshold_px = shoulder_diff_threshold_px
        self.immobility_threshold_sec = immobility_threshold_sec
        self.immobility = ImmobilityTracker()

    def analyze(self, posture: str, k: Dict[str, Keypoint]) -> RiskResult:
        now = datetime.now(timezone.utc)

        neck = (k["neck"].x, k["neck"].y)
        nose = (k["nose"].x, k["nose"].y)
        hip_mid = (
            (k["left_hip"].x + k["right_hip"].x) / 2.0,
            (k["left_hip"].y + k["right_hip"].y) / 2.0,
        )

        # Neck angle: angle between nose-neck and hip-neck vectors.
        neck_angle = calculate_angle(nose, neck, hip_mid)
        neck_deviation = abs(neck_angle - 180.0)

        # Spine alignment: deviation from vertical based on neck->hip line.
        spine_deviation = _line_angle_deviation_from_vertical(neck, hip_mid)

        # Shoulder compression heuristic: vertical shoulder mismatch.
        shoulder_diff = abs(k["left_shoulder"].y - k["right_shoulder"].y)

        immobile_seconds = self.immobility.update(neck, now)

        reasons: List[str] = []
        impacts: List[str] = []

        if neck_deviation > self.neck_threshold_deg:
            reasons.append(f"Neck rotated {neck_deviation:.0f} degrees")
            impacts.append("Risk: Cervical Strain due to excessive neck rotation")

        if spine_deviation > self.spine_threshold_deg:
            reasons.append(f"Spine deviated {spine_deviation:.0f} degrees")
            impacts.append("Risk: Lumbar Stress due to poor spine alignment")

        if shoulder_diff > self.shoulder_diff_threshold_px:
            reasons.append(f"Shoulder compression vertical difference {shoulder_diff:.0f}px")
            impacts.append("Risk: Shoulder Compression and nerve irritation")

        if immobile_seconds > self.immobility_threshold_sec:
            minutes = immobile_seconds // 60
            reasons.append(f"Body immobile for {minutes} minutes")
            impacts.append("Risk: Pressure Ulcer due to prolonged immobility")

        # Clinical heuristic requested by spec.
        if posture == "Prone":
            reasons.append("Prone sleeping posture")
            impacts.append("Risk: Airway and cervical loading risk in prone position")

        if reasons:
            status = "Risky"
            risk_reason = reasons[0]
            medical_impact = impacts[0]
        else:
            status = "Correct"
            risk_reason = "No major risk detected"
            medical_impact = "Neutral posture"

        return RiskResult(
            posture=posture,
            status=status,
            risk_reason=risk_reason,
            medical_impact=medical_impact,
            neck_angle=neck_deviation,
            spine_deviation=spine_deviation,
            shoulder_diff=shoulder_diff,
            immobile_seconds=immobile_seconds,
        )
