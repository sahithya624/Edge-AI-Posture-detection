"""Main application entrypoint for Edge-AI Smart Bed Posture Monitoring."""

from __future__ import annotations

import os
import time

import cv2
from dotenv import load_dotenv

from camera import Camera
from pose_detector import PoseDetector
from posture_classifier import PostureClassifier
from risk_analyzer import RiskAnalyzer, RiskResult
from supabase_client import SupabaseClient
from ui import render


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def main() -> None:
    load_dotenv()

    camera = Camera(
        index=_env_int("CAMERA_INDEX", 0),
        width=_env_int("FRAME_WIDTH", 1280),
        height=_env_int("FRAME_HEIGHT", 720),
        fps=_env_int("TARGET_FPS", 30),
    )

    detector = PoseDetector()
    classifier = PostureClassifier()
    analyzer = RiskAnalyzer(
        neck_threshold_deg=_env_float("NECK_RISK_THRESHOLD", 30),
        spine_threshold_deg=_env_float("SPINE_RISK_THRESHOLD", 20),
        shoulder_diff_threshold_px=_env_float("SHOULDER_COMPRESS_PX", 45),
        immobility_threshold_sec=_env_int("IMMOBILITY_SECONDS", 45 * 60),
    )
    supabase = SupabaseClient.from_env()

    alert_cooldown = _env_int("ALERT_COOLDOWN_SECONDS", 300)
    last_alert_time = 0.0

    prev_ts = time.time()
    last_valid_risk = RiskResult(
        posture="Unknown",
        status="Correct",
        risk_reason="No subject detected",
        medical_impact="Monitoring",
        neck_angle=0.0,
        spine_deviation=0.0,
        shoulder_diff=0.0,
        immobile_seconds=0,
    )

    while True:
        ok, frame = camera.read()
        if not ok:
            break

        now_ts = time.time()
        fps = 1.0 / max(1e-6, now_ts - prev_ts)
        prev_ts = now_ts

        keypoints = detector.detect(frame)
        posture = "Unknown"
        risk = last_valid_risk

        if keypoints:
            posture = classifier.classify(keypoints)
            risk = analyzer.analyze(posture, keypoints)
            last_valid_risk = risk

            if risk.status == "Risky" and now_ts - last_alert_time > alert_cooldown:
                sent = supabase.push_alert(
                    posture=risk.posture,
                    status=risk.status,
                    risk_reason=risk.risk_reason,
                )
                if sent:
                    last_alert_time = now_ts

        view = render(
            frame=frame,
            keypoints=keypoints or {},
            posture=posture,
            risk=risk,
            fps=fps,
            connected=supabase.enabled,
        )

        cv2.imshow("Smart Bed Edge-AI", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

    camera.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
