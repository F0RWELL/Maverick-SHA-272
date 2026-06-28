from __future__ import annotations

from pathlib import Path


def match_visual(satellite_path: Path, camera_path: Path) -> dict:
    if not satellite_path.exists() or not camera_path.exists():
        return {"status": "standby", "visual_score": 0.0, "dx": 0.0, "dy": 0.0}

    try:
        import cv2  # type: ignore
    except Exception:
        return {"status": "opencv_unavailable", "visual_score": 0.0, "dx": 0.0, "dy": 0.0}

    satellite = cv2.imread(str(satellite_path), cv2.IMREAD_GRAYSCALE)
    camera = cv2.imread(str(camera_path), cv2.IMREAD_GRAYSCALE)
    if satellite is None or camera is None:
        return {"status": "image_error", "visual_score": 0.0, "dx": 0.0, "dy": 0.0}

    orb = cv2.ORB_create(nfeatures=400)
    kp1, des1 = orb.detectAndCompute(satellite, None)
    kp2, des2 = orb.detectAndCompute(camera, None)
    if des1 is None or des2 is None or not kp1 or not kp2:
        return {"status": "no_features", "visual_score": 0.0, "dx": 0.0, "dy": 0.0}

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(des1, des2), key=lambda item: item.distance)
    good = matches[: min(40, len(matches))]
    if not good:
        return {"status": "no_matches", "visual_score": 0.0, "dx": 0.0, "dy": 0.0}

    dx = sum(kp2[m.trainIdx].pt[0] - kp1[m.queryIdx].pt[0] for m in good) / len(good)
    dy = sum(kp2[m.trainIdx].pt[1] - kp1[m.queryIdx].pt[1] for m in good) / len(good)
    score = max(0.0, min(1.0, len(good) / 40.0))
    return {"status": "matched", "visual_score": score, "dx": float(dx), "dy": float(dy)}
