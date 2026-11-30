#!/usr/bin/env python3
"""Automated verification tests for Drone Log Forensics & RTSP Video Analyzer."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from log_analyzer.analyze_logs import analyze_dataflash_bin, analyze_mavlink_tlog, detect_log_format
from rtsp_testing.rtsp_analyzer import compute_blockiness_ratio, compute_frame_cv_metrics


def test_log_format_detection() -> None:
    assert detect_log_format(ROOT_DIR / "logs" / "log171.bin") == "DATAFLASH_BIN"
    assert detect_log_format(ROOT_DIR / "logs" / "flight.tlog") == "MAVLINK_TLOG"


def test_dataflash_bin_forensics(tmp_path: Path) -> None:
    rep = analyze_dataflash_bin(ROOT_DIR / "logs" / "log171.bin", tmp_path)
    assert "APM:Copter V3.3-dev" in rep.firmware
    assert rep.frame == "QUAD"
    assert rep.battery_cells_est == 4
    assert 35.0 <= (rep.battery_rint_mohm or 0.0) <= 55.0
    titles = " | ".join(f.title for f in rep.findings)
    assert "Inverted" in titles
    assert "EKF_BAD_VARIANCE" in titles
    assert "Motor I-Term Saturation" in titles
    assert len(rep.charts) == 2
    for c in rep.charts:
        assert Path(c).exists()


def test_mavlink_tlog_forensics(tmp_path: Path) -> None:
    rep = analyze_mavlink_tlog(ROOT_DIR / "logs" / "flight.tlog", tmp_path)
    assert "APM:Copter V3.4-dev" in rep.firmware
    assert rep.battery_cells_est == 3
    assert rep.battery_min_cell_v < 2.95  # Caught 2.83V/cell deep over-discharge!
    titles = " | ".join(f.title for f in rep.findings)
    assert "Low Battery!" in titles
    assert "Re-Armed and Flew" in titles
    assert "MAVLink Packet Loss" in titles
    assert Path(rep.charts[0]).exists()


def test_cv_defect_detectors() -> None:
    rng = np.random.default_rng(7)
    # 1. Natural textured gradient + fine detail
    x = np.linspace(30, 210, 640, dtype=np.float32)
    y = np.linspace(40, 190, 360, dtype=np.float32)
    xv, yv = np.meshgrid(x, y)
    natural_gray = np.clip(xv * 0.5 + yv * 0.5 + rng.normal(0, 8.0, (360, 640)), 0, 255).astype(np.uint8)
    natural_bgr = cv2.cvtColor(natural_gray, cv2.COLOR_GRAY2BGR)
    natural_bgr[:, :, 0] = np.clip(natural_bgr[:, :, 0].astype(int) + 25, 0, 255).astype(np.uint8)

    m1, g1 = compute_frame_cv_metrics(natural_bgr, None)
    assert 0.85 <= m1["blockiness"] <= 1.20
    assert m1["sharpness"] > 40.0

    # 2. Frozen identical frame
    m_frozen, _ = compute_frame_cv_metrics(natural_bgr.copy(), g1)
    assert m_frozen["frame_mad"] == 0.0
    assert m_frozen["changed_frac"] == 0.0

    # 3. Black frame
    black_bgr = np.zeros((360, 640, 3), dtype=np.uint8)
    m_black, _ = compute_frame_cv_metrics(black_bgr, g1)
    assert m_black["luma_mean"] < 1.0 and m_black["luma_p98"] < 1.0

    # 4. Solid gray frame
    gray_bgr = np.full((360, 640, 3), 128, dtype=np.uint8)
    m_gray, _ = compute_frame_cv_metrics(gray_bgr, g1)
    assert m_gray["luma_std"] == 0.0 and m_gray["sat_mean"] == 0.0

    # 5. Severe 16x16 macroblocking
    tiny = cv2.resize(natural_gray, (40, 22), interpolation=cv2.INTER_AREA)
    blocky_gray = cv2.resize(tiny, (640, 352), interpolation=cv2.INTER_NEAREST)
    assert compute_blockiness_ratio(blocky_gray) > 2.0


if __name__ == "__main__":
    import tempfile
    test_log_format_detection()
    with tempfile.TemporaryDirectory() as td:
        test_dataflash_bin_forensics(Path(td))
        test_mavlink_tlog_forensics(Path(td))
    test_cv_defect_detectors()
    print("ALL SANDBOXED UNIT & FORENSIC TESTS PASSED!")
