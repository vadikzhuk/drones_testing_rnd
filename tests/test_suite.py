#!/usr/bin/env python3
"""Automated verification tests for Drone Log Forensics & RTSP Video Analyzer."""

from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
import cv2
import numpy as np

try:
    import pytest
except ImportError:
    pytest = None

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from gimbal_qa.analyze_gimbal import (
    detect_ircut_pink_cast_lab_a,
    evaluate_lrf_fire_command,
    extract_dji_djmd_gimbal_series,
    project_lrf_target_gps,
    should_suppress_freeze_for_ffc,
)
from latency_bench.measure_latency import (
    compute_crc4,
    decode_unwarped_card,
    render_beacon_card,
    simulate_240fps_bench_run,
)
from log_analyzer.analyze_logs import analyze_dataflash_bin, analyze_mavlink_tlog, detect_log_format
from rtsp_testing.rtsp_analyzer import RTSPTransportReceiver, compute_blockiness_ratio, compute_frame_cv_metrics


def _require_local_file(path: Path) -> bool:
    if path.exists():
        return True
    if pytest is not None:
        pytest.skip(f"Local gitignored fixture not present: {path}")
    return False


def test_log_format_detection() -> None:
    bin_path = ROOT_DIR / "logs" / "log171.bin"
    tlog_path = ROOT_DIR / "logs" / "flight.tlog"
    if _require_local_file(bin_path):
        assert detect_log_format(bin_path) == "DATAFLASH_BIN"
    if _require_local_file(tlog_path):
        assert detect_log_format(tlog_path) == "MAVLINK_TLOG"


def test_dataflash_bin_forensics(tmp_path: Path) -> None:
    bin_path = ROOT_DIR / "logs" / "log171.bin"
    if not _require_local_file(bin_path):
        return
    rep = analyze_dataflash_bin(bin_path, tmp_path)
    assert "APM:Copter V3.3-dev" in rep.firmware
    assert rep.frame == "QUAD"
    assert rep.battery_cells_est == 4
    # SoC-detrended internal resistance (~22.3 mOhm for 4S pack)
    assert 15.0 <= (rep.battery_rint_mohm or 0.0) <= 35.0
    # Regression guard: GPS.TimeMS (Time-of-Week) must never leak into EV timestamps!
    for f in rep.findings:
        if f.timestamp_s is not None:
            assert 0.0 <= f.timestamp_s <= (rep.duration_s + 25.0), f"Unphysical timestamp in finding: {f}"
    titles = " | ".join(f.title for f in rep.findings)
    assert "Inverted" in titles
    assert "EKF_BAD_VARIANCE" in titles
    assert "Motor I-Term Saturation" in titles
    assert len(rep.charts) == 2
    for c in rep.charts:
        assert Path(c).exists()


def test_mavlink_tlog_forensics(tmp_path: Path) -> None:
    tlog_path = ROOT_DIR / "logs" / "flight.tlog"
    if not _require_local_file(tlog_path):
        return
    rep = analyze_mavlink_tlog(tlog_path, tmp_path)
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


def test_rtsp_transport_non_destructive_counters_and_rx_buffer() -> None:
    rx = RTSPTransportReceiver("rtsp://127.0.0.1:8554/drone")
    rx.total_rtp_lost = 7
    rx.total_decoder_errors = 3
    # Calling get_stall_status() and snapshot_transport_stats() repeatedly must never reset counters
    _ = rx.get_stall_status()
    s1 = rx.snapshot_transport_stats()
    s2 = rx.snapshot_transport_stats()
    assert s1["rtp_lost_total"] == 7 and s2["rtp_lost_total"] == 7
    assert s1["decoder_err_total"] == 3 and s2["decoder_err_total"] == 3

    # Preserved leftover TCP bytes after RTSP response must be drained cleanly by _recv_exact
    class _DummySock:
        def recv(self, _n: int) -> bytes:
            return b""

    rx.sock = _DummySock()  # type: ignore[assignment]
    rx._rx_buf.extend(b"$\x00\x00\x04ABCD")
    assert rx._recv_exact(4) == b"$\x00\x00\x04"
    assert rx._recv_exact(4) == b"ABCD"


def test_latency_optical_beacon_and_240fps_bench() -> None:
    for ts in (0, 137, 2450, 999999):
        card = render_beacon_card(ts, title="TEST")
        assert decode_unwarped_card(card) == ts

    # Genuine CRC-4-ITU must catch paired same-position bit flips across nibbles (which simple XOR misses!)
    assert compute_crc4(0) != 0
    assert compute_crc4(0x123456) != compute_crc4(0x123456 ^ 0x11)
    assert compute_crc4(0x123456) != compute_crc4(0x123456 ^ 0x101)
    # Blank all-black card must be rejected by non-zero CRC
    assert decode_unwarped_card(np.zeros((260, 440, 3), dtype=np.uint8)) is None

    # Mid-refresh 50/50 ghosting frame must be rejected cleanly (None) rather than misread
    ghost = cv2.addWeighted(render_beacon_card(1000), 0.5, render_beacon_card(1033), 0.5, 0.0)
    assert decode_unwarped_card(ghost) is None

    st_pass, _, _ = simulate_240fps_bench_run("FW_OK", 80.0, 3.0, 0.0, duration_s=1.0, sla_p95_ms=120.0)
    st_fail, _, _ = simulate_240fps_bench_run("FW_BAD", 145.0, 5.0, 40.0, duration_s=1.0, sla_p95_ms=120.0)
    assert st_pass.passed_sla is True
    assert st_fail.passed_sla is False
    assert st_fail.mean_ms > st_pass.mean_ms + 40.0


def test_gimbal_qa_djmd_and_isr_checks() -> None:
    mov = ROOT_DIR / "rtsp" / "test_footage.mov"
    if mov.exists():
        djmd = extract_dji_djmd_gimbal_series(mov)
        assert len(djmd["t"]) > 1900
        # Inspire 3 leaned ~10 deg mean into crosswind while Zenmuse X9 held roll within 0.1 deg
        assert float(np.abs(djmd["body_roll"]).mean()) > 2.5
        assert float(np.sqrt(np.mean(djmd["gimbal_roll"] ** 2))) < 0.2

    neutral = np.full((100, 100, 3), (128, 128, 128), dtype=np.uint8)
    pink = neutral.copy()
    pink[:, :, 2] = 200
    assert abs(detect_ircut_pink_cast_lab_a(neutral)) < 2.0
    assert detect_ircut_pink_cast_lab_a(pink) > 15.0

    # FFC freeze suppression & LRF safety interlock checks
    assert should_suppress_freeze_for_ffc(350.0, ffc_active=True) is True
    assert should_suppress_freeze_for_ffc(350.0, ffc_active=False) is False
    assert should_suppress_freeze_for_ffc(600.0, ffc_active=True) is False
    assert evaluate_lrf_fire_command(armed=False, raw_range_m=200.0) == (False, None, "INHIBITED_DISARMED")
    assert evaluate_lrf_fire_command(armed=True, raw_range_m=2.5) == (True, None, "REJECTED_NEAR_SCATTER")
    assert evaluate_lrf_fire_command(armed=True, raw_range_m=200.0) == (True, 200.0, "VALID_RETURN")

    lat, _lon, z = project_lrf_target_gps(-35.0, 149.0, 100.0, 0.0, -45.0, math.hypot(100.0, 100.0))
    assert lat > -35.0 and abs(z) < 0.01


if __name__ == "__main__":
    test_log_format_detection()
    with tempfile.TemporaryDirectory() as td:
        test_dataflash_bin_forensics(Path(td))
        test_mavlink_tlog_forensics(Path(td))
    test_cv_defect_detectors()
    test_rtsp_transport_non_destructive_counters_and_rx_buffer()
    test_latency_optical_beacon_and_240fps_bench()
    test_gimbal_qa_djmd_and_isr_checks()
    print("ALL SANDBOXED UNIT, FORENSIC, RTSP, LATENCY & GIMBAL TESTS PASSED!")
