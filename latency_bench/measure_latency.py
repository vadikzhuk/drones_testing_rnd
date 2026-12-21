#!/usr/bin/env python3
"""
Automated Glass-to-Glass Video Latency Bench (240fps Dual-Screen OpenCV Analyzer)
=================================================================================
Automates the classic hardware QA latency stand:
  [Monitor running millisecond + binary optical beacon]
        --> [Drone Camera -> Encoder -> RF/RTSP -> GCS Tablet Screen]
        --> [Both screens filmed side-by-side at 240 fps]
        --> [OpenCV auto-locates both screens, unwarps perspective, decodes
             timestamps, filters torn monitor refreshes, and checks regressions]

Modes:
  1. Analyze a real 240fps smartphone/camera recording of two screens:
       .venv/bin/python latency_bench/measure_latency.py --video my_240fps_test.mov
  2. Export a 60fps fullscreen beacon video to play on your test monitor:
       .venv/bin/python latency_bench/measure_latency.py --export-beacon outputs/latency/beacon_60fps.mp4
  3. Run full simulated dual-firmware regression bench (v1.4.2 vs v1.5.0-rc1):
       .venv/bin/python latency_bench/measure_latency.py --simulate-bench --out outputs/latency
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
from rich.console import Console
from rich.table import Table

CARD_W = 440
CARD_H = 260
MARKER_CENTERS = np.array(
    [
        [24.0, 24.0],               # Top-Left
        [CARD_W - 24.0, 24.0],      # Top-Right
        [CARD_W - 24.0, CARD_H - 24.0],  # Bottom-Right
        [24.0, CARD_H - 24.0],      # Bottom-Left
    ],
    dtype=np.float32,
)


@dataclass
class LatencyStats:
    label: str
    frames_total: int
    frames_valid: int
    torn_or_ambiguous_frames: int
    min_ms: float
    p50_ms: float
    mean_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    std_jitter_ms: float
    sla_p95_limit_ms: float
    passed_sla: bool


# ---------------------------------------------------------------------------
# 1. Optical Beacon Encoder & Renderer (Human Digits + 28-Bit CRC4 Matrix)
# ---------------------------------------------------------------------------
def compute_crc4(ts_ms: int) -> int:
    """Compute 4-bit CRC-4-ITU (polynomial x^4 + x + 1 -> 0x3) over 24-bit ts_ms."""
    val = ts_ms & 0xFFFFFF
    crc = 0xF  # Non-zero init rejects all-zero / all-black misreads
    for shift in range(23, -1, -1):
        bit = (val >> shift) & 1
        msb = (crc >> 3) & 1
        crc = (crc << 1) & 0xF
        if msb ^ bit:
            crc ^= 0x3
    return crc ^ 0x5


def render_beacon_card(ts_ms: int, title: str = "BEACON") -> np.ndarray:
    """Render a canonical 440x260 BGR optical timestamp beacon card."""
    card = np.full((CARD_H, CARD_W, 3), (22, 24, 30), dtype=np.uint8)
    cv2.rectangle(card, (2, 2), (CARD_W - 3, CARD_H - 3), (70, 75, 90), 2)

    # 4 bright pure-green fiducial corner squares for automatic perspective unwarping
    r = 14
    for cx, cy in MARKER_CENTERS.astype(int):
        cv2.rectangle(card, (cx - r, cy - r), (cx + r, cy + r), (0, 255, 0), -1)
        cv2.rectangle(card, (cx - 4, cy - 4), (cx + 4, cy + 4), (15, 15, 15), -1)

    # Human-readable millisecond clock (SS.mmm) + sweeping phase bar
    sec = (ts_ms // 1000) % 100
    msec = ts_ms % 1000
    cv2.putText(card, title, (52, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (170, 195, 220), 1, cv2.LINE_AA)
    clock_txt = f"{sec:02d}.{msec:03d} s"
    cv2.putText(card, clock_txt, (52, 98), cv2.FONT_HERSHEY_SIMPLEX, 2.05, (250, 252, 255), 4, cv2.LINE_AA)

    # Sweep bar (1000 ms period) for instant visual sanity check
    bar_x0, bar_x1 = 52, CARD_W - 52
    cv2.rectangle(card, (bar_x0, 114), (bar_x1, 128), (55, 60, 72), -1)
    knob_x = bar_x0 + int((bar_x1 - bar_x0 - 16) * (msec / 1000.0))
    cv2.rectangle(card, (knob_x, 114), (knob_x + 16, 128), (0, 210, 255), -1)

    # 2x14 optical binary cell grid: 24-bit timestamp_ms + 4-bit CRC-4-ITU
    crc = compute_crc4(ts_ms)
    word28 = ((ts_ms & 0xFFFFFF) << 4) | crc
    cell_w, cell_h = 22, 28
    gap_x, gap_y = 3, 6
    grid_x0 = 46
    grid_y0 = 144

    for bit_idx in range(28):
        row = bit_idx // 14
        col = bit_idx % 14
        bit = (word28 >> (27 - bit_idx)) & 1
        x0 = grid_x0 + col * (cell_w + gap_x)
        y0 = grid_y0 + row * (cell_h + gap_y)
        color = (248, 248, 248) if bit else (12, 12, 14)
        cv2.rectangle(card, (x0, y0), (x0 + cell_w, y0 + cell_h), color, -1)
        cv2.rectangle(card, (x0, y0), (x0 + cell_w, y0 + cell_h), (80, 85, 95), 1)

    return card


# ---------------------------------------------------------------------------
# 2. OpenCV Automatic Fiducial Screen Detector & CRC Timestamp Decoder
# ---------------------------------------------------------------------------
def decode_unwarped_card(card_bgr: np.ndarray) -> Optional[int]:
    """
    Decode 24-bit millisecond timestamp from an unwarped 440x260 card.
    Returns None if mid-refresh ghosting (gray transition) or CRC mismatch occurs.
    """
    gray = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY)
    cell_w, cell_h = 22, 28
    gap_x, gap_y = 3, 6
    grid_x0, grid_y0 = 46, 144

    word28 = 0
    for bit_idx in range(28):
        row = bit_idx // 14
        col = bit_idx % 14
        x0 = grid_x0 + col * (cell_w + gap_x)
        y0 = grid_y0 + row * (cell_h + gap_y)
        # Sample inner center patch away from cell borders
        patch = gray[y0 + 7 : y0 + cell_h - 7, x0 + 5 : x0 + cell_w - 5]
        val = float(patch.mean())
        # Reject torn/ghosting cells caught mid-scanout refresh!
        if 92.0 <= val <= 158.0:
            return None
        bit = 1 if val > 158.0 else 0
        word28 = (word28 << 1) | bit

    ts_ms = (word28 >> 4) & 0xFFFFFF
    crc_rx = word28 & 0xF
    if compute_crc4(ts_ms) != crc_rx:
        return None
    return ts_ms


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner centroids as [TL, TR, BR, BL]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def decode_dual_screens_from_frame(frame_bgr: np.ndarray) -> Tuple[Optional[int], Optional[int], List[np.ndarray]]:
    """
    Locate left (Source Monitor) and right (GCS Screen) green fiducial quads in a
    camera frame, unwarp both via homography, and return (source_ms, gcs_ms, quads).
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([42, 110, 110]), np.array([80, 255, 255]))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    centers: List[Tuple[float, float]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 35.0:
            continue
        m = cv2.moments(cnt)
        if m["m00"] > 0:
            centers.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))

    if len(centers) < 8:
        return None, None, []

    pts = np.array(centers, dtype=np.float32)
    mid_x = float(np.median(pts[:, 0]))
    left_pts = pts[pts[:, 0] < mid_x]
    right_pts = pts[pts[:, 0] >= mid_x]
    if len(left_pts) != 4 or len(right_pts) != 4:
        return None, None, []

    quad_left = _order_quad_points(left_pts)
    quad_right = _order_quad_points(right_pts)

    h_left = cv2.getPerspectiveTransform(quad_left, MARKER_CENTERS)
    h_right = cv2.getPerspectiveTransform(quad_right, MARKER_CENTERS)
    card_left = cv2.warpPerspective(frame_bgr, h_left, (CARD_W, CARD_H))
    card_right = cv2.warpPerspective(frame_bgr, h_right, (CARD_W, CARD_H))

    src_ms = decode_unwarped_card(card_left)
    gcs_ms = decode_unwarped_card(card_right)
    return src_ms, gcs_ms, [quad_left, quad_right]


# ---------------------------------------------------------------------------
# 3. Export Physical 60fps Beacon Video & Simulate 240fps Dual-Screen Bench
# ---------------------------------------------------------------------------
def export_monitor_beacon_video(out_path: Path, duration_s: float = 8.0, fps: int = 60) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
    n_frames = round(duration_s * fps)
    for idx in range(n_frames):
        ts_ms = round(idx * 1000.0 / fps)
        card = render_beacon_card(ts_ms, title="DRONE LATENCY SOURCE MONITOR (60 FPS)")
        scaled = cv2.resize(card, (1080, 638), interpolation=cv2.INTER_NEAREST)
        canvas = np.full((h, w, 3), (10, 12, 16), dtype=np.uint8)
        canvas[41 : 41 + 638, 100 : 100 + 1080] = scaled
        writer.write(canvas)
    writer.release()
    return out_path


def simulate_240fps_bench_run(
    label: str,
    base_pipeline_delay_ms: float,
    jitter_std_ms: float,
    buffer_spike_ms: float,
    duration_s: float = 3.5,
    cam_fps: int = 240,
    sla_p95_ms: float = 120.0,
    seed: int = 42,
) -> Tuple[LatencyStats, List[Tuple[float, float]], np.ndarray]:
    """
    Synthesize a realistic 240fps high-speed camera recording of:
      - Left screen : 60Hz Source Monitor displaying the millisecond/CRC beacon
      - Right screen: GCS Tablet displaying the 30fps drone video stream (with
                      realistic camera/encoder/RF latency, perspective tilt,
                      sensor noise, and periodic mid-refresh monitor ghosting)
    Then decode every frame strictly via OpenCV (`decode_dual_screens_from_frame`).
    """
    rng = np.random.default_rng(seed)
    n_frames = round(duration_s * cam_fps)
    canvas_w, canvas_h = 1100, 420

    # Mild perspective quads for Left Monitor & Right GCS Tablet
    dst_left = np.array([[45, 55], [505, 62], [500, 345], [40, 352]], dtype=np.float32)
    dst_right = np.array([[585, 64], [1055, 54], [1060, 352], [590, 344]], dtype=np.float32)
    src_corners = np.array([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]], dtype=np.float32)
    m_left = cv2.getPerspectiveTransform(src_corners, dst_left)
    m_right = cv2.getPerspectiveTransform(src_corners, dst_right)

    # Pre-generate 30fps drone camera capture instants and their arrival times on GCS
    drone_captures: List[Tuple[float, int]] = []  # (gcs_display_ready_ms, captured_beacon_ms)
    t_cap = 0.0
    while t_cap <= duration_s * 1000.0 + 300.0:
        # Source monitor quantizes beacon to 60Hz (16.667ms steps)
        shown_on_src_ms = int(math.floor(t_cap / (1000.0 / 60.0)) * (1000.0 / 60.0))
        extra_spike = buffer_spike_ms if (1400.0 <= t_cap <= 1950.0) else 0.0
        delay = max(35.0, base_pipeline_delay_ms + extra_spike + float(rng.normal(0.0, jitter_std_ms)))
        drone_captures.append((t_cap + delay, shown_on_src_ms))
        t_cap += 1000.0 / 30.0

    samples: List[Tuple[float, float]] = []
    valid_count = 0
    rejected_count = 0
    sample_annotated_frame: Optional[np.ndarray] = None
    prev_gcs_card: Optional[np.ndarray] = None
    last_gcs_ts = 0

    for f_idx in range(n_frames):
        wall_ms = 250.0 + f_idx * (1000.0 / cam_fps)  # Start after 250ms warmup
        src_quant_ms = int(math.floor(wall_ms / (1000.0 / 60.0)) * (1000.0 / 60.0))

        # Latest drone frame that has arrived at the GCS display by wall_ms
        ready = [cap_ms for (arr_ms, cap_ms) in drone_captures if arr_ms <= wall_ms]
        gcs_shown_ms = ready[-1] if ready else 0

        card_src = render_beacon_card(src_quant_ms, title="SOURCE MONITOR (60Hz)")
        card_gcs_new = render_beacon_card(gcs_shown_ms, title=f"GCS TABLET ({label})")

        # Simulate LCD mid-refresh 50/50 ghosting on exact frame transitions (~4% of 240fps frames)
        if prev_gcs_card is not None and gcs_shown_ms != last_gcs_ts:
            card_gcs = cv2.addWeighted(prev_gcs_card, 0.5, card_gcs_new, 0.5, 0.0)
        else:
            card_gcs = card_gcs_new
        prev_gcs_card = card_gcs_new
        last_gcs_ts = gcs_shown_ms

        # Composite lab bench scene with monitor bezels + perspective + mild camera noise
        scene = np.full((canvas_h, canvas_w, 3), (34, 36, 42), dtype=np.uint8)
        w_left = cv2.warpPerspective(card_src, m_left, (canvas_w, canvas_h))
        w_right = cv2.warpPerspective(card_gcs, m_right, (canvas_w, canvas_h))
        mask_l = (w_left.sum(axis=2) > 0)[:, :, None]
        mask_r = (w_right.sum(axis=2) > 0)[:, :, None]
        scene = np.where(mask_l, w_left, scene)
        scene = np.where(mask_r, w_right, scene)
        noise = rng.integers(-5, 6, size=scene.shape, dtype=np.int16)
        scene = np.clip(scene.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Run the actual OpenCV optical detector on the rendered 240fps camera frame!
        dec_src, dec_gcs, quads = decode_dual_screens_from_frame(scene)
        if dec_src is None or dec_gcs is None or dec_src < dec_gcs:
            rejected_count += 1
            continue

        lat_ms = float(dec_src - dec_gcs)
        valid_count += 1
        samples.append(((wall_ms - 250.0) / 1000.0, lat_ms))

        if sample_annotated_frame is None and f_idx > int(n_frames * 0.3):
            vis = scene.copy()
            for q in quads:
                cv2.polylines(vis, [q.astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.rectangle(vis, (0, 0), (canvas_w, 44), (15, 20, 120), -1)
            cv2.putText(
                vis,
                f"240fps Optical Latency Capture [{label}] | Left={dec_src}ms  Right={dec_gcs}ms  =>  Glass-to-Glass Latency = {lat_ms:.0f} ms",
                (16, 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            sample_annotated_frame = vis

    lats = np.array([x[1] for x in samples], dtype=float)
    p95 = float(np.percentile(lats, 95))
    stats = LatencyStats(
        label=label,
        frames_total=n_frames,
        frames_valid=valid_count,
        torn_or_ambiguous_frames=rejected_count,
        min_ms=round(float(lats.min()), 1),
        p50_ms=round(float(np.percentile(lats, 50)), 1),
        mean_ms=round(float(lats.mean()), 1),
        p95_ms=round(p95, 1),
        p99_ms=round(float(np.percentile(lats, 99)), 1),
        max_ms=round(float(lats.max()), 1),
        std_jitter_ms=round(float(lats.std()), 1),
        sla_p95_limit_ms=sla_p95_ms,
        passed_sla=bool(p95 <= sla_p95_ms),
    )
    assert sample_annotated_frame is not None
    return stats, samples, sample_annotated_frame


def analyze_real_240fps_video(video_path: Path, sla_p95_ms: float = 120.0) -> Tuple[LatencyStats, List[Tuple[float, float]], Optional[np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 240.0
    samples: List[Tuple[float, float]] = []
    total = valid = rejected = 0
    snap: Optional[np.ndarray] = None

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        total += 1
        src_ms, gcs_ms, quads = decode_dual_screens_from_frame(frame)
        if src_ms is None or gcs_ms is None or src_ms < gcs_ms:
            rejected += 1
            continue
        lat = float(src_ms - gcs_ms)
        valid += 1
        samples.append((total / fps, lat))
        if snap is None:
            snap = frame.copy()
            for q in quads:
                cv2.polylines(snap, [q.astype(np.int32)], True, (0, 255, 255), 2)
    cap.release()
    if not samples:
        raise RuntimeError("No valid dual-screen beacon frames decoded from video.")
    lats = np.array([s[1] for s in samples])
    p95 = float(np.percentile(lats, 95))
    return (
        LatencyStats(
            label=video_path.name,
            frames_total=total,
            frames_valid=valid,
            torn_or_ambiguous_frames=rejected,
            min_ms=round(float(lats.min()), 1),
            p50_ms=round(float(np.percentile(lats, 50)), 1),
            mean_ms=round(float(lats.mean()), 1),
            p95_ms=round(p95, 1),
            p99_ms=round(float(np.percentile(lats, 99)), 1),
            max_ms=round(float(lats.max()), 1),
            std_jitter_ms=round(float(lats.std()), 1),
            sla_p95_limit_ms=sla_p95_ms,
            passed_sla=bool(p95 <= sla_p95_ms),
        ),
        samples,
        snap,
    )


def build_latency_dashboard(
    out_dir: Path,
    base_stats: LatencyStats,
    base_samples: List[Tuple[float, float]],
    cand_stats: LatencyStats,
    cand_samples: List[Tuple[float, float]],
    sample_frame_bgr: np.ndarray,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_path = out_dir / "dual_screen_inspection_frame.jpg"
    cv2.imwrite(str(snap_path), sample_frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    fig = plt.figure(figsize=(16, 10.5), dpi=150)
    fig.suptitle(
        "Automated 240fps Glass-to-Glass Video Latency Firmware Regression Bench",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.30, wspace=0.20, top=0.91, bottom=0.06, left=0.06, right=0.97)

    # Panel 1: Captured Dual-Screen 240fps Frame with Detected Optical Fiducials
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(sample_frame_bgr, cv2.COLOR_BGR2RGB))
    ax1.set_title("1. Dual-Screen 240fps Capture (Auto Homography + 28-bit CRC Decode)")
    ax1.axis("off")

    # Panel 2: Latency Time Series (Sawtooth 30fps Display Hold + Buffer Regression Spike)
    ax2 = fig.add_subplot(gs[0, 1])
    bt = np.array([x[0] for x in base_samples])
    bl = np.array([x[1] for x in base_samples])
    ct = np.array([x[0] for x in cand_samples])
    cl = np.array([x[1] for x in cand_samples])
    ax2.plot(bt, bl, color="#16a34a", lw=1.4, label=f"{base_stats.label} (mean {base_stats.mean_ms:.1f} ms)")
    ax2.plot(ct, cl, color="#dc2626", lw=1.4, alpha=0.9, label=f"{cand_stats.label} (mean {cand_stats.mean_ms:.1f} ms)")
    ax2.axhline(base_stats.sla_p95_limit_ms, color="#f59e0b", ls="--", lw=1.4, label=f"Release SLA Ceiling ({base_stats.sla_p95_limit_ms:.0f} ms)")
    ax2.set_title("2. Frame-by-Frame Glass-to-Glass Latency Over Time")
    ax2.set_xlabel("High-Speed Recording Time (s)")
    ax2.set_ylabel("End-to-End Latency (ms)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    # Panel 3: Latency Distribution Histogram
    ax3 = fig.add_subplot(gs[1, 0])
    bins = np.linspace(min(bl.min(), cl.min()) - 5, max(bl.max(), cl.max()) + 10, 28)
    ax3.hist(bl, bins=bins, color="#16a34a", alpha=0.55, label=f"{base_stats.label} (P95={base_stats.p95_ms:.0f}ms)")
    ax3.hist(cl, bins=bins, color="#dc2626", alpha=0.55, label=f"{cand_stats.label} (P95={cand_stats.p95_ms:.0f}ms)")
    ax3.axvline(base_stats.sla_p95_limit_ms, color="#f59e0b", ls="--", lw=1.5, label="P95 SLA Limit")
    ax3.set_title("3. Glass-to-Glass Latency Distribution (Baseline vs Candidate FW)")
    ax3.set_xlabel("Glass-to-Glass Latency (ms)")
    ax3.set_ylabel("240fps Frame Count")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper right", fontsize=8.5)

    # Panel 4: Firmware Release Gate Scorecard
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")
    delta_mean = cand_stats.mean_ms - base_stats.mean_ms
    delta_p95 = cand_stats.p95_ms - base_stats.p95_ms
    rows = [
        ["Valid / Mid-Refresh Rejected", f"{base_stats.frames_valid} / {base_stats.torn_or_ambiguous_frames}", f"{cand_stats.frames_valid} / {cand_stats.torn_or_ambiguous_frames}", "-"],
        ["Min Latency", f"{base_stats.min_ms:.1f} ms", f"{cand_stats.min_ms:.1f} ms", f"{cand_stats.min_ms - base_stats.min_ms:+.1f} ms"],
        ["Median (P50)", f"{base_stats.p50_ms:.1f} ms", f"{cand_stats.p50_ms:.1f} ms", f"{cand_stats.p50_ms - base_stats.p50_ms:+.1f} ms"],
        ["Mean Latency", f"{base_stats.mean_ms:.1f} ms", f"{cand_stats.mean_ms:.1f} ms", f"{delta_mean:+.1f} ms"],
        ["P95 Latency (SLA Gate)", f"{base_stats.p95_ms:.1f} ms", f"{cand_stats.p95_ms:.1f} ms", f"{delta_p95:+.1f} ms"],
        ["P99 / Max Peak", f"{base_stats.p99_ms:.1f} / {base_stats.max_ms:.1f} ms", f"{cand_stats.p99_ms:.1f} / {cand_stats.max_ms:.1f} ms", f"{cand_stats.max_ms - base_stats.max_ms:+.1f} ms"],
        ["Frame-Hold Jitter (StdDev)", f"{base_stats.std_jitter_ms:.1f} ms", f"{cand_stats.std_jitter_ms:.1f} ms", f"{cand_stats.std_jitter_ms - base_stats.std_jitter_ms:+.1f} ms"],
        ["Release Gate Verdict", "PASS", "PASS" if cand_stats.passed_sla else "FAIL (REGRESSION)", "BLOCKED" if not cand_stats.passed_sla else "OK"],
    ]
    tbl = ax4.table(
        cellText=rows,
        colLabels=["Metric", base_stats.label, cand_stats.label, "Delta"],
        colWidths=[0.32, 0.24, 0.27, 0.15],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.4)
    tbl.scale(1.02, 1.58)
    for (r_idx, c_idx), cell in tbl.get_celld().items():
        if r_idx == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        elif r_idx == len(rows) and c_idx in (2, 3) and not cand_stats.passed_sla:
            cell.set_facecolor("#fee2e2")
            cell.set_text_props(color="#b91c1c", fontweight="bold")
        elif r_idx == len(rows) and c_idx == 1 and base_stats.passed_sla:
            cell.set_facecolor("#dcfce7")
            cell.set_text_props(color="#15803d", fontweight="bold")
    ax4.set_title("4. Automated Firmware Release Gate Summary", pad=12)

    chart_path = out_dir / "latency_regression_dashboard.png"
    fig.savefig(chart_path)
    plt.close(fig)
    return chart_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated 240fps Glass-to-Glass Drone Video Latency Bench.")
    parser.add_argument("--video", type=Path, default=None, help="Analyze a real 240fps dual-screen camera recording.")
    parser.add_argument("--export-beacon", type=Path, default=None, help="Export a 60fps fullscreen monitor beacon MP4.")
    parser.add_argument("--sla-ms", type=float, default=120.0, help="Maximum allowed P95 latency in ms.")
    parser.add_argument("--out", type=Path, default=Path("outputs/latency"), help="Output directory.")
    args = parser.parse_args()

    console = Console()
    args.out.mkdir(parents=True, exist_ok=True)

    beacon_out = args.export_beacon or (args.out / "beacon_monitor_60fps.mp4")
    export_monitor_beacon_video(beacon_out, duration_s=6.0, fps=60)
    console.print(f"[green]Exported 60fps monitor optical beacon video:[/green] {beacon_out}")

    if args.video is not None:
        st, _, snap = analyze_real_240fps_video(args.video, sla_p95_ms=args.sla_ms)
        if snap is not None:
            cv2.imwrite(str(args.out / "real_capture_annotated.jpg"), snap)
        (args.out / "latency_report.json").write_text(json.dumps(asdict(st), indent=2), encoding="utf-8")
        console.print(st)
        return 0

    # Default: Run full automated dual-firmware regression bench (v1.4.2 vs v1.5.0-rc1)
    base_st, base_s, snap_base = simulate_240fps_bench_run(
        label="FW v1.4.2 (Baseline)",
        base_pipeline_delay_ms=82.0,
        jitter_std_ms=4.5,
        buffer_spike_ms=0.0,
        sla_p95_ms=args.sla_ms,
        seed=10,
    )
    cand_st, cand_s, _ = simulate_240fps_bench_run(
        label="FW v1.5.0-rc1 (Candidate)",
        base_pipeline_delay_ms=128.0,
        jitter_std_ms=7.0,
        buffer_spike_ms=65.0,
        sla_p95_ms=args.sla_ms,
        seed=22,
    )

    chart = build_latency_dashboard(args.out, base_st, base_s, cand_st, cand_s, snap_base)
    report = {
        "sla_p95_limit_ms": args.sla_ms,
        "baseline": asdict(base_st),
        "candidate": asdict(cand_st),
        "delta_mean_ms": round(cand_st.mean_ms - base_st.mean_ms, 1),
        "delta_p95_ms": round(cand_st.p95_ms - base_st.p95_ms, 1),
        "release_verdict": "PASS" if cand_st.passed_sla else "FAIL_REGRESSION",
        "dashboard": str(chart),
        "beacon_mp4": str(beacon_out),
    }
    report_path = args.out / "latency_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    tbl = Table(title="240fps Glass-to-Glass Video Latency Regression Gate")
    tbl.add_column("Firmware Build", style="bold")
    tbl.add_column("Valid / Torn Frames", justify="right")
    tbl.add_column("P50 (ms)", justify="right")
    tbl.add_column("Mean (ms)", justify="right")
    tbl.add_column("P95 (ms)", justify="right")
    tbl.add_column("Max (ms)", justify="right")
    tbl.add_column("SLA Verdict")
    for st in (base_st, cand_st):
        verdict = "[bold green]PASS[/bold green]" if st.passed_sla else "[bold red]FAIL (REGRESSION)[/bold red]"
        tbl.add_row(
            st.label,
            f"{st.frames_valid} / {st.torn_or_ambiguous_frames}",
            f"{st.p50_ms:.1f}",
            f"{st.mean_ms:.1f}",
            f"{st.p95_ms:.1f}",
            f"{st.max_ms:.1f}",
            verdict,
        )
    console.print(tbl)
    console.print(f"Saved dashboard: {chart}")
    console.print(f"Saved JSON report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
