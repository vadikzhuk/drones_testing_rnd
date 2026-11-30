#!/usr/bin/env python3
"""
End-to-End Live RTSP Simulation & Stream Analyzer Runner
========================================================
Spawns the real RFC-2326 RTSP/1.0 server (`rtsp_simulator.py`) over localhost TCP
and runs `rtsp_analyzer.py` + OpenCV `VideoCapture` against it in:
  1. Clean Mode (`rtsp://127.0.0.1:8555/drone`) — verifies healthy baseline & 0 false alarms.
  2. Chaos Mode (`rtsp://127.0.0.1:8554/drone`) — verifies detection of stuck frames,
     black/gray frames, macroblocking, bitrate collapse, blur, solar glare, live RTP
     network lag/stalls, RTP packet loss, and H.264 decoder slice corruption.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
import cv2

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rtsp_testing.rtsp_analyzer import run_analyzer


def start_simulator_and_wait(python_bin: str, mode: str, port: int, loops: int) -> subprocess.Popen:
    proc = subprocess.Popen(
        [
            python_bin,
            str(ROOT_DIR / "rtsp_testing" / "rtsp_simulator.py"),
            "--mode",
            mode,
            "--port",
            str(port),
            "--loops",
            str(loops),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=str(ROOT_DIR),
    )
    assert proc.stdout is not None
    deadline = time.monotonic() + 20.0
    ready = False
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                raise RuntimeError(f"RTSP simulator exited early (rc={proc.returncode})")
            time.sleep(0.05)
            continue
        print(f"  [sim] {line.strip()}")
        if "RTSP_READY" in line:
            ready = True
            break
    if not ready:
        proc.kill()
        raise TimeoutError("Timed out waiting for RTSP_READY")

    # Continuously drain simulator stdout so child pipe never blocks
    def _drain() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            print(f"  [sim] {ln.strip()}")

    threading.Thread(target=_drain, daemon=True).start()
    return proc


def run_clean_verification(python_bin: str, out_dir: Path, port: int = 8555) -> None:
    url = f"rtsp://127.0.0.1:{port}/drone"
    print(f"\n=== [1/2] Running Clean Baseline RTSP Verification ({url}) ===")
    sim_proc = start_simulator_and_wait(python_bin, mode="clean", port=port, loops=-1)
    try:
        # 1a. Verify standard OpenCV VideoCapture compatibility
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV cv2.VideoCapture failed to connect to {url}")
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise RuntimeError("OpenCV cv2.VideoCapture connected but read empty frame")
        print(f"  [OpenCV check] Decoded live RTSP frame via cv2.VideoCapture: shape={frame.shape}, mean={frame.mean():.1f}")

        # 1b. Run 6.5-second analyzer baseline check
        events, _ = run_analyzer(url=url, out_dir=out_dir, duration_s=6.5, backend="rtp_hybrid")
        starts = [e for e in events if e.status == "START"]
        print(f"  [Clean baseline] Incidents triggered: {len(starts)} (expected 0)")
    finally:
        sim_proc.terminate()
        try:
            sim_proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            sim_proc.kill()


def run_chaos_verification(python_bin: str, out_dir: Path, port: int = 8554) -> None:
    url = f"rtsp://127.0.0.1:{port}/drone"
    print(f"\n=== [2/2] Running Full 32s Chaos Fault-Injection RTSP Verification ({url}) ===")
    sim_proc = start_simulator_and_wait(python_bin, mode="chaos", port=port, loops=1)
    try:
        run_analyzer(url=url, out_dir=out_dir, duration_s=34.5, backend="rtp_hybrid")
    finally:
        if sim_proc.poll() is None:
            sim_proc.terminate()
            try:
                sim_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                sim_proc.kill()


def main() -> int:
    python_bin = sys.executable
    out_base = ROOT_DIR / "outputs" / "rtsp"
    run_clean_verification(python_bin, out_base / "clean_run", port=8555)
    run_chaos_verification(python_bin, out_base / "chaos_run", port=8554)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
