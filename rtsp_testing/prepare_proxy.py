#!/usr/bin/env python3
"""
Prepare Streamable H.264 Proxies from Raw Drone Cinema Footage
==============================================================
Inspects the source video (e.g., rtsp/test_footage.mov — 12.2 GB 8K60 16-bit
Linear Bayer Apple ProRes RAW from DJI Inspire 3) and generates:
  1. clean_proxy.mp4 : Properly white-balanced, Rec.709 gamma-graded 1280x536
                       30fps 4.0 Mbps H.264 streamable proxy (0 B-frames, 1s GOP,
                       stitchable=1) for real-time RTSP streaming.
                       Includes a zero-copy QuickTime `prrf` sector-padding
                       stripper so all 1,944 frames (32.40s) of DJI Inspire 3
                       ProRes RAW decode cleanly in FFmpeg without truncating at 2 frames!
  2. chaos_proxy.mp4 : Deterministic fault-injection reel built from clean_proxy.mp4
                       with stitchable SPS/PPS headers containing ground-truth
                       frozen frames, black frames, solid gray frames, severe
                       macroblocking + bitrate collapse (4 Mbps -> ~130 kbps),
                       defocus blur, and solar overexposure.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple


def find_binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for candidate in (f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}"):
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError(f"Required binary '{name}' not found in PATH or /opt/homebrew/bin.")


def probe_video(input_path: Path) -> Dict:
    ffprobe = find_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(input_path),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(res.stdout)


def _find_top_level_moov(input_path: Path) -> Tuple[bytes, bytes]:
    """Return (ftyp_bytes, moov_bytes) from a QuickTime/MOV container."""
    sz = os.path.getsize(input_path)
    ftyp = b""
    with input_path.open("rb") as f:
        pos = 0
        while pos + 8 <= sz:
            f.seek(pos)
            hdr = f.read(16)
            if len(hdr) < 8:
                break
            alen, atype = struct.unpack(">I4s", hdr[:8])
            if alen == 1:
                alen = struct.unpack(">Q", hdr[8:16])[0]
            elif alen == 0:
                alen = sz - pos
            if atype == b"ftyp":
                f.seek(pos)
                ftyp = f.read(alen)
            elif atype == b"moov":
                f.seek(pos)
                return ftyp, f.read(alen)
            if alen < 8:
                break
            pos += alen
    raise RuntimeError(f"Could not locate 'moov' atom in {input_path}")


def _stream_dji_prores_raw_30fps_to_ffmpeg(input_path: Path, clean_out: Path, vf: str) -> None:
    """
    DJI Inspire 3 ProRes RAW (.mov) pads each 'prrf' frame up to a 512-byte SSD
    sector boundary in stsz (+200..450 zero bytes), which causes FFmpeg's MOV/prrf
    parser to stop after 2 packets. We parse co64 offsets from trak 0, read each
    frame's exact 4-byte 'prrf' size, synthesize a clean faststart 30fps single-track
    MOV stream in memory, and pipe all 972 frames (32.4s) straight into FFmpeg with
    zero temporary disk usage.
    """
    ffmpeg = find_binary("ffmpeg")
    ftyp, moov = _find_top_level_moov(input_path)
    if not ftyp:
        ftyp = struct.pack(">I4s4sI4s", 20, b"ftyp", b"qt  ", 512, b"qt  ")

    mvhd_len = struct.unpack(">I", moov[8:12])[0]
    mvhd = bytes(moov[8 : 8 + mvhd_len])
    trak0_pos = 8 + mvhd_len
    trak0_len = struct.unpack(">I", moov[trak0_pos : trak0_pos + 4])[0]
    trak0 = bytearray(moov[trak0_pos : trak0_pos + trak0_len])

    p_sz = trak0.find(b"stsz") - 4
    sz_cnt = struct.unpack(">I", trak0[p_sz + 16 : p_sz + 20])[0]
    p_co = trak0.find(b"co64") - 4
    offs = struct.unpack(f">{sz_cnt}Q", trak0[p_co + 16 : p_co + 16 + sz_cnt * 8])

    # Decimate 60fps -> 30fps at container level (reads half the bytes, 2x faster!)
    indices = list(range(0, sz_cnt, 2))
    n_frames = len(indices)
    prrf_lens: List[int] = []
    with input_path.open("rb") as f:
        for idx in indices:
            f.seek(offs[idx])
            prrf_lens.append(struct.unpack(">I", f.read(4))[0])

    p_stsd = trak0.find(b"stsd") - 4
    stsd_len = struct.unpack(">I", trak0[p_stsd : p_stsd + 4])[0]
    stsd = bytes(trak0[p_stsd : p_stsd + stsd_len])
    stts = struct.pack(">I4sIIII", 24, b"stts", 0, 1, n_frames, 1)
    stsc = struct.pack(">I4sIIIII", 28, b"stsc", 0, 1, 1, 1, 1)
    stsz = struct.pack(">I4sIII", 20 + 4 * n_frames, b"stsz", 0, 0, n_frames) + b"".join(
        struct.pack(">I", pkt_len) for pkt_len in prrf_lens
    )

    def build_moov(chunk_offs: List[int]) -> bytes:
        co64 = struct.pack(">I4sII", 16 + 8 * n_frames, b"co64", 0, n_frames) + b"".join(
            struct.pack(">Q", o) for o in chunk_offs
        )
        stbl = (
            struct.pack(">I4s", 8 + len(stsd) + len(stts) + len(stsc) + len(stsz) + len(co64), b"stbl")
            + stsd
            + stts
            + stsc
            + stsz
            + co64
        )
        p_vmhd = trak0.find(b"vmhd") - 4
        p_stbl_old = trak0.find(b"stbl") - 4
        minf_prefix = bytes(trak0[p_vmhd:p_stbl_old]).replace(b" lru", b"url ")
        minf = struct.pack(">I4s", 8 + len(minf_prefix) + len(stbl), b"minf") + minf_prefix + stbl
        p_mdhd = trak0.find(b"mdhd") - 4
        p_minf_old = trak0.find(b"minf") - 4
        mdia_prefix = bytearray(trak0[p_mdhd:p_minf_old])
        struct.pack_into(">II", mdia_prefix, 20, 30, n_frames)
        mdia = struct.pack(">I4s", 8 + len(mdia_prefix) + len(minf), b"mdia") + bytes(mdia_prefix) + minf
        p_tkhd = trak0.find(b"tkhd") - 4
        tkhd_len = struct.unpack(">I", trak0[p_tkhd : p_tkhd + 4])[0]
        tkhd = bytes(trak0[p_tkhd : p_tkhd + tkhd_len])
        trak_new = struct.pack(">I4s", 8 + len(tkhd) + len(mdia), b"trak") + tkhd + mdia
        return struct.pack(">I4s", 8 + len(mvhd) + len(trak_new), b"moov") + mvhd + trak_new

    dummy_moov = build_moov([0] * n_frames)
    cur = len(ftyp) + len(dummy_moov) + 16
    real_offs: List[int] = []
    for pkt_len in prrf_lens:
        real_offs.append(cur)
        cur += pkt_len
    real_moov = build_moov(real_offs)
    mdat_hdr = struct.pack(">I4sQ", 1, b"mdat", 16 + sum(prrf_lens))

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "warning",
        "-y",
        "-threads",
        "0",
        "-f",
        "mov",
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-profile:v",
        "baseline",
        "-level:v",
        "3.1",
        "-b:v",
        "4000k",
        "-minrate",
        "3600k",
        "-maxrate",
        "4400k",
        "-bufsize",
        "4000k",
        "-x264-params",
        "stitchable=1:keyint=30:min-keyint=30:scenecut=0:bframes=0",
        str(clean_out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(ftyp + real_moov + mdat_hdr)
    with input_path.open("rb") as f:
        for idx, pkt_len in zip(indices, prrf_lens):
            f.seek(offs[idx])
            proc.stdin.write(f.read(pkt_len))
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg ProRes RAW proxy transcode failed with exit code {rc}")


def build_clean_proxy(input_path: Path, clean_out: Path, force: bool = False) -> Path:
    if clean_out.exists() and not force and clean_out.stat().st_size > 5_000_000:
        print(f"[prepare_proxy] Reusing existing clean proxy: {clean_out}")
        return clean_out

    ffmpeg = find_binary("ffmpeg")
    meta = probe_video(input_path)
    vstream = next(s for s in meta["streams"] if s.get("codec_type") == "video")
    codec = vstream.get("codec_name", "")
    pix_fmt = vstream.get("pix_fmt", "")

    clean_out.parent.mkdir(parents=True, exist_ok=True)

    if codec == "prores_raw":
        vf = (
            "scale=1280:536:flags=fast_bilinear,format=rgb48le,"
            "colorlevels=rimax=0.075:gimax=0.125:bimax=0.068,"
            "eq=gamma=2.1:saturation=0.85,format=yuv420p"
        )
        print(
            f"[prepare_proxy] Detected DJI/Apple ProRes RAW ({vstream.get('width')}x{vstream.get('height')}, "
            f"{pix_fmt}) — stripping sector padding & grading 32.4s to Rec.709 30fps H.264..."
        )
        _stream_dji_prores_raw_30fps_to_ffmpeg(input_path, clean_out, vf)
    else:
        vf = "fps=30,scale=1280:-2:flags=fast_bilinear,format=yuv420p"
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "warning", "-y", "-threads", "0",
            "-i", str(input_path), "-map", "0:v:0", "-an", "-vf", vf,
            "-c:v", "libx264", "-preset", "veryfast", "-profile:v", "baseline", "-level:v", "3.1",
            "-b:v", "4000k", "-minrate", "3600k", "-maxrate", "4400k", "-bufsize", "4000k",
            "-x264-params", "stitchable=1:keyint=30:min-keyint=30:scenecut=0:bframes=0",
            str(clean_out),
        ]
        subprocess.run(cmd, check=True)

    print(f"[prepare_proxy] Built clean H.264 proxy: {clean_out} ({clean_out.stat().st_size / 1e6:.2f} MB)")
    return clean_out


def build_chaos_proxy(clean_proxy: Path, chaos_out: Path, force: bool = False) -> Path:
    manifest_path = chaos_out.with_suffix(".manifest.json")
    if chaos_out.exists() and manifest_path.exists() and not force and chaos_out.stat().st_size > 2_000_000:
        print(f"[prepare_proxy] Reusing existing chaos proxy: {chaos_out}")
        return chaos_out

    ffmpeg = find_binary("ffmpeg")
    chaos_out.parent.mkdir(parents=True, exist_ok=True)

    common_x264 = [
        "-an",
        "-r",
        "30",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-profile:v",
        "baseline",
        "-level:v",
        "3.1",
    ]
    x264_gop = "stitchable=1:keyint=30:min-keyint=30:scenecut=0:bframes=0"

    schedule: List[Dict] = [
        {"start_s": 0.0, "end_s": 4.0, "type": "CLEAN", "note": "Normal 4.0 Mbps baseline"},
        {"start_s": 4.0, "end_s": 6.0, "type": "FROZEN_FRAME", "note": "Camera/encoder frame buffer stuck for 2.0s"},
        {"start_s": 6.0, "end_s": 8.0, "type": "CLEAN", "note": "Normal recovery"},
        {"start_s": 8.0, "end_s": 9.5, "type": "BLACK_FRAME", "note": "Sensor power dropout (pure black frames)"},
        {"start_s": 9.5, "end_s": 11.0, "type": "GRAY_FRAME", "note": "Digital VTX loss-of-signal neutral gray screen"},
        {"start_s": 11.0, "end_s": 13.5, "type": "CLEAN", "note": "Normal recovery"},
        {
            "start_s": 13.5,
            "end_s": 17.5,
            "type": "MACROBLOCKING+LOW_BITRATE",
            "note": "Severe 8x8/16x16 blockiness + bitrate collapse from 4000 kbps to ~130 kbps",
        },
        {"start_s": 17.5, "end_s": 20.0, "type": "CLEAN", "note": "Normal recovery"},
        {"start_s": 20.0, "end_s": 21.5, "type": "BLUR_DEFOCUS", "note": "Heavy optical / gimbal vibration defocus"},
        {"start_s": 21.5, "end_s": 23.0, "type": "OVEREXPOSED", "note": "Direct solar glare clipping sensor"},
        {
            "start_s": 23.0,
            "end_s": 32.0,
            "type": "NETWORK_FAULTS_WINDOW",
            "note": "Clean video carrying live RTP stall/lag (24.0-26.0s) and RTP packet loss/corruption (27.5-29.8s)",
        },
    ]

    with tempfile.TemporaryDirectory(prefix="rtsp_chaos_") as tmp:
        tmp_dir = Path(tmp)
        seg_files: List[Path] = []

        def enc_clean_slice(idx: int, ss: float, dur: float) -> Path:
            out = tmp_dir / f"seg_{idx:02d}.mp4"
            subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-ss", f"{ss:.2f}", "-t", f"{dur:.2f}", "-i", str(clean_proxy),
                    *common_x264, "-b:v", "4000k", "-minrate", "3600k", "-maxrate", "4400k", "-bufsize", "4000k",
                    "-x264-params", x264_gop, str(out),
                ],
                check=True,
            )
            return out

        seg_files.append(enc_clean_slice(0, 0.0, 4.0))

        # 1: 4..6s FROZEN_FRAME
        f_freeze = tmp_dir / "seg_01.mp4"
        still_png = tmp_dir / "freeze_frame.png"
        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-ss", "4.0", "-i", str(clean_proxy), "-frames:v", "1", "-update", "1", str(still_png),
            ],
            check=True,
        )
        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-loop", "1", "-t", "2.0", "-framerate", "30", "-i", str(still_png),
                *common_x264, "-b:v", "3600k", "-minrate", "3600k", "-maxrate", "3600k", "-bufsize", "3600k",
                "-x264-params", f"{x264_gop}:nal-hrd=cbr:filler=1", str(f_freeze),
            ],
            check=True,
        )
        seg_files.append(f_freeze)

        seg_files.append(enc_clean_slice(2, 6.0, 2.0))

        # 3: 8..9.5s BLACK_FRAME (CBR filler keeps wire bitrate healthy so LOW_BITRATE does not false-trigger)
        f_black = tmp_dir / "seg_03.mp4"
        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=1280x536:r=30:d=1.5",
                *common_x264, "-b:v", "3000k", "-minrate", "3000k", "-maxrate", "3000k", "-bufsize", "3000k",
                "-x264-params", f"{x264_gop}:nal-hrd=cbr:filler=1", str(f_black),
            ],
            check=True,
        )
        seg_files.append(f_black)

        # 4: 9.5..11.0s GRAY_FRAME (CBR filler keeps wire bitrate healthy)
        f_gray = tmp_dir / "seg_04.mp4"
        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=0x808080:s=1280x536:r=30:d=1.5",
                *common_x264, "-b:v", "3000k", "-minrate", "3000k", "-maxrate", "3000k", "-bufsize", "3000k",
                "-x264-params", f"{x264_gop}:nal-hrd=cbr:filler=1", str(f_gray),
            ],
            check=True,
        )
        seg_files.append(f_gray)

        seg_files.append(enc_clean_slice(5, 11.0, 2.5))

        # 6: 13.5..17.5s MACROBLOCKING + LOW_BITRATE (~130 kbps + 16x16 block quantization)
        f_block = tmp_dir / "seg_06.mp4"
        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-ss", "13.5", "-t", "4.0", "-i", str(clean_proxy),
                "-vf", "scale=80:34:flags=neighbor,scale=1280:536:flags=neighbor",
                *common_x264, "-b:v", "130k", "-maxrate", "150k", "-bufsize", "150k",
                "-x264-params", f"{x264_gop}:qpmin=44:qpmax=51", str(f_block),
            ],
            check=True,
        )
        seg_files.append(f_block)

        seg_files.append(enc_clean_slice(7, 17.5, 2.5))

        # 8: 20.0..21.5s BLUR_DEFOCUS
        f_blur = tmp_dir / "seg_08.mp4"
        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-ss", "20.0", "-t", "1.5", "-i", str(clean_proxy),
                "-vf", "gblur=sigma=16",
                *common_x264, "-b:v", "3800k", "-minrate", "3800k", "-maxrate", "3800k", "-bufsize", "3800k",
                "-x264-params", f"{x264_gop}:nal-hrd=cbr:filler=1", str(f_blur),
            ],
            check=True,
        )
        seg_files.append(f_blur)

        # 9: 21.5..23.0s OVEREXPOSED
        f_over = tmp_dir / "seg_09.mp4"
        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-ss", "21.5", "-t", "1.5", "-i", str(clean_proxy),
                "-vf", "eq=brightness=0.75:contrast=2.4",
                *common_x264, "-b:v", "3800k", "-minrate", "3800k", "-maxrate", "3800k", "-bufsize", "3800k",
                "-x264-params", f"{x264_gop}:nal-hrd=cbr:filler=1", str(f_over),
            ],
            check=True,
        )
        seg_files.append(f_over)

        # 10: 23.0..32.0s clean visual carrier for live RTP lag & packet-loss injection
        seg_files.append(enc_clean_slice(10, 23.0, 9.0))

        concat_txt = tmp_dir / "concat.txt"
        concat_txt.write_text("".join(f"file '{p}'\n" for p in seg_files), encoding="utf-8")

        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                "-c", "copy", str(chaos_out),
            ],
            check=True,
        )

    manifest_path.write_text(json.dumps({"duration_s": 32.0, "fault_schedule": schedule}, indent=2), encoding="utf-8")
    print(f"[prepare_proxy] Built fault-injected chaos proxy: {chaos_out} ({chaos_out.stat().st_size / 1e6:.2f} MB)")
    return chaos_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare H.264 RTSP proxies from raw drone video footage.")
    parser.add_argument("--input", type=Path, default=Path("rtsp/test_footage.mov"), help="Source video footage path.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/rtsp/proxies"), help="Output proxy directory.")
    parser.add_argument("--force", action="store_true", help="Force rebuild even if cached proxies exist.")
    args = parser.parse_args()

    clean = build_clean_proxy(args.input, args.out_dir / "clean_proxy.mp4", force=args.force)
    build_chaos_proxy(clean, args.out_dir / "chaos_proxy.mp4", force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
