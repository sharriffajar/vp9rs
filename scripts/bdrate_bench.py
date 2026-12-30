#!/usr/bin/env python3
"""4-point Bjøntegaard Delta Rate (BD-Rate) harness for vp9rs Lock #2 (R-D efficiency).

Usage example:
  python3 scripts/bdrate_bench.py \
      --yuv /tmp/park_joy_96f.yuv --width 1920 --height 1080 --fps 50 --frames 96 \
      --label quality_baseline --preset quality --save-json /tmp/bdrate_quality_base.json

  python3 scripts/bdrate_bench.py \
      --yuv /tmp/park_joy_96f.yuv --width 1920 --height 1080 --fps 50 --frames 96 \
      --label libvpx_c8 --engine libvpx --save-json /tmp/bdrate_libvpx_c8.json

  python3 scripts/bdrate_bench.py \
      --yuv /tmp/park_joy_96f.yuv --width 1920 --height 1080 --fps 50 --frames 96 \
      --label exp_subpel --preset quality --extra-args "--subpel" \
      --compare /tmp/bdrate_quality_base.json --compare /tmp/bdrate_libvpx_c8.json
"""

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time


def _gauss_solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        if abs(m[col][col]) < 1e-18:
            raise ValueError("singular matrix in BD-Rate polyfit")
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / m[i][i]
    return x


def _polyfit_deg3(xs, ys):
    """Exact least-squares degree-3 polynomial fit (no numpy dependency)."""
    deg = min(3, len(xs) - 1)
    n = deg + 1
    ata = [[0.0] * n for _ in range(n)]
    aty = [0.0] * n
    for x, y in zip(xs, ys):
        pw = [x ** k for k in range(n)]
        for i in range(n):
            aty[i] += pw[i] * y
            for j in range(n):
                ata[i][j] += pw[i] * pw[j]
    return _gauss_solve(ata, aty)


def _polyint_eval(coeffs, x):
    return sum(c * (x ** (i + 1)) / (i + 1) for i, c in enumerate(coeffs))


def bd_rate(ref_points, test_points):
    """Compute BD-Rate (%) of test vs ref. Negative = test is BETTER (smaller bitrate at same PSNR).

    Each point is (bytes_or_kbps, psnr_db).
    """
    r_sorted = sorted(ref_points, key=lambda p: p[1])
    t_sorted = sorted(test_points, key=lambda p: p[1])
    lr1 = [math.log(max(p[0], 1e-9)) for p in r_sorted]
    psnr1 = [p[1] for p in r_sorted]
    lr2 = [math.log(max(p[0], 1e-9)) for p in t_sorted]
    psnr2 = [p[1] for p in t_sorted]

    lo = max(min(psnr1), min(psnr2))
    hi = min(max(psnr1), max(psnr2))
    if hi <= lo:
        return float("nan")

    p1 = _polyfit_deg3(psnr1, lr1)
    p2 = _polyfit_deg3(psnr2, lr2)
    int1 = _polyint_eval(p1, hi) - _polyint_eval(p1, lo)
    int2 = _polyint_eval(p2, hi) - _polyint_eval(p2, lo)
    avg_diff = (int2 - int1) / (hi - lo)
    return (math.exp(avg_diff) - 1.0) * 100.0


def run_cmd(cmd, check=True, capture=True):
    return subprocess.run(cmd, check=check, text=True, capture_output=capture)


def decode_and_measure(webm_path, ref_yuv, width, height, fps, dec_yuv):
    ff_res = run_cmd(["ffmpeg", "-v", "error", "-i", webm_path, "-f", "null", "-"], check=False)
    ff_err = 0 if ff_res.returncode == 0 and not ff_res.stderr.strip() else 1

    vpx_res = run_cmd(
        ["ffmpeg", "-v", "error", "-c:v", "libvpx-vp9", "-i", webm_path, "-f", "null", "-"],
        check=False,
    )
    vpx_err = 0 if vpx_res.returncode == 0 and not vpx_res.stderr.strip() else 1

    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", webm_path, "-pix_fmt", "yuv420p", dec_yuv])
    met = run_cmd(
        [
            "ffmpeg",
            "-v",
            "info",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}", "-r", str(fps), "-i", dec_yuv,
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}", "-r", str(fps), "-i", ref_yuv,
            "-lavfi", "[0:v][1:v]ssim;[0:v][1:v]psnr",
            "-f", "null", "-",
        ],
        check=False,
    )
    text = met.stdout + "\n" + met.stderr
    m_ssim = re.search(r"SSIM .*?All:([0-9.]+)", text)
    m_psnr = re.search(r"PSNR .*?average:([0-9.]+|inf)", text)
    ssim = float(m_ssim.group(1)) if m_ssim else 0.0
    psnr = float(m_psnr.group(1)) if m_psnr else 0.0
    return ff_err, vpx_err, ssim, psnr


def main():
    ap = argparse.ArgumentParser(description="4-point BD-Rate benchmark harness for vp9rs Lock #2")
    ap.add_argument("--yuv", required=True, help="Raw yuv420p anchor file")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--frames", type=int, default=96, help="Frame count (90-100 recommended for GOP 60)")
    ap.add_argument("--label", required=True, help="Run label")
    ap.add_argument("--engine", choices=["vp9rs", "libvpx"], default="vp9rs")
    ap.add_argument("--preset", default="quality")
    ap.add_argument("--q-list", default="64,96,128,160", help="Comma-separated q_idx list for vp9rs")
    ap.add_argument("--crf-list", default="24,30,36,42", help="Comma-separated crf list for libvpx")
    ap.add_argument("--extra-args", default="", help="Extra CLI args passed to ffths-run encode-webm")
    ap.add_argument("--ffths-run", default="/root/ffths/crates/ffths-run/target/release/ffths-run")
    ap.add_argument("--save-json", default="")
    ap.add_argument("--compare", action="append", default=[], help="Baseline JSON path(s) to compute BD-Rate against")
    ap.add_argument("--libvpx-cpu-used", type=int, default=8)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()

    if args.engine == "vp9rs" and not os.path.exists(args.ffths_run):
        raise SystemExit(f"ffths-run binary not found at {args.ffths_run}")

    frame_bytes = args.width * args.height * 3 // 2
    expected_bytes = frame_bytes * args.frames

    with tempfile.TemporaryDirectory(prefix="vp9rs_bdrate_") as tmp:
        slice_yuv = os.path.join(tmp, "anchor.yuv")
        with open(args.yuv, "rb") as src, open(slice_yuv, "wb") as dst:
            data = src.read(expected_bytes)
            if len(data) < expected_bytes:
                raise SystemExit(f"anchor yuv too short: got {len(data)} bytes, need {expected_bytes}")
            dst.write(data)

        dec_yuv = os.path.join(tmp, "dec.yuv")
        results = []
        points = [int(x.strip()) for x in (args.q_list if args.engine == "vp9rs" else args.crf_list).split(",")]
        extra = shlex.split(args.extra_args) if args.extra_args else []

        print(f"=== BD-Rate Run: {args.label} (engine={args.engine}, {args.width}x{args.height}@{args.fps}, {args.frames}f) ===")
        for pt in points:
            out_webm = os.path.join(tmp, f"out_{pt}.webm")
            t0 = time.monotonic()
            if args.engine == "vp9rs":
                cmd = [
                    args.ffths_run, "encode-webm", slice_yuv, out_webm,
                    "--width", str(args.width), "--height", str(args.height),
                    "--fps", str(args.fps),
                    "--preset", args.preset,
                    "--qindex", str(pt),
                    "-q",
                ] + extra
            else:
                cmd = [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "rawvideo", "-pix_fmt", "yuv420p",
                    "-s", f"{args.width}x{args.height}", "-r", str(args.fps),
                    "-i", slice_yuv,
                    "-c:v", "libvpx-vp9",
                    "-crf", str(pt), "-b:v", "0",
                    "-g", "60",
                    "-cpu-used", str(args.libvpx_cpu_used),
                    "-threads", str(args.threads),
                    out_webm,
                ]
            run_cmd(cmd)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            size_bytes = os.path.getsize(out_webm)
            kbps = (size_bytes * 8.0) / (args.frames / args.fps) / 1000.0
            ff_err, vpx_err, ssim, psnr = decode_and_measure(
                out_webm, slice_yuv, args.width, args.height, args.fps, dec_yuv
            )
            fps_enc = args.frames / (elapsed_ms / 1000.0)
            row = {
                "param": pt,
                "bytes": size_bytes,
                "kbps": round(kbps, 2),
                "ssim": ssim,
                "psnr": psnr,
                "ms": round(elapsed_ms, 1),
                "fps": round(fps_enc, 2),
                "ff_err": ff_err,
                "vpx_err": vpx_err,
            }
            results.append(row)
            print(
                f"  q/crf={pt:<3}  bytes={size_bytes:>10}  kbps={kbps:>9.1f}  "
                f"PSNR={psnr:>6.3f} dB  SSIM={ssim:.5f}  "
                f"{elapsed_ms:>7.1f} ms ({fps_enc:>5.1f} fps)  ff_err={ff_err} vpx_err={vpx_err}"
            )
            if ff_err != 0 or vpx_err != 0:
                print("ERROR: Lock #1 violation (decode error detected)!", file=sys.stderr)
                sys.exit(2)

        payload = {
            "label": args.label,
            "engine": args.engine,
            "preset": args.preset,
            "extra_args": args.extra_args,
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
            "frames": args.frames,
            "points": results,
        }

        if args.save_json:
            with open(args.save_json, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            print(f"Saved: {args.save_json}")

        cur_curve = [(r["kbps"], r["psnr"]) for r in results]
        for ref_path in args.compare:
            with open(ref_path, "r", encoding="utf-8") as f:
                ref = json.load(f)
            ref_curve = [(r["kbps"], r["psnr"]) for r in ref["points"]]
            bdr = bd_rate(ref_curve, cur_curve)
            print(f"  BD-Rate vs '{ref['label']}': {bdr:+.2f}%  (negative = better)")


if __name__ == "__main__":
    main()
