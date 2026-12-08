#!/usr/bin/env python3
"""Generate a clean macOS AppIcon.icns for Emacs Speech Helper.

Uses only the Python standard library plus macOS built-in `sips` and `iconutil`.
No third-party pip packages are required.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

# Standard macOS .iconset entries: (filename, pixel_size)
ICONSET_SIZES: list[tuple[str, int]] = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
]


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _write_rgba_png(path: pathlib.Path, width: int, height: int, rows: list[bytes]) -> None:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    raw = b"".join(b"\x00" + row for row in rows)
    idat = zlib.compress(raw, level=6)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if x <= edge0:
        return 0.0
    if x >= edge1:
        return 1.0
    t = (x - edge0) / (edge1 - edge0)
    return t * t * (3.0 - 2.0 * t)


def _clamp_u8(val: float) -> int:
    if val <= 0.0:
        return 0
    if val >= 255.0:
        return 255
    return int(val + 0.5)


def _render_master_icon(size: int = 512) -> list[bytes]:
    """Render an anti-aliased macOS squircle icon with an acoustic waveform emblem."""
    # macOS icon grid leaves ~9% inset padding around the squircle silhouette.
    half = size * 0.5
    bound = size * 0.415
    exp_n = 4.6  # Continuous superellipse approximating Apple's squircle curve
    inv_bound = 1.0 / bound
    aa_px = 1.6

    # 5 symmetric rounded-capsule soundwave bars centered in the squircle
    # Each bar: (center_x_norm, half_width_norm, half_height_norm)
    bars = [
        (-0.46, 0.068, 0.17),
        (-0.23, 0.068, 0.34),
        (0.00, 0.072, 0.48),
        (0.23, 0.068, 0.34),
        (0.46, 0.068, 0.17),
    ]
    bar_coords = [
        (half + cx * bound, hw * bound, hh * bound) for (cx, hw, hh) in bars
    ]

    # Precompute X coordinates & |dx/bound|^n for fast row generation
    xs = [x + 0.5 - half for x in range(size)]
    x_abs_pow = [abs(dx * inv_bound) ** exp_n for dx in xs]

    rows: list[bytes] = []
    for y in range(size):
        dy = y + 0.5 - half
        y_pow = abs(dy * inv_bound) ** exp_n
        row = bytearray(size * 4)
        ty = y / (size - 1)

        # Pre-filter bars that could overlap this Y row (including shadow & AA margin)
        active_bars = []
        for bx, bhw, bhh in bar_coords:
            cap_r = bhw
            seg_hh = max(0.0, bhh - cap_r)
            if abs(dy) <= bhh + 14.0:
                active_bars.append((bx, bhw, seg_hh, cap_r))

        offset = 0
        for x in range(size):
            dx = xs[x]
            # Approximate signed distance to superellipse boundary in pixels
            s_val = x_abs_pow[x] + y_pow
            if s_val > 1.22:
                offset += 4
                continue

            if s_val > 0.0:
                dist_norm = (s_val ** (1.0 / exp_n)) - 1.0
            else:
                dist_norm = -1.0
            dist_px = dist_norm * bound

            alpha_bg = 1.0 - _smoothstep(-aa_px * 0.5, aa_px * 0.5, dist_px)
            if alpha_bg <= 0.0:
                offset += 4
                continue

            # Deep indigo (#1A1F4B) -> ocean teal (#0F768C) diagonal gradient
            tx = x / (size - 1)
            g = 0.45 * tx + 0.55 * ty
            r = 24.0 + (16.0 - 24.0) * g
            gr = 31.0 + (122.0 - 31.0) * g
            b = 74.0 + (146.0 - 74.0) * g

            # Subtle radial luminance bloom in the upper-left interior
            rx = (dx + bound * 0.28) * inv_bound
            ry = (dy + bound * 0.34) * inv_bound
            bloom = max(0.0, 1.0 - math.hypot(rx, ry) * 0.92)
            bloom_sq = bloom * bloom
            r += 26.0 * bloom_sq
            gr += 54.0 * bloom_sq
            b += 62.0 * bloom_sq

            # Crisp 1.5px inner rim highlight along the squircle edge
            rim = _smoothstep(-4.0, -1.2, dist_px) * (1.0 - _smoothstep(-1.2, 0.5, dist_px))
            if rim > 0.0:
                rim_strength = 0.22 * (1.0 - 0.5 * ty) * rim
                r = r * (1.0 - rim_strength) + 215.0 * rim_strength
                gr = gr * (1.0 - rim_strength) + 245.0 * rim_strength
                b = b * (1.0 - rim_strength) + 255.0 * rim_strength

            # Composite soundwave capsule bars with subtle drop shadow
            if active_bars:
                px_x = x + 0.5
                shadow_cov = 0.0
                fg_cov = 0.0
                for bx, bhw, seg_hh, cap_r in active_bars:
                    ddx = px_x - bx
                    if abs(ddx) > cap_r + 12.0:
                        continue
                    # Soft downward shadow
                    sdy = dy - 5.0
                    clamped_sdy = max(-seg_hh, min(seg_hh, sdy))
                    sdist = math.hypot(ddx, sdy - clamped_sdy) - cap_r
                    if sdist < 8.0:
                        sc = (1.0 - _smoothstep(-1.0, 7.5, sdist)) * 0.24
                        if sc > shadow_cov:
                            shadow_cov = sc

                    # Foreground capsule signed distance
                    clamped_dy = max(-seg_hh, min(seg_hh, dy))
                    fdist = math.hypot(ddx, dy - clamped_dy) - cap_r
                    if fdist < aa_px:
                        fc = 1.0 - _smoothstep(-aa_px * 0.5, aa_px * 0.5, fdist)
                        if fc > fg_cov:
                            fg_cov = fc

                if shadow_cov > 0.0:
                    inv_s = 1.0 - shadow_cov
                    r *= inv_s
                    gr *= inv_s
                    b *= inv_s

                if fg_cov > 0.0:
                    # Bright crisp white -> pale ice-cyan vertical gradient on bars
                    bt = max(0.0, min(1.0, (dy + bound * 0.5) / bound))
                    fr = 250.0 - 42.0 * bt
                    fgr = 253.0 - 8.0 * bt
                    fb = 255.0
                    inv_f = 1.0 - fg_cov
                    r = r * inv_f + fr * fg_cov
                    gr = gr * inv_f + fgr * fg_cov
                    b = b * inv_f + fb * fg_cov

            row[offset] = _clamp_u8(r)
            row[offset + 1] = _clamp_u8(gr)
            row[offset + 2] = _clamp_u8(b)
            row[offset + 3] = _clamp_u8(alpha_bg * 255.0)
            offset += 4

        rows.append(bytes(row))
    return rows


def build_icns(output_path: pathlib.Path, master_size: int = 512) -> None:
    for tool in ("sips", "iconutil"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"Required macOS tool '{tool}' not found in PATH")

    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="emacs-speech-icon-", suffix=".noindex") as tmp:
        tmp_dir = pathlib.Path(tmp)
        master_png = tmp_dir / "master.png"
        iconset_dir = tmp_dir / "AppIcon.iconset"
        iconset_dir.mkdir(parents=True, exist_ok=True)

        rows = _render_master_icon(size=master_size)
        _write_rgba_png(master_png, master_size, master_size, rows)

        for filename, px in ICONSET_SIZES:
            target = iconset_dir / filename
            if px == master_size:
                shutil.copy2(master_png, target)
            else:
                subprocess.run(
                    [
                        "sips",
                        "-z",
                        str(px),
                        str(px),
                        str(master_png),
                        "--out",
                        str(target),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )

        tmp_icns = tmp_dir / "AppIcon.icns"
        subprocess.run(
            ["iconutil", "-c", "icns", str(iconset_dir), "-o", str(tmp_icns)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        shutil.move(str(tmp_icns), str(output_path))


def main(argv: list[str] | None = None) -> int:
    default_out = pathlib.Path(__file__).resolve().parent / "AppIcon.icns"
    parser = argparse.ArgumentParser(
        description="Generate macOS AppIcon.icns for Emacs Speech Helper."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=pathlib.Path,
        default=default_out,
        help=f"Output .icns path (default: {default_out})",
    )
    parser.add_argument(
        "--master-size",
        type=int,
        default=512,
        choices=(256, 512, 1024),
        help="Master raster size before sips scaling (default: 512)",
    )
    args = parser.parse_args(argv)
    build_icns(args.output, master_size=args.master_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
