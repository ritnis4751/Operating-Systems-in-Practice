"""v9: thkcs_master(team3) aruco_detector/depth_fusion.py를 그대로 옮김 (깊이로 마커 거리 보정 + 평면/크기 가짜 거르기).

원본 설명:

Given an aligned stereo/RGB-D depth frame (32FC1 meters from Gazebo, 16UC1 mm from OAK-D,
or ROS `compressedDepth`), this module samples the interior of each detected ArUco quad to:

  1. Reject non-planar phantoms (`depth_nonplanar`): a real flat marker sits on one plane,
     whereas a false decode spanning chair legs or desk edges has a large depth jump across
     the quad interior.
  2. Reject wrong-size phantoms (`depth_size`): at measured depth Z, the quad's physical edge
     is `Z * side_px / fx`. A 35 cm desk rectangle decoded as an ArUco ID fails immediately on
     frame 1 without waiting for robot motion / triangulation.
  3. Replace noisy monocular PnP translation with the depth-anchored 3D center along the quad's
     optical ray, eliminating `marker_size_m` scaling error and O(range^2) monocular depth error.

When depth is absent, stale, or invalid on a quad (too close / reflective surface), every caller
falls back cleanly to monocular PnP.
"""
from __future__ import annotations

import math
import struct

import cv2
import numpy as np


def decode_depth_raw(data, width: int, height: int, encoding: str) -> np.ndarray | None:
    """Decode raw `sensor_msgs/Image` depth payload to float32 meters (invalid -> NaN)."""
    enc = str(encoding or '').strip().lower()
    if width <= 0 or height <= 0:
        return None
    if enc in ('32fc1', '32f'):
        arr = np.frombuffer(data, dtype=np.float32)
        if arr.size < width * height:
            return None
        depth = arr[:width * height].reshape((height, width)).astype(np.float32, copy=True)
    elif enc in ('16uc1', 'mono16', '16u'):
        arr = np.frombuffer(data, dtype=np.uint16)
        if arr.size < width * height:
            return None
        raw = arr[:width * height].reshape((height, width))
        depth = raw.astype(np.float32) * 0.001
        depth[raw == 0] = np.nan
    else:
        return None
    bad = (~np.isfinite(depth)) | (depth <= 0.0)
    depth[bad] = np.nan
    return depth


def decode_depth_compressed(data, fmt: str = '') -> np.ndarray | None:
    """Decode ROS `compressedDepth` (`sensor_msgs/CompressedImage`) to float32 meters.

    Standard `compressed_depth_image_transport` prepends a 12-byte header
    `(int32 format, float32 quant_a, float32 quant_b)` before a 16-bit PNG.
    CRITICAL HARDWARE DETAIL (measured on OAK-D Pro, 2026-12-10): for `16UC1; compressedDepth png`,
    `depthParam` is unused and holds uninitialized stack bytes (e.g. denormal floats 6.1e-41 and
    9.3e-32, both > 0!). Only `32FC1` uses inverse-depth quantization; `16UC1` is always raw mm.
    Also tolerates bare PNG bytes without the 12-byte prefix.
    """
    raw_bytes = bytes(data)
    if len(raw_bytes) < 16:
        return None

    quant_a = quant_b = 0.0
    if raw_bytes[:8] == b'\x89PNG\r\n\x1a\n':
        png_bytes = raw_bytes
    else:
        _, quant_a, quant_b = struct.unpack('<iff', raw_bytes[:12])
        png_bytes = raw_bytes[12:]

    buf = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 2:
        return None

    fmt_low = str(fmt or '').lower()
    is_32fc1 = '32fc1' in fmt_low
    is_16uc1 = '16uc1' in fmt_low or 'mono16' in fmt_low

    if img.dtype == np.uint16:
        zero = img == 0
        use_inv_quant = (
            (is_32fc1 or not is_16uc1)
            and math.isfinite(quant_a) and math.isfinite(quant_b)
            and quant_a > 1e-3 and quant_b > 1e-3
        )
        if use_inv_quant:
            denom = img.astype(np.float32) - float(quant_b)
            depth = np.full(img.shape, np.nan, dtype=np.float32)
            ok = (~zero) & (denom > 1e-6)
            depth[ok] = float(quant_a) / denom[ok]
        else:
            depth = img.astype(np.float32) * 0.001
            depth[zero] = np.nan
    elif img.dtype == np.float32:
        depth = img.copy()
    else:
        return None

    depth[(~np.isfinite(depth)) | (depth <= 0.0)] = np.nan
    return depth


def evaluate_quad_depth(corners, rgb_shape: tuple[int, int], depth_m: np.ndarray,
                        camera_matrix: np.ndarray, marker_size_m: float,
                        depth_min_m: float = 0.30, depth_max_m: float = 3.8,
                        shrink: float = 0.45) -> dict | None:
    """Sample depth inside an ArUco quad and compute physical size, planarity, and 3D center.

    `corners`: (4, 2) RGB pixel coordinates `(u, v)`.
    `rgb_shape`: `(rgb_h, rgb_w)`.
    Returns None if fewer than 4 valid depth pixels fall inside the shrunk quad.
    """
    if depth_m is None or camera_matrix is None:
        return None
    pts = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    rgb_h, rgb_w = int(rgb_shape[0]), int(rgb_shape[1])
    dh, dw = depth_m.shape[:2]
    if rgb_h <= 0 or rgb_w <= 0 or dh <= 0 or dw <= 0:
        return None

    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    if fx <= 1e-6 or fy <= 1e-6:
        return None

    # Map RGB quad corners to depth pixel coordinates (handles mismatched resolutions like 720p/400p)
    sx, sy = dw / float(rgb_w), dh / float(rgb_h)
    dpts = np.column_stack([pts[:, 0] * sx, pts[:, 1] * sy])
    center_d = dpts.mean(axis=0)
    shrunk = center_d + float(shrink) * (dpts - center_d)

    u0 = max(0, int(math.floor(shrunk[:, 0].min())))
    u1 = min(dw, int(math.ceil(shrunk[:, 0].max())) + 1)
    v0 = max(0, int(math.floor(shrunk[:, 1].min())))
    v1 = min(dh, int(math.ceil(shrunk[:, 1].max())) + 1)
    if u1 <= u0 or v1 <= v0:
        return None

    mask = np.zeros((v1 - v0, u1 - u0), dtype=np.uint8)
    poly = np.round(shrunk - np.array([u0, v0])).astype(np.int32)
    cv2.fillConvexPoly(mask, poly, 1)
    patch = depth_m[v0:v1, u0:u1]
    vals = patch[mask == 1]
    vals = vals[np.isfinite(vals) & (vals >= depth_min_m) & (vals <= depth_max_m)]
    if vals.size < 4:
        return None

    z_med = float(np.median(vals))
    p10, p90 = np.percentile(vals, [10.0, 90.0])
    spread_m = float(p90 - p10)

    uc, vc = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    side_px = max(math.dist(pts[i], pts[(i + 1) % 4]) for i in range(4))
    implied_size_m = (z_med * side_px / fx) if side_px > 0.0 else 0.0
    size_ratio = (implied_size_m / float(marker_size_m)) if marker_size_m > 0.0 else 1.0

    tvec_cam = np.array([
        (uc - cx) * z_med / fx,
        (vc - cy) * z_med / fy,
        z_med,
    ], dtype=np.float64)
    return {
        'depth_m': z_med,
        'spread_m': spread_m,
        'implied_size_m': implied_size_m,
        'size_ratio': size_ratio,
        'tvec_cam': tvec_cam,
        'distance_m': float(np.linalg.norm(tvec_cam)),
        'n_valid': int(vals.size),
    }


def apply_depth_fusion(detections: list[dict], rgb_shape: tuple[int, int],
                       depth_m: np.ndarray | None, camera_matrix: np.ndarray | None,
                       marker_size_m: float, *,
                       depth_min_m: float = 0.30, depth_max_m: float = 3.8,
                       max_spread_m: float = 0.15, size_tol_rel: float = 0.0,
                       min_marker_size_m: float = 0.04, max_marker_size_m: float = 0.40,
                       drop_missing_depth: bool = False,
                       refine_pose: bool = True) -> tuple[list[dict], dict[str, int]]:
    """Filter phantoms and refine marker 3D poses using aligned depth.

    Returns `(kept_detections, rejected_counts)`. When `drop_missing_depth=False` (default),
    detections without valid depth pixels pass through untouched (monocular fallback). When
    `drop_missing_depth=True` (recommended when a live depth stream is active with variable
    marker sizes), out-of-range / NaN-depth quads are rejected as `depth_missing` instead of
    emitting unscaled monocular PnP ranges that could overwrite true depth-anchored poses.

    Because printed markers in a room may have different physical sizes (e.g. 5 cm, 10 cm, 20 cm),
    the default size gate enforces a plausible physical range `[min_marker_size_m, max_marker_size_m]`
    rather than requiring every marker to match a single `marker_size_m`. Setting `size_tol_rel > 0`
    additionally enforces `|implied_size_m / marker_size_m - 1| <= size_tol_rel`.
    """
    if depth_m is None or camera_matrix is None or not detections:
        return list(detections), {}

    kept: list[dict] = []
    rejected: dict[str, int] = {}
    for det in detections:
        corners = det.get('corners')
        if corners is None:
            kept.append(det)
            continue
        info = evaluate_quad_depth(
            corners, rgb_shape, depth_m, camera_matrix, marker_size_m,
            depth_min_m=depth_min_m, depth_max_m=depth_max_m,
        )
        if info is None:
            if drop_missing_depth:
                rejected['depth_missing'] = rejected.get('depth_missing', 0) + 1
                continue
            out = dict(det)
            out['depth_used'] = False
            kept.append(out)
            continue
        if max_spread_m > 0.0 and info['spread_m'] > max_spread_m:
            rejected['depth_nonplanar'] = rejected.get('depth_nonplanar', 0) + 1
            continue
        imp = info['implied_size_m']
        if ((min_marker_size_m > 0.0 and imp < min_marker_size_m)
                or (max_marker_size_m > 0.0 and imp > max_marker_size_m)):
            rejected['depth_size_range'] = rejected.get('depth_size_range', 0) + 1
            continue
        if size_tol_rel > 0.0 and marker_size_m > 0.0 and abs(info['size_ratio'] - 1.0) > size_tol_rel:
            rejected['depth_size'] = rejected.get('depth_size', 0) + 1
            continue
        out = dict(det)
        out['depth_used'] = True
        out['depth_m'] = info['depth_m']
        out['depth_spread_m'] = info['spread_m']
        out['depth_implied_size_m'] = info['implied_size_m']
        if refine_pose:
            out['tvec'] = info['tvec_cam']
            out['distance_m'] = info['distance_m']
        kept.append(out)
    return kept, rejected
