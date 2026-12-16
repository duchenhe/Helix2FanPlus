# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Chenhe Du. Modified and refactored from faebstn96/helix2fan (Apache-2.0);
# see NOTICE and LICENSE.md for attribution and license details.

import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pydicom
import tqdm


# 第一帧需要完整几何标签；后续帧仅需像素及逐视角变化的角度/轴向位置/飞焦点偏移，无需驻留整份 Dataset。
FIRST_HEADER_TAGS = [
    "Manufacturer",
    "PatientPosition",
    "Rows",
    "Columns",
    "BitsAllocated",
    "PixelRepresentation",
    "RescaleIntercept",
    "RescaleSlope",
    0x70291002,  # DetectorElementTransverseSpacing (du)
    0x70291006,  # DetectorElementAxialSpacing (dv)
    0x7029100B,  # DetectorShape (CYLINDRICAL / SPHERICAL / FLAT)
    0x70311001,  # DetectorFocalCenterAngularPosition
    0x70311002,  # DetectorFocalCenterAxialPosition
    0x70311003,  # DetectorFocalCenterRadialDistance (dso)
    0x70311031,  # ConstantRadialDistance (dsd)
    0x70311033,  # DetectorCentralElement (1-based / vendor-encoded [cu, cv])
    0x7033100B,  # SourceAngularPositionShift (dphi FFS)
    0x7033100C,  # SourceAxialPositionShift (dz FFS)
    0x7033100D,  # SourceRadialDistanceShift (drho FFS)
    0x70411001,  # WaterAttenuationCoefficient (hu_factor)
]

PER_FRAME_TAGS = [
    "Rows",
    "Columns",
    "BitsAllocated",
    "PixelRepresentation",
    "RescaleIntercept",
    "RescaleSlope",
    "PixelData",
    0x70311001,
    0x70311002,
    0x7033100B,
    0x7033100C,
    0x7033100D,
]


def _natural_sort_key(name):
    """按自然数字顺序排列文件名，避免 `10.dcm` 排在 `2.dcm` 之前。"""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def unpack_tag(data, tag, default=None):
    """安全解析 DICOM-CT-PD 私有单精度浮点标签（显式小端 `<f`，兼容 Explicit VR 已解码数值）。"""
    if tag not in data:
        if default is not None:
            return float(default)
        raise KeyError(f"Required DICOM-CT-PD tag 0x{int(tag):08X} is missing.")
    value = data[tag].value
    if isinstance(value, (bytes, bytearray)):
        if len(value) < 4:
            if default is not None:
                return float(default)
            raise ValueError(f"Tag 0x{int(tag):08X} has unexpected byte length {len(value)}.")
        return float(struct.unpack("<f", value[:4])[0])
    return float(value)


def unpack_tag_pair(data, tag):
    """安全解析包含两个单精度浮点数的私有标签（如 `0x70311033` `DetectorCentralElement`）。"""
    value = data[tag].value
    if isinstance(value, (bytes, bytearray)):
        return np.array(struct.unpack("<2f", value[:8]), dtype=np.float64)
    return np.asarray(value, dtype=np.float64)[:2]


def unpack_detector_shape(data, tag=0x7029100B, default="CYLINDRICAL"):
    """读取探测器曲面类型（`CYLINDRICAL` / `SPHERICAL` / `FLAT`）。"""
    if tag not in data:
        return default
    val = data[tag].value
    if isinstance(val, (bytes, bytearray)):
        val = val.decode("ascii", errors="ignore")
    shape = str(val).strip().upper()
    return shape if shape in {"CYLINDRICAL", "SPHERICAL", "FLAT"} else default


def _resolve_vendor_flag(flag, manufacturer, auto_value):
    if isinstance(flag, bool):
        return flag
    flag = str(flag).lower()
    if flag == "true":
        return True
    if flag == "false":
        return False
    if flag != "auto":
        raise ValueError(f"Unsupported flag value: {flag}")
    return auto_value(manufacturer)


def _needs_detector_u_flip(manufacturer):
    """`LDCT-and-Projection-data` 中 Siemens 与 GE 的横向扇束通道（`u`）排列约定相反。"""
    manufacturer = (manufacturer or "").upper()
    return manufacturer.startswith("SIEMENS")


def _pixel_dtype(dataset):
    bits = int(getattr(dataset, "BitsAllocated", 16))
    signed = int(getattr(dataset, "PixelRepresentation", 0)) == 1
    if bits == 16:
        return "<i2" if signed else "<u2"
    if bits == 32:
        return "<f4" if not signed else "<i4"
    raise ValueError(f"Unsupported BitsAllocated={bits} in DICOM projection.")


def _read_projection_frame(path, flip_detector_u):
    """读取单帧投影并即时提取逐视角标量，立即释放 `FileDataset` 与原始 `PixelData` 缓冲。"""
    dataset = pydicom.dcmread(path, specific_tags=PER_FRAME_TAGS)
    dtype = _pixel_dtype(dataset)
    proj_array = np.frombuffer(dataset.PixelData, dtype=dtype).astype(np.float32)
    proj_array = proj_array.reshape([int(dataset.Columns), int(dataset.Rows)], order="F")
    proj_array *= float(getattr(dataset, "RescaleSlope", 1.0))
    proj_array += float(getattr(dataset, "RescaleIntercept", 0.0))

    if flip_detector_u:
        proj_array = np.ascontiguousarray(proj_array[:, ::-1])

    angle = unpack_tag(dataset, 0x70311001)
    z_pos = unpack_tag(dataset, 0x70311002)
    dphi = unpack_tag(dataset, 0x7033100B, default=0.0)
    dz_ffs = unpack_tag(dataset, 0x7033100C, default=0.0)
    drho_ffs = unpack_tag(dataset, 0x7033100D, default=0.0)
    return proj_array, angle, z_pos, dphi, dz_ffs, drho_ffs


def read_projections(folder, indices, detector_u_flip="auto", n_jobs=8):
    """高吞吐、低内存读取 `DICOM-CT-PD` 投影序列。

    输出数组 `raw_projections` 的布局为 `[n_proj, nv, nu]`：
    - 维度 0: 投影视角 (`n_proj`)
    - 维度 1: 探测器轴向行 (`nv = dataset.Columns`)
    - 维度 2: 探测器横向扇束通道 (`nu = dataset.Rows`)
    """
    file_names = sorted(
        (f for f in os.listdir(folder) if f.lower().endswith(".dcm")),
        key=_natural_sort_key,
    )
    if not file_names:
        raise ValueError(f"No DICOM (.dcm) files found in {folder}")

    file_paths = [os.path.join(folder, name) for name in file_names[indices]]
    if not file_paths:
        raise ValueError("No DICOM files selected after applying the projection index range.")

    first_header = pydicom.dcmread(file_paths[0], stop_before_pixels=True, specific_tags=FIRST_HEADER_TAGS)
    manufacturer = getattr(first_header, "Manufacturer", "")
    patient_position = str(getattr(first_header, "PatientPosition", "") or "").strip().upper()
    flip_u = _resolve_vendor_flag(detector_u_flip, manufacturer, _needs_detector_u_flip)

    n_files = len(file_paths)
    nv = int(first_header.Columns)
    nu = int(first_header.Rows)

    raw_projections = np.empty((n_files, nv, nu), dtype=np.float32)
    raw_angles = np.empty(n_files, dtype=np.float64)
    z_positions = np.empty(n_files, dtype=np.float64)
    dangles = np.empty(n_files, dtype=np.float64)
    dz_ffs = np.empty(n_files, dtype=np.float64)
    drho_ffs = np.empty(n_files, dtype=np.float64)

    # 在本地 SSD 与远端 NFS 上，适度开放 I/O 并发（最高 16 线程）可有效掩盖小文件 open/stat 往返延迟。
    max_workers = min(max(1, int(n_jobs)), 16, n_files)
    read_fn = lambda p: _read_projection_frame(p, flip_u)

    if max_workers == 1:
        iterator = map(read_fn, file_paths)
        for i, (proj, ang, zp, dp, dzf, drf) in enumerate(
            tqdm.tqdm(iterator, total=n_files, desc="Loading projection data")
        ):
            raw_projections[i] = proj
            raw_angles[i] = ang
            z_positions[i] = zp
            dangles[i] = dp
            dz_ffs[i] = dzf
            drho_ffs[i] = drf
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            iterator = executor.map(read_fn, file_paths)
            for i, (proj, ang, zp, dp, dzf, drf) in enumerate(
                tqdm.tqdm(iterator, total=n_files, desc="Loading projection data")
            ):
                raw_projections[i] = proj
                raw_angles[i] = ang
                z_positions[i] = zp
                dangles[i] = dp
                dz_ffs[i] = dzf
                drho_ffs[i] = drf

    frame_vectors = {
        "raw_angles": raw_angles,
        "z_positions": z_positions,
        "dangles": dangles,
        "dz_ffs": dz_ffs,
        "drho_ffs": drho_ffs,
    }
    return first_header, raw_projections, frame_vectors, bool(flip_u)


def _resolve_rebinned_z_spacing(z_spacing, dso, dv, dsd):
    native_thickness = float(dso * dv / dsd)
    if z_spacing is None or str(z_spacing).lower() == "native":
        return native_thickness
    val = float(z_spacing)
    if val <= 0.0:
        raise ValueError(f"`z_spacing` must be positive, got {z_spacing}.")
    return val


def _build_geometry(first_header, frame_vectors, indices, resolved_detector_u_flip, z_spacing=1.0, crop_valid_z=True):
    """使用 `float64` 精确恢复螺旋采集几何与有效轴向重排范围。"""
    raw_angles = frame_vectors["raw_angles"]
    z_positions = frame_vectors["z_positions"]
    dangles = frame_vectors["dangles"]
    dz_ffs = frame_vectors["dz_ffs"]
    drho_ffs = frame_vectors["drho_ffs"]

    if len(raw_angles) < 2:
        raise ValueError("At least 2 projections are required to determine helical geometry.")

    angles = -np.unwrap(raw_angles + (np.pi / 2.0)) - np.pi
    total_angle_span = abs(float(angles[-1] - angles[0]))
    if total_angle_span <= 0.0:
        raise ValueError("Projection angular span is zero; cannot compute `rotview` or `pitch`.")

    num_turns = total_angle_span / (2.0 * np.pi)
    rotview = max(1, int(np.rint((len(angles) - 1) / num_turns)))
    pitch = float((z_positions[-1] - z_positions[0]) / num_turns)

    manufacturer = getattr(first_header, "Manufacturer", "")
    patient_position = str(getattr(first_header, "PatientPosition", "") or "").strip().upper()
    nu = int(first_header.Rows)
    nv = int(first_header.Columns)
    du = float(unpack_tag(first_header, 0x70291002))
    dv = float(unpack_tag(first_header, 0x70291006))
    detector_shape = unpack_detector_shape(first_header)
    det_central_element = unpack_tag_pair(first_header, 0x70311033)
    dso = float(unpack_tag(first_header, 0x70311003))
    dsd = float(unpack_tag(first_header, 0x70311031))
    ddo = float(dsd - dso)

    raw_hu = first_header[0x70411001].value if 0x70411001 in first_header else 0.0186
    if isinstance(raw_hu, (bytes, bytearray)):
        raw_hu = raw_hu.decode("ascii", errors="ignore").strip()
    hu_factor = float(raw_hu)

    dv_rebinned = _resolve_rebinned_z_spacing(z_spacing, dso=dso, dv=dv, dsd=dsd)
    z_direction = float(np.sign(z_positions[-1] - z_positions[0]))
    if z_direction == 0.0:
        z_direction = float(np.sign(pitch)) or 1.0

    # 裁剪扫描首尾缺少完整角度覆盖的边缘区间（约半个螺距），避免输出正弦图出现 0 填充缺失角伪影。
    total_z_span = abs(float(z_positions[-1] - z_positions[0]))
    margin_z = 0.5 * abs(pitch) if (crop_valid_z and total_z_span > 1.2 * abs(pitch)) else 0.0
    z_start_rebinned = float(z_positions[0] + z_direction * margin_z)
    valid_z_span = max(dv_rebinned, total_z_span - 2.0 * margin_z)
    nz_rebinned = max(1, int(np.floor(valid_z_span / dv_rebinned)))

    has_z_ffs = bool(np.max(np.abs(dz_ffs)) > 1e-5)
    has_phi_ffs = bool(np.max(np.abs(dangles)) > 1e-6)

    return {
        "indices": [indices.start, indices.stop],
        "nu": nu,
        "nv": nv,
        "du": du,
        "dv": dv,
        "detector_shape": detector_shape,
        "dv_rebinned": float(dv_rebinned),
        "det_central_element": det_central_element.tolist(),
        "dso": dso,
        "dsd": dsd,
        "ddo": ddo,
        "manufacturer": manufacturer,
        "patient_position": patient_position,
        "resolved_detector_u_flip": resolved_detector_u_flip,
        # 保留旧字段名以完全兼容已有下游脚本与历史 metadata。
        "resolved_detector_row_flip": resolved_detector_u_flip,
        "pitch": pitch,
        "z_start_rebinned": z_start_rebinned,
        "crop_valid_z": bool(crop_valid_z and margin_z > 0.0),
        "nz_rebinned": nz_rebinned,
        "rotview": rotview,
        "hu_factor": hu_factor,
        "has_z_ffs": has_z_ffs,
        "has_phi_ffs": has_phi_ffs,
        "angles": angles.tolist(),
        "z_positions": z_positions.tolist(),
        "dangles": dangles.tolist(),
        "dz_ffs": dz_ffs.tolist(),
        "drho_ffs": drho_ffs.tolist(),
    }


def read_dicom(args):
    """读取 `DICOM-CT-PD` 原始投影及采集几何参数。"""
    indices = slice(args.idx_proj_start, args.idx_proj_stop)
    first_header, raw_projections, frame_vectors, resolved_u_flip = read_projections(
        args.path_dicom,
        indices,
        detector_u_flip=getattr(args, "detector_u_flip", "auto"),
        n_jobs=getattr(args, "n_jobs", 8),
    )
    geometry = _build_geometry(
        first_header,
        frame_vectors,
        indices,
        resolved_detector_u_flip=resolved_u_flip,
        z_spacing=getattr(args, "z_spacing", 1.0),
        crop_valid_z=not getattr(args, "no_crop_valid_z", False),
    )
    return raw_projections, geometry
