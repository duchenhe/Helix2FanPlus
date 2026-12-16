# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Chenhe Du. Licensed under the Apache License, Version 2.0; see LICENSE.md and NOTICE.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def resolve_flip_u_setting(mode, metadata):
    """根据厂商或显式参数决定是否在送入重建算子前翻转 detector-u。"""
    if mode == "true":
        return True
    if mode == "false":
        return False
    if "resolved_detector_u_flip" in metadata:
        return bool(metadata["resolved_detector_u_flip"])
    if "resolved_detector_row_flip" in metadata:
        return bool(metadata["resolved_detector_row_flip"])
    manufacturer = str(metadata.get("manufacturer", "")).upper()
    return manufacturer.startswith("SIEMENS")


def resolve_device(requested_device):
    """解析重建设备。当前工程使用的是 CUDA 版 torch-radon。"""
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("`--device cuda` was requested, but CUDA is not available.")
        return "cuda"
    if torch.cuda.is_available():
        return "cuda"
    raise RuntimeError("CUDA is not available. `torch-radon` reconstruction in this script requires a CUDA device.")


def require_projection_metadata(metadata):
    """检查 fan-beam TIFF metadata 是否包含重建所需几何量。"""
    if metadata is None:
        raise ValueError("Projection TIFF metadata is missing.")

    required_keys = ("angles", "rotview", "dso", "ddo", "du")
    missing_keys = [key for key in required_keys if key not in metadata]
    if missing_keys:
        raise KeyError(f"Projection metadata is missing required keys: {missing_keys}")


def get_signed_z_step(metadata):
    """计算带方向符号的 z spacing。"""
    z_positions = np.asarray(metadata.get("z_positions", []), dtype=np.float64)
    if z_positions.size >= 2:
        z_direction = np.sign(z_positions[-1] - z_positions[0])
    else:
        z_direction = 1.0

    if z_direction == 0:
        z_direction = np.sign(float(metadata.get("pitch", 0.0)))
    if z_direction == 0:
        z_direction = 1.0

    return float(metadata.get("dv_rebinned", 1.0)) * float(z_direction)


def _resolve_lps_z_sign(metadata):
    """将厂商私有轴向床位 `(7031,1002)` 对齐至 DICOM Patient LPS `+Z`（头侧 Superior 为正）。

    经 `LDCT-and-Projection-data` 全量 GE / Siemens 样本与官方控制台重建 `ImagePositionPatient[2]` 交叉核验：
    - GE 在导出 `DICOM-CT-PD` 时已将 `(7031,1002)` 转换为患者 LPS `Z` 坐标；
    - Siemens 导出的是机架进床物理坐标 `+z_gantry`，因此在足先进体位（`PatientPosition` 以 `'F'` 开头，如 `FFS`）下，
      患者 LPS `Z = -z_gantry`。
    """
    manufacturer = str(metadata.get("manufacturer", "") or "").strip().upper()
    patient_position = str(metadata.get("patient_position", "") or "").strip().upper()
    if manufacturer.startswith("SIEMENS") and patient_position.startswith("F"):
        return -1.0
    return 1.0


def build_recon_geometry(voxel_size, metadata, center=(0.0, 0.0), image_size=None):
    """构造以机架旋转等中心为 `(0, 0)` 原点、符合 ITK/DICOM LPS 角点约定的物理空间几何头。"""
    if image_size is None:
        image_size = int(metadata.get("recon_image_size", 512))
    if isinstance(image_size, (tuple, list)):
        ny, nx = int(image_size[0]), int(image_size[1])
    else:
        ny = nx = int(image_size)

    sx = float(voxel_size)
    sy = float(voxel_size)
    signed_z_step = get_signed_z_step(metadata)
    z_lps_sign = _resolve_lps_z_sign(metadata)
    effective_z_step = z_lps_sign * signed_z_step

    spacing = (sx, sy, abs(effective_z_step))
    origin = (
        float(center[0]) - 0.5 * max(0, nx - 1) * sx,
        float(center[1]) - 0.5 * max(0, ny - 1) * sy,
        z_lps_sign * float(metadata.get("z_start_rebinned", 0.0)),
    )
    direction = (
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0 if effective_z_step >= 0 else -1.0,
    )
    return spacing, origin, direction


def set_image_geometry(image, spacing, origin, direction):
    """把重建体的几何信息写回 SimpleITK 图像对象。"""
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    image.SetDirection(direction)


def format_float_for_tag(value):
    return str(value).replace(".", "p")


def build_recon_tag(method, fbp_filter, num_iters, relaxation, num_subsets, enforce_nonnegativity, fbp_mode="exact"):
    """构造输出文件名使用的重建方法标签。"""
    method = str(method).lower()
    if method == "fbp":
        return fbp_filter if str(fbp_mode).lower() == "exact" else f"{fbp_filter}_adjoint"

    parts = [method, f"iter{int(num_iters)}"]
    if method in {"art", "sart", "sirt"}:
        parts.append(f"rel{format_float_for_tag(relaxation)}")
    if method == "sart":
        parts.append(f"sub{int(num_subsets)}")
    if enforce_nonnegativity:
        parts.append("nn")
    return "_".join(parts)


def save_preview_figure(path, projections, recon_hu, method):
    """生成包含中间层正弦图与重建 HU 切片的展示卡片预览图。"""
    path = Path(path)
    proj_mid = np.transpose(projections[:, :, projections.shape[2] // 2])
    recon_mid = recon_hu[recon_hu.shape[0] // 2]

    bg_color = "#f4f1ea"
    card_color = "#fbfaf7"
    edge_color = "#d9d2c5"
    title_color = "#1f2a2e"
    text_color = "#5d6a6f"
    accent_color = "#9a6a4a"

    fig = plt.figure(figsize=(11.5, 5.8), facecolor=bg_color)
    gs = fig.add_gridspec(1, 2, left=0.04, right=0.96, top=0.84, bottom=0.12, wspace=0.08)
    axes = [fig.add_subplot(gs[0, i]) for i in range(2)]

    fig.text(
        0.05,
        0.93,
        "Fan-beam Reconstruction Preview",
        fontsize=20,
        fontweight="bold",
        color=title_color,
        family="DejaVu Sans",
    )
    fig.text(
        0.05,
        0.885,
        f"Method: {str(method).upper()}",
        fontsize=10.5,
        color=accent_color,
        family="DejaVu Sans",
    )

    for ax in axes:
        ax.set_facecolor(card_color)
        for spine in ax.spines.values():
            spine.set_edgecolor(edge_color)
            spine.set_linewidth(1.2)
        ax.set_xticks([])
        ax.set_yticks([])

    axes[0].imshow(proj_mid, cmap="bone")
    axes[0].set_title("Rebinned Projections", fontsize=14, color=title_color, pad=14, fontweight="semibold")
    axes[0].text(
        0.03,
        0.04,
        f"shape {tuple(projections.shape)}",
        transform=axes[0].transAxes,
        fontsize=10,
        color=text_color,
        family="DejaVu Sans Mono",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f1ece3", edgecolor=edge_color, linewidth=0.8),
    )

    axes[1].imshow(recon_mid, cmap="gray", vmin=-800, vmax=800)
    axes[1].set_title("Reconstruction", fontsize=14, color=title_color, pad=14, fontweight="semibold")
    axes[1].text(
        0.03,
        0.04,
        f"shape {tuple(recon_hu.shape)}",
        transform=axes[1].transAxes,
        fontsize=10,
        color=text_color,
        family="DejaVu Sans Mono",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f1ece3", edgecolor=edge_color, linewidth=0.8),
    )

    fig.text(
        0.05,
        0.06,
        "Left: middle fan-beam sinogram slice preview    Right: middle reconstructed slice in HU",
        fontsize=9.5,
        color=text_color,
        family="DejaVu Sans",
    )

    fig.savefig(path, dpi=320, bbox_inches="tight", pad_inches=0.2, facecolor=fig.get_facecolor())
    plt.close(fig)
