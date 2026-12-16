# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Chenhe Du. Licensed under the Apache License, Version 2.0; see LICENSE.md and NOTICE.

import numpy as np
import torch
from torch_radon import FanBeam, ParallelBeam
from torch_radon.volumes import Volume2D


def resolve_fbp_filter_name(filter_name):
    """统一项目内部与 torch-radon 的滤波器命名。"""
    filter_name = str(filter_name).lower()
    return "ramp" if filter_name == "ram-lak" else filter_name


def build_fanbeam_operator(metadata, det_count, image_size, voxel_size, device, center=(0.0, 0.0)):
    """根据 fan-beam metadata 构造全物理毫米单位的 `carterbox/torch-radon` 算子。

    `carterbox/torch-radon` 的 `Volume2D(voxel_size=(sx, sy))` 在 CUDA 内核中已原生支持物理尺度，
    因此 `src_dist / det_dist / det_spacing` 及输入正弦图均直接保持物理单位 [mm]，不再重复乘 `1 / voxel_size`。
    """
    angles_np = np.asarray(metadata["angles"], dtype=np.float64)[: int(metadata["rotview"])] + (np.pi / 2.0)
    angles = torch.as_tensor(angles_np.astype(np.float32), dtype=torch.float32, device=device)

    volume = Volume2D(
        center=(float(center[0]), float(center[1])),
        voxel_size=(float(voxel_size), float(voxel_size)),
    )
    volume.set_size(int(image_size), int(image_size))

    return FanBeam(
        det_count=int(det_count),
        angles=angles,
        src_dist=float(metadata["dso"]),
        det_dist=float(metadata["ddo"]),
        det_spacing=float(metadata["du"]),
        volume=volume,
    )


def build_exact_fan_to_parallel_context(metadata, det_count, image_size, voxel_size, device, center=(0.0, 0.0)):
    """预计算扇束 -> 平行束精确解析 FBP 所需的 GPU 双线性重采样表与 `ParallelBeam` 算子。

    为什么需要这一步：
    `carterbox/torch-radon` 的 `FanBeam.backward` 实现的是正演算子伴随 `A^T`（距离权重为一次方 `D / den`），
    直接用于扇束 FBP 会在远离等中心的外周区域产生 `-50 ~ -80 HU` 的径向跌落。
    将平面扇束正弦图重采样为等中心平行束正弦图后再执行 `ParallelBeam` FBP，
    可在 <1 ms/batch 的 GPU 开销下更准确地遵循 2D 解析 FBP 权重关系，有效改善外周径向 HU 跌落。
    """
    rotview = int(metadata["rotview"])
    nu = int(det_count)
    dso = float(metadata["dso"])
    ddo = float(metadata["ddo"])
    dsd = dso + ddo
    du = float(metadata["du"])

    angles_1turn = np.asarray(metadata["angles"], dtype=np.float64)[:rotview] + (np.pi / 2.0)
    dphi_view = float((angles_1turn[-1] - angles_1turn[0]) / max(1, rotview - 1))

    u_edge = 0.5 * max(1, nu - 1) * du
    t_edge = dso * u_edge / np.hypot(dsd, u_edge)
    dt_par = (2.0 * t_edge) / max(1, nu - 1)
    x_det_0 = -u_edge
    t_par = (np.arange(nu, dtype=np.float64) - 0.5 * (nu - 1)) * dt_par
    gamma_par = np.arcsin(np.clip(t_par / dso, -0.999, 0.999))
    col_for_par = (dsd * np.tan(gamma_par) - x_det_0) / du

    row_for_par = ((angles_1turn[:, None] + gamma_par[None, :] - angles_1turn[0]) / dphi_view) % rotview

    r0 = np.floor(row_for_par).astype(np.int64) % rotview
    r1 = (r0 + 1) % rotview
    ra = (row_for_par - np.floor(row_for_par)).astype(np.float32)

    col_clamped = np.clip(col_for_par, 0.0, float(nu - 1))
    c0 = np.minimum(np.floor(col_clamped).astype(np.int64), nu - 2)
    c1 = c0 + 1
    ca = (col_clamped - c0).astype(np.float32)

    volume = Volume2D(
        center=(float(center[0]), float(center[1])),
        voxel_size=(float(voxel_size), float(voxel_size)),
    )
    volume.set_size(int(image_size), int(image_size))
    angles_t = torch.as_tensor(angles_1turn.astype(np.float32), dtype=torch.float32, device=device)
    parallel_op = ParallelBeam(det_count=nu, angles=angles_t, det_spacing=dt_par, volume=volume)

    c0_grid = np.broadcast_to(c0[None, :], (rotview, nu)).copy()
    c1_grid = np.broadcast_to(c1[None, :], (rotview, nu)).copy()
    wa = ((1.0 - ra) * (1.0 - ca[None, :])).astype(np.float32)
    wb = ((1.0 - ra) * ca[None, :]).astype(np.float32)
    wc = (ra * (1.0 - ca[None, :])).astype(np.float32)
    wd = (ra * ca[None, :]).astype(np.float32)

    return {
        "parallel_op": parallel_op,
        "idx_a": torch.as_tensor((r0 * nu + c0_grid).ravel(), dtype=torch.long, device=device),
        "idx_b": torch.as_tensor((r0 * nu + c1_grid).ravel(), dtype=torch.long, device=device),
        "idx_c": torch.as_tensor((r1 * nu + c0_grid).ravel(), dtype=torch.long, device=device),
        "idx_d": torch.as_tensor((r1 * nu + c1_grid).ravel(), dtype=torch.long, device=device),
        "wa": torch.as_tensor(wa[None, :, :], dtype=torch.float32, device=device),
        "wb": torch.as_tensor(wb[None, :, :], dtype=torch.float32, device=device),
        "wc": torch.as_tensor(wc[None, :, :], dtype=torch.float32, device=device),
        "wd": torch.as_tensor(wd[None, :, :], dtype=torch.float32, device=device),
        "rotview": rotview,
        "det_count": nu,
    }


def rebin_fan_to_parallel_gpu(sinograms, fan_to_par_ctx):
    """在 GPU 上批量将 `[batch, angle, det_u]` 扇束正弦图重采样为平行束正弦图。"""
    bsz = sinograms.shape[0]
    rv = fan_to_par_ctx["rotview"]
    nu = fan_to_par_ctx["det_count"]
    flat = sinograms.reshape(bsz, rv * nu)

    sa = flat[:, fan_to_par_ctx["idx_a"]].reshape(bsz, rv, nu)
    sb = flat[:, fan_to_par_ctx["idx_b"]].reshape(bsz, rv, nu)
    sc = flat[:, fan_to_par_ctx["idx_c"]].reshape(bsz, rv, nu)
    sd = flat[:, fan_to_par_ctx["idx_d"]].reshape(bsz, rv, nu)

    return (
        fan_to_par_ctx["wa"] * sa
        + fan_to_par_ctx["wb"] * sb
        + fan_to_par_ctx["wc"] * sc
        + fan_to_par_ctx["wd"] * sd
    ).contiguous()


def filter_sinogram_with_extrapolation(radon_op, sinograms, filter_name, extrap_channels=28):
    """带短程余弦边缘外推的频域斜坡滤波。

    `torch-radon` 原生 `filter_sinogram` 直接在探测器边界外补 0；当大体型患者肩部或检查床接触探测器边缘时，
    阶跃悬崖经斜坡高通滤波后会产生视野截断亮环。这里用 `extrap_channels`（约 20 mm 物理衰减过渡带）
    做对称 `cos^2` 平滑外推后再补 0，可在抑制边缘截断亮环的同时避免向视野内部引入明显的长程负偏差。
    """
    resolved_filter = resolve_fbp_filter_name(filter_name)
    extrap_channels = int(extrap_channels)
    if extrap_channels <= 0:
        return radon_op.filter_sinogram(sinograms, filter_name=resolved_filter)

    _, n_angles, size = sinograms.shape
    padded_size = max(64, int(2 ** np.ceil(np.log2(2 * size))))
    pad_total = padded_size - size
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left

    w_left_len = min(extrap_channels, pad_left)
    w_right_len = min(extrap_channels, pad_right)

    sino_f = sinograms.float()
    left_edge = sino_f[:, :, :3].mean(dim=2, keepdim=True)
    right_edge = sino_f[:, :, -3:].mean(dim=2, keepdim=True)

    t_l = torch.linspace(1.0, 0.0, w_left_len, device=sinograms.device, dtype=torch.float32)[None, None, :]
    t_r = torch.linspace(0.0, 1.0, w_right_len, device=sinograms.device, dtype=torch.float32)[None, None, :]
    taper_l = left_edge * (torch.cos(0.5 * np.pi * t_l) ** 2)
    taper_r = right_edge * (torch.cos(0.5 * np.pi * t_r) ** 2)

    pieces = []
    if pad_left > w_left_len:
        pieces.append(torch.zeros((sino_f.shape[0], n_angles, pad_left - w_left_len), device=sinograms.device))
    if w_left_len > 0:
        pieces.append(taper_l)
    pieces.append(sino_f)
    if w_right_len > 0:
        pieces.append(taper_r)
    if pad_right > w_right_len:
        pieces.append(torch.zeros((sino_f.shape[0], n_angles, pad_right - w_right_len), device=sinograms.device))

    padded = torch.cat(pieces, dim=2)
    sino_fft = torch.fft.rfft(padded, norm="ortho")
    fourier_filter = radon_op.fourier_filters.get(padded_size, resolved_filter, sinograms.device)
    filtered = torch.fft.irfft(sino_fft * fourier_filter, n=padded_size, norm="ortho")
    filtered = filtered[:, :, pad_left : pad_left + size] * (np.pi / (2.0 * n_angles))
    return filtered.to(dtype=sinograms.dtype).contiguous()


def prepare_sinogram_batch(projections, start_idx, stop_idx, flip_u_for_recon, device):
    """把 `[angle, detector, slice]` 的 numpy 数据转成 `[batch, angle, detector]` 的物理单位张量。"""
    batch = projections[:, :, start_idx:stop_idx]
    if flip_u_for_recon:
        batch = np.flip(batch, axis=1)
    batch = np.ascontiguousarray(np.transpose(batch, (2, 0, 1)), dtype=np.float32)
    return torch.as_tensor(batch, dtype=torch.float32, device=device).contiguous()


def _safe_reciprocal(x, eps=1e-6):
    out = torch.zeros_like(x)
    mask = torch.abs(x) > eps
    out[mask] = 1.0 / x[mask]
    return out


def _sum_of_squares(x):
    dims = tuple(range(1, x.ndim))
    return torch.sum(x * x, dim=dims, keepdim=True)


def _build_ordered_subsets(num_angles, num_subsets):
    num_subsets = max(1, min(int(num_subsets), int(num_angles)))
    return [torch.arange(i, num_angles, num_subsets, dtype=torch.long) for i in range(num_subsets)]


def _compute_subset_weights(radon, subset_indices, image_size, det_count, device, need_col_weights=True):
    """计算 SIRT/SART/ART 所需的行/列归一化权重（在体数据批处理循环外仅预计算一次）。"""
    subset_indices = subset_indices.to(device=device)
    subset_angles = radon.angles[subset_indices]
    ones_image = torch.ones((1, image_size, image_size), dtype=torch.float32, device=device)
    ones_sinogram = torch.ones((1, len(subset_indices), det_count), dtype=torch.float32, device=device)

    projection_norm = radon.forward(ones_image, angles=subset_angles)
    backprojection_norm = radon.backward(ones_sinogram, angles=subset_angles)

    entry = {
        "indices": subset_indices,
        "angles": subset_angles,
        "row_weights": _safe_reciprocal(projection_norm),
    }
    if need_col_weights:
        entry["col_weights"] = _safe_reciprocal(backprojection_norm)
    else:
        entry["scalar_scale"] = float(1.0 / torch.amax(backprojection_norm).clamp_min(1e-6).item())
    return entry


def precompute_iterative_weights(radon, method, num_angles, image_size, det_count, num_subsets, device):
    """在所有 slice batch 之前一次性预计算迭代归一化权重，避免跨 batch 重复正反投影及显存浪费。"""
    method = str(method).lower()
    if method in {"fbp", "cg"}:
        return None
    with torch.no_grad():
        if method == "sirt":
            all_idx = torch.arange(num_angles, dtype=torch.long, device=device)
            return [_compute_subset_weights(radon, all_idx, image_size, det_count, device, need_col_weights=True)]
        if method == "sart":
            subsets = _build_ordered_subsets(num_angles, num_subsets)
            return [
                _compute_subset_weights(radon, sub, image_size, det_count, device, need_col_weights=True)
                for sub in subsets
            ]
        if method == "art":
            subsets = [torch.tensor([i], dtype=torch.long, device=device) for i in range(num_angles)]
            return [
                _compute_subset_weights(radon, sub, image_size, det_count, device, need_col_weights=False)
                for sub in subsets
            ]
    return None


def reconstruct_fbp(
    radon,
    sinograms,
    fbp_filter,
    fbp_mode="exact",
    fan_to_par_ctx=None,
    antitruncation_channels=28,
):
    """执行 2D 滤波反投影重建（默认启用扇束转平行束精确解析 FBP + 短程抗截断外推滤波）。"""
    if str(fbp_mode).lower() == "exact" and fan_to_par_ctx is not None:
        par_sino = rebin_fan_to_parallel_gpu(sinograms, fan_to_par_ctx)
        par_op = fan_to_par_ctx["parallel_op"]
        filtered = filter_sinogram_with_extrapolation(
            par_op,
            par_sino,
            fbp_filter,
            extrap_channels=antitruncation_channels,
        )
        return par_op.backward(filtered)

    filtered_sinogram = filter_sinogram_with_extrapolation(
        radon,
        sinograms,
        fbp_filter,
        extrap_channels=antitruncation_channels,
    )
    return radon.backward(filtered_sinogram)


def _inner_product(a, b):
    dims = tuple(range(1, a.ndim))
    return torch.sum(a * b, dim=dims, keepdim=True)


def reconstruct_cg(radon, sinograms, image_size, num_iters, enforce_nonnegativity=False):
    """尺度无关的 CGLS 共轭梯度最小二乘重建。

    注意：`carterbox/torch-radon` 的射线驱动 `forward` 按物理长度积分，而像素驱动 `backward` 未乘 `voxel_size^2`，
    导致 `<x, backward(y)> / <forward(x), y> ≈ du_iso / voxel_size^2`。若直接使用 `||B r||^2 / ||A d||^2` 作为步长，
    在 `voxel_size < 0.71 mm` 时会因步长放大 `>2x` 而指数发散。改用残差空间精确最优步长
    `alpha = <r, A d> / ||A d||^2` 无需额外算子调用即可严格消除正反投影尺度比影响，同时修复非负投影后的残差同步与下降方向重置。
    """
    x = torch.zeros((sinograms.shape[0], image_size, image_size), dtype=sinograms.dtype, device=sinograms.device)
    residual = sinograms.clone()
    gradient = radon.backward(residual)
    direction = gradient.clone()
    gamma = _sum_of_squares(gradient)

    for _ in range(int(num_iters)):
        forward_direction = radon.forward(direction)
        numer = _inner_product(residual, forward_direction)
        bad_dir = (numer <= 0.0).view(-1)
        if torch.any(bad_dir):
            direction[bad_dir] = gradient[bad_dir]
            forward_direction = radon.forward(direction)
            numer = _inner_product(residual, forward_direction)

        denom = _sum_of_squares(forward_direction).clamp_min(1e-12)
        alpha = numer / denom
        x = x + alpha * direction

        if enforce_nonnegativity:
            x.clamp_min_(0.0)
            residual = sinograms - radon.forward(x)
        else:
            residual = residual - alpha * forward_direction

        gradient = radon.backward(residual)
        gamma_new = _sum_of_squares(gradient)
        beta = gamma_new / gamma.clamp_min(1e-12)
        direction = gradient + beta * direction
        gamma = gamma_new

    return x


def reconstruct_sirt(
    radon,
    sinograms,
    image_size,
    det_count,
    num_iters,
    relaxation,
    enforce_nonnegativity=False,
    precomputed_weights=None,
):
    x = torch.zeros((sinograms.shape[0], image_size, image_size), dtype=sinograms.dtype, device=sinograms.device)
    if precomputed_weights is None:
        precomputed_weights = precompute_iterative_weights(
            radon, "sirt", sinograms.shape[1], image_size, det_count, 1, sinograms.device
        )
    weights = precomputed_weights[0]

    for _ in range(int(num_iters)):
        residual = sinograms - radon.forward(x)
        correction = radon.backward(weights["row_weights"] * residual)
        x = x + float(relaxation) * weights["col_weights"] * correction
        if enforce_nonnegativity:
            x.clamp_min_(0.0)

    return x


def reconstruct_sart(
    radon,
    sinograms,
    image_size,
    det_count,
    num_iters,
    relaxation,
    num_subsets,
    enforce_nonnegativity=False,
    precomputed_weights=None,
):
    x = torch.zeros((sinograms.shape[0], image_size, image_size), dtype=sinograms.dtype, device=sinograms.device)
    if precomputed_weights is None:
        precomputed_weights = precompute_iterative_weights(
            radon, "sart", sinograms.shape[1], image_size, det_count, num_subsets, sinograms.device
        )

    for _ in range(int(num_iters)):
        for weights in precomputed_weights:
            subset_sinogram = sinograms[:, weights["indices"], :]
            residual = subset_sinogram - radon.forward(x, angles=weights["angles"])
            correction = radon.backward(weights["row_weights"] * residual, angles=weights["angles"])
            x = x + float(relaxation) * weights["col_weights"] * correction
            if enforce_nonnegativity:
                x.clamp_min_(0.0)

    return x


def reconstruct_art(
    radon,
    sinograms,
    image_size,
    det_count,
    num_iters,
    relaxation,
    enforce_nonnegativity=False,
    precomputed_weights=None,
):
    x = torch.zeros((sinograms.shape[0], image_size, image_size), dtype=sinograms.dtype, device=sinograms.device)
    if precomputed_weights is None:
        precomputed_weights = precompute_iterative_weights(
            radon, "art", sinograms.shape[1], image_size, det_count, sinograms.shape[1], sinograms.device
        )

    for _ in range(int(num_iters)):
        for weights in precomputed_weights:
            subset_sinogram = sinograms[:, weights["indices"], :]
            residual = subset_sinogram - radon.forward(x, angles=weights["angles"])
            correction = radon.backward(weights["row_weights"] * residual, angles=weights["angles"])
            x = x + (float(relaxation) * weights["scalar_scale"]) * correction
            if enforce_nonnegativity:
                x.clamp_min_(0.0)

    return x


def reconstruct_batch(
    radon,
    sinograms,
    method,
    image_size,
    det_count,
    num_iters,
    relaxation,
    num_subsets,
    fbp_filter,
    enforce_nonnegativity=False,
    fbp_mode="exact",
    fan_to_par_ctx=None,
    antitruncation_channels=28,
    precomputed_weights=None,
):
    """按指定方法调度单个 batch 的 2D 重建。"""
    method = str(method).lower()

    if method == "fbp":
        return reconstruct_fbp(
            radon,
            sinograms,
            fbp_filter,
            fbp_mode=fbp_mode,
            fan_to_par_ctx=fan_to_par_ctx,
            antitruncation_channels=antitruncation_channels,
        )
    if method == "cg":
        return reconstruct_cg(radon, sinograms, image_size, num_iters, enforce_nonnegativity=enforce_nonnegativity)
    if method == "sirt":
        return reconstruct_sirt(
            radon,
            sinograms,
            image_size,
            det_count,
            num_iters,
            relaxation,
            enforce_nonnegativity=enforce_nonnegativity,
            precomputed_weights=precomputed_weights,
        )
    if method == "sart":
        return reconstruct_sart(
            radon,
            sinograms,
            image_size,
            det_count,
            num_iters,
            relaxation,
            num_subsets,
            enforce_nonnegativity=enforce_nonnegativity,
            precomputed_weights=precomputed_weights,
        )
    if method == "art":
        return reconstruct_art(
            radon,
            sinograms,
            image_size,
            det_count,
            num_iters,
            relaxation,
            enforce_nonnegativity=enforce_nonnegativity,
            precomputed_weights=precomputed_weights,
        )

    raise ValueError(f"Unsupported reconstruction method: {method}")
