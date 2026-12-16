# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Chenhe Du. Modified and refactored from faebstn96/helix2fan (Apache-2.0);
# see NOTICE and LICENSE.md for attribution and license details.

import numpy as np
import tqdm


def _detector_u_positions(args):
    """虚拟平面探测器横向像素中心物理坐标 [mm]。"""
    return (np.arange(args.nu, dtype=np.float64) - args.nu / 2.0 + 0.5) * float(args.du)


def _detector_v_positions(args):
    """虚拟平面探测器轴向像素中心物理坐标 [mm]。"""
    return (np.arange(args.nv, dtype=np.float64) - args.nv / 2.0 + 0.5) * float(args.dv)


def _is_u_flipped(args):
    return bool(
        getattr(
            args,
            "resolved_detector_u_flip",
            getattr(args, "resolved_detector_row_flip", False),
        )
    )


def _resolve_detector_centers_0based(args):
    """根据厂商通道翻转状态将 `DetectorCentralElement` (`0x70311033`) 精确转换为 0-based 像素中心坐标。

    经 Siemens (`C030/L004`) 与全部 14 例 GE (`C001..L048`) 实测亚像素标定验证：
    - Siemens (读取阶段已翻转横向 `u`): 1-based `c_u` 翻转后 0-based 坐标为 `nu - c_u` (如 `736 - 369.625 = 366.375`)。
    - GE (读取阶段未翻转横向 `u`): `DICOM-CT-PD` 为 GE CT750 HD 硬件 `1.25` 通道偏移写入 `(nu - 1) - k_raw` (`444.75`),
      因此真实 0-based 坐标严格为 `(nu - 1) - c_u` (`887 - 444.75 = 442.25`)。
    - 轴向 `v` 维对两家厂商均未翻转，1-based `c_v` 对应的 0-based 坐标均为 `c_v - 1.0`。
    """
    cu_raw = float(args.det_central_element[0])
    cv_raw = float(args.det_central_element[1])
    center_u = (float(args.nu) - cu_raw) if _is_u_flipped(args) else ((float(args.nu) - 1.0) - cu_raw)
    center_v = cv_raw - 1.0
    return center_u, center_v


def _build_curved_to_flat_cache(args):
    """预计算探测器重参数化（Curved/Spherical/Flat -> Centered Virtual Flat）所需的双线性插值索引与归一化权重。"""
    x_det = _detector_u_positions(args)
    z_det = _detector_v_positions(args)
    x_grid, z_grid = np.meshgrid(x_det, z_det)

    dsd = float(args.dsd)
    du = float(args.du)
    dv = float(args.dv)
    detector_shape = str(getattr(args, "detector_shape", "CYLINDRICAL")).upper()
    center_u, center_v = _resolve_detector_centers_0based(args)

    if detector_shape == "FLAT":
        col_map = x_grid / du + center_u
        row_map = z_grid / dv + center_v
    elif detector_shape == "SPHERICAL":
        radius_3d = np.sqrt(x_grid * x_grid + dsd * dsd + z_grid * z_grid)
        phi_on_det = np.arcsin(x_grid / radius_3d)
        z_on_det = (z_grid / radius_3d) * dsd
        dphi_curved = 2.0 * np.arctan(du / (2.0 * dsd))
        col_map = phi_on_det / dphi_curved + center_u
        row_map = z_on_det / dv + center_v
    else:
        # 第三代临床 MDCT 标准柱面探测器：横断面弯曲 X^2 + Y^2 = D^2，轴向平直。
        radius_xy = np.sqrt(x_grid * x_grid + dsd * dsd)
        phi_on_det = np.arctan2(x_grid, dsd)
        z_on_det = (z_grid / radius_xy) * dsd
        dphi_curved = 2.0 * np.arctan(du / (2.0 * dsd))
        col_map = phi_on_det / dphi_curved + center_u
        row_map = z_on_det / dv + center_v

    # 边界处采用钳位双线性插值（保证四邻点权重之和恒为 1.0，避免最外侧通道因零填充产生人为暗边伪影）。
    col_clamped = np.clip(col_map, 0.0, float(args.nu - 1))
    row_clamped = np.clip(row_map, 0.0, float(args.nv - 1))

    row0 = np.minimum(np.floor(row_clamped).astype(np.int32), args.nv - 2)
    col0 = np.minimum(np.floor(col_clamped).astype(np.int32), args.nu - 2)
    row1 = row0 + 1
    col1 = col0 + 1

    row_alpha = (row_clamped - row0).astype(np.float32)
    col_alpha = (col_clamped - col0).astype(np.float32)

    return {
        "row0": row0,
        "row1": row1,
        "col0": col0,
        "col1": col1,
        "wa": ((1.0 - row_alpha) * (1.0 - col_alpha)).astype(np.float32),
        "wb": ((1.0 - row_alpha) * col_alpha).astype(np.float32),
        "wc": (row_alpha * (1.0 - col_alpha)).astype(np.float32),
        "wd": (row_alpha * col_alpha).astype(np.float32),
    }


def build_curved_to_flat_cache(args):
    return _build_curved_to_flat_cache(args)


def rebin_curved_to_flat_detector_single_angle(args, proj_curved_helic, i_angle, cache=None):
    """重排单个视角下的曲面探测器投影。"""
    if cache is None:
        cache = _build_curved_to_flat_cache(args)

    grid = proj_curved_helic[i_angle]
    return (
        cache["wa"] * grid[cache["row0"], cache["col0"]]
        + cache["wb"] * grid[cache["row0"], cache["col1"]]
        + cache["wc"] * grid[cache["row1"], cache["col0"]]
        + cache["wd"] * grid[cache["row1"], cache["col1"]]
    ).astype(np.float32)


def rebin_curved_to_flat_detector(args, proj_curved_helic, inplace=False):
    """曲面探测器到虚拟平面探测器重排。当 `inplace=True` 时原地复用缓冲，节省约 11 GB 峰值内存。"""
    cache = _build_curved_to_flat_cache(args)
    proj_flat_helic = proj_curved_helic if inplace else np.empty_like(proj_curved_helic, dtype=np.float32)

    for i_angle in tqdm.tqdm(range(proj_curved_helic.shape[0]), desc="Rebin curved to flat detector"):
        proj_flat_helic[i_angle] = rebin_curved_to_flat_detector_single_angle(
            args,
            proj_curved_helic,
            i_angle,
            cache=cache,
        )

    return proj_flat_helic


def _get_rebinned_z_step_from_positions(z_positions, pitch, dv_rebinned):
    z_direction = np.sign(z_positions[-1] - z_positions[0])
    if z_direction == 0:
        z_direction = np.sign(pitch)
    if z_direction == 0:
        z_direction = 1.0
    return float(dv_rebinned * z_direction)


def resolve_z_filter_fwhm(z_filter_fwhm, args):
    """解析轴向抗混叠 SSP 滤波宽度 [mm]。

    `auto` 策略：
    - 无轴向飞焦点 (`has_z_ffs=False`) 的 GE 64/32 排螺旋扫描默认启用 `1.15 mm` 三角轴向滤波，
      抑制空洞高梯度边缘的轴向 Nyquist 混叠风车纹（对齐临床 1.25 mm 薄层 SSP）。
    - 带轴向飞焦点 (`has_z_ffs=True`) 的 Siemens 扫描已具备双倍轴向采样密度，默认设为 `0.0 mm`。
    """
    if z_filter_fwhm is None:
        return 0.0
    if isinstance(z_filter_fwhm, str) and z_filter_fwhm.strip().lower() == "auto":
        has_z_ffs = bool(getattr(args, "has_z_ffs", False))
        mfg = str(getattr(args, "manufacturer", "")).upper()
        if (not has_z_ffs) and mfg.startswith("GE"):
            return 1.15
        return 0.0
    val = float(z_filter_fwhm)
    if val < 0.0:
        raise ValueError(f"`z_filter_fwhm` must be >= 0, got {z_filter_fwhm}.")
    return val


def _fan_rebin_cache(args):
    """缓存螺旋轨迹 -> 2D 扇束重排中与视角无关的几何向量。"""
    z_positions = np.asarray(args.z_positions, dtype=np.float64)
    dz_ffs = np.asarray(getattr(args, "dz_ffs", np.zeros_like(z_positions)), dtype=np.float64)
    if dz_ffs.shape != z_positions.shape:
        dz_ffs = np.zeros_like(z_positions)
    z_effective = z_positions + dz_ffs

    angles = np.asarray(args.angles, dtype=np.float64)
    dphi_view = float((angles[-1] - angles[0]) / max(1, len(angles) - 1))

    z_step = _get_rebinned_z_step_from_positions(z_positions, args.pitch, args.dv_rebinned)
    z_start = float(getattr(args, "z_start_rebinned", z_positions[0]))
    z_resampled = z_start + np.arange(args.nz_rebinned, dtype=np.float64) * z_step

    u_positions = _detector_u_positions(args)
    dsd = float(args.dsd)
    dso = float(args.dso)
    scale_base = u_positions * u_positions + dsd * dsd
    gamma = np.arctan2(u_positions, dsd)

    # 若读取阶段翻转了 `u`（Siemens），重排域第 `j` 列在下游重建翻转后对应 `-gamma(j)`，共轭角偏移取 `+2*gamma`。
    conj_sign = +1.0 if _is_u_flipped(args) else -1.0
    conj_offset = (np.pi + conj_sign * 2.0 * gamma) / dphi_view

    rebin_mode = str(getattr(args, "rebin_mode", "mci180")).lower()
    z_filter_fwhm = resolve_z_filter_fwhm(getattr(args, "z_filter_fwhm", "auto"), args)

    return {
        "z_positions": z_positions,
        "z_effective": z_effective,
        "z_step": z_step,
        "z_start": z_start,
        "z_resampled": z_resampled,
        "half_pitch": float(0.5 * abs(args.pitch)),
        "abs_pitch": float(abs(args.pitch)),
        "scale_base": scale_base.astype(np.float32),
        "scale_num": np.sqrt(scale_base).astype(np.float32),
        "geom_factor": (scale_base / (dso * dsd)).astype(np.float32),
        "col_idx": np.arange(args.nu, dtype=np.int32)[None, :],
        "col_rev_idx": (args.nu - 1 - np.arange(args.nu, dtype=np.int32))[None, :],
        "u_arange": np.arange(args.nu, dtype=np.int32),
        "conj_offset": conj_offset.astype(np.float64),
        "v_min": float((-args.nv / 2.0 + 0.5) * args.dv),
        "rebin_mode": rebin_mode,
        "z_filter_fwhm": float(z_filter_fwhm),
    }


def build_fan_rebin_cache(args):
    return _fan_rebin_cache(args)


def _interp_detector_rows_clamped(projection, v_precise, cache, args, reverse_u=False):
    """在探测器 `v` 方向上执行向量化逐列线性插值。"""
    row_position = (v_precise - cache["v_min"]) / float(args.dv)
    row_position = np.clip(row_position, 0.0, float(args.nv - 1))

    row0 = np.floor(row_position).astype(np.int32)
    row1 = np.minimum(row0 + 1, args.nv - 1)
    alpha = (row_position - row0).astype(np.float32)

    cols = cache["col_rev_idx"] if reverse_u else cache["col_idx"]
    sample0 = projection[row0, cols]
    sample1 = projection[row1, cols]
    return (1.0 - alpha) * sample0 + alpha * sample1


def _rebin_ssrb360_at_z_vector(args, proj_helic, s_angle, z_targets, cache):
    """经典全扫描 2pi 单层重排（修复了换圈边界 `floor/ceil` 越界覆写 Bug，严格选取最近圈源点）。"""
    n_proj = proj_helic.shape[0]
    nz = len(z_targets)
    nu = int(args.nu)
    out = np.zeros((nu, nz), dtype=np.float32)

    proj_indices = np.arange(s_angle, n_proj, args.rotview, dtype=np.int32)
    if len(proj_indices) == 0:
        return out

    z_sources = cache["z_effective"][proj_indices]  # [K]
    # 对每个目标 slice 严格匹配 |z_source - z_target| 最小的螺旋圈，杜绝相邻圈边界越界覆盖。
    dz_all = z_sources[:, None] - z_targets[None, :]  # [K, nz]
    nearest_turn = np.argmin(np.abs(dz_all), axis=0)  # [nz]
    nearest_dz = dz_all[nearest_turn, np.arange(nz)]
    valid_mask = np.abs(nearest_dz) <= cache["half_pitch"]

    for turn_idx in np.unique(nearest_turn[valid_mask]):
        slice_mask = valid_mask & (nearest_turn == turn_idx)
        z_sub = z_targets[slice_mask]
        delta_z = (z_sources[turn_idx] - z_sub).astype(np.float32)[:, None]
        v_precise = delta_z * cache["geom_factor"][None, :]
        v_interp = _interp_detector_rows_clamped(
            proj_helic[proj_indices[turn_idx]],
            v_precise,
            cache,
            args,
            reverse_u=False,
        )
        scale_den = np.sqrt(cache["scale_base"][None, :] + v_precise * v_precise)
        block = (cache["scale_num"][None, :] / scale_den) * v_interp
        out[:, slice_mask] = block.T.astype(np.float32)

    return out


def _build_mci180_candidates_for_angle(args, n_proj, s_angle, cache):
    """为单个输出扇束角构建全部直接圈与共轭对向圈候选源描述子。"""
    rotview = int(args.rotview)
    nu = int(args.nu)
    z_eff = cache["z_effective"]
    conj_offset = cache["conj_offset"]

    n_turns_max = n_proj // rotview + 2
    candidates = []
    z_rows = []

    for k in range(-1, n_turns_max):
        md = int(k * rotview + s_angle)
        if 0 <= md < n_proj:
            candidates.append(("direct", md, None, None, None))
            z_rows.append(np.full(nu, z_eff[md], dtype=np.float64))

        mc_f = k * rotview + s_angle + conj_offset
        valid_m = (mc_f >= 0.0) & (mc_f <= float(n_proj - 1) - 1e-5)
        if np.any(valid_m):
            mc0 = np.clip(np.floor(mc_f).astype(np.int32), 0, max(0, n_proj - 2))
            mc1 = np.minimum(mc0 + 1, n_proj - 1)
            aw = np.clip(mc_f - mc0, 0.0, 1.0).astype(np.float32)
            zc = (1.0 - aw) * z_eff[mc0] + aw * z_eff[mc1]
            candidates.append(("conj", None, mc0, mc1, aw))
            z_rows.append(np.where(valid_m, zc, 1e12))

    if not candidates:
        return [], np.empty((0, nu), dtype=np.float64)
    return candidates, np.stack(z_rows, axis=0)


def _rebin_mci180_fused_single_angle(args, proj_helic, s_angle, cache, prebuilt_cands=None):
    """L2 缓存友好的无 GIL 融合式共轭射线锥束 `180-MCI` + `cos^2` 羽化重排（同时支持单点与 3 点亚网格轴向 SSP 滤波）。

    性能优化原理（数值结果与逐次调用等价，浮点差异 < 5e-6）：
    1. 共轭圈二维探测帧惰性缓存 (`frames[cid]`): 对每个命中的共轭圈仅提取并角度插值一次 `[nv, nu]` (约 225 KB)，
       在所有轴向分块与 3 点亚网格采样 (`z - d, z, z + d`) 之间直接复用 L2 缓存，避免跨数 GB 原始投影的重复三维随机访存；
    2. 交错亚网格分块 + 局部重叠圈预筛选 (`local_ids`) + 紧凑活跃切片带 (`[b0:b1]`): 仅在命中的矩形子带上执行纯 C 层向量化计算，
       全程释放 Python GIL，在大体积全扫描上实现逾 3x 无损加速。
    """
    n_proj = proj_helic.shape[0]
    nu = int(args.nu)
    nv = int(args.nv)
    dv = float(args.dv)
    v_min = float(cache["v_min"])
    geom_factor = cache["geom_factor"].reshape(1, -1)
    scale_num = cache["scale_num"].reshape(1, -1)
    scale_base = cache["scale_base"].reshape(1, -1)
    urev = cache["col_rev_idx"].ravel()
    u_arange = cache["u_arange"].reshape(1, -1)

    if prebuilt_cands is None:
        candidates, z_cands = _build_mci180_candidates_for_angle(args, n_proj, s_angle, cache)
    else:
        candidates, z_cands = prebuilt_cands

    z_res = cache["z_resampled"]
    nz = len(z_res)
    if len(candidates) == 0 or nz == 0:
        return np.zeros((nu, nz), dtype=np.float32)

    fwhm = float(cache["z_filter_fwhm"])
    use_3tap = fwhm > 0.0
    if use_3tap:
        delta = 0.5 * fwhm
        z_inter = np.stack([z_res - delta, z_res, z_res + delta], axis=1).ravel()
    else:
        z_inter = z_res

    n_tot = len(z_inter)
    valid_cand_mask = z_cands < 1e11
    cand_z_min = np.min(np.where(valid_cand_mask, z_cands, np.inf), axis=1)
    cand_z_max = np.max(np.where(valid_cand_mask, z_cands, -np.inf), axis=1)
    z_margin = 1.35 * abs(float(args.pitch)) + 5.0

    frames = [None] * len(candidates)

    def _get_candidate_frame(cid):
        fr = frames[cid]
        if fr is None:
            kind, md, mc0, mc1, aw = candidates[cid]
            if kind == "direct":
                fr = proj_helic[md]
            else:
                p0 = proj_helic[mc0, :, urev]
                p1 = proj_helic[mc1, :, urev]
                fr = np.ascontiguousarray(((1.0 - aw[:, None]) * p0 + aw[:, None] * p1).T, dtype=np.float32)
            frames[cid] = fr
        return fr

    out_all = np.empty((n_tot, nu), dtype=np.float32)
    chunk_size = 192 if use_3tap else 64

    for z_start_idx in range(0, n_tot, chunk_size):
        z_stop_idx = min(z_start_idx + chunk_size, n_tot)
        z_chunk = z_inter[z_start_idx:z_stop_idx]
        bsz = z_stop_idx - z_start_idx

        z_lo = float(np.min(z_chunk)) - z_margin
        z_hi = float(np.max(z_chunk)) + z_margin
        local_ids = np.nonzero((cand_z_max >= z_lo) & (cand_z_min <= z_hi))[0]
        if len(local_ids) < 2:
            local_ids = np.arange(len(candidates), dtype=np.int64)

        z_cands_loc = z_cands[local_ids].astype(np.float32)
        valid_c = valid_cand_mask[local_ids][:, None, :]
        dz = z_cands_loc[:, None, :] - z_chunk[None, :, None].astype(np.float32)

        pos_dz = np.where((dz >= 0.0) & valid_c, dz, np.float32(1e12))
        neg_dz = np.where((dz < 0.0) & valid_c, -dz, np.float32(1e12))

        ip_loc = np.argmin(pos_dz, axis=0)
        in_loc = np.argmin(neg_dz, axis=0)

        dp = np.take_along_axis(pos_dz, ip_loc[None, :, :], axis=0)[0]
        dn = np.take_along_axis(neg_dz, in_loc[None, :, :], axis=0)[0]

        vp_val = np.zeros((bsz, nu), dtype=np.float32)
        vn_val = np.zeros((bsz, nu), dtype=np.float32)

        for loc_idx in range(len(local_ids)):
            cid = int(local_ids[loc_idx])
            if not np.any(valid_cand_mask[cid]):
                continue
            mask_p = (ip_loc == loc_idx) & (dp < 1e11)
            mask_n = (in_loc == loc_idx) & (dn < 1e11)
            row_hit = np.any(mask_p | mask_n, axis=1)
            if not np.any(row_hit):
                continue
            hit_rows = np.nonzero(row_hit)[0]
            b0, b1 = int(hit_rows[0]), int(hit_rows[-1]) + 1

            dz_sub = (z_cands[cid][None, :] - z_chunk[b0:b1, None]).astype(np.float32)
            vp_sub = dz_sub * geom_factor
            sc_sub = scale_num / np.sqrt(scale_base + vp_sub * vp_sub)
            row_pos = np.clip((vp_sub - v_min) / dv, 0.0, float(nv - 1))
            r0 = np.floor(row_pos).astype(np.int32)
            r1 = np.minimum(r0 + 1, nv - 1)
            alpha = (row_pos - r0).astype(np.float32)

            fr = _get_candidate_frame(cid)
            block_val = sc_sub * ((1.0 - alpha) * fr[r0, u_arange] + alpha * fr[r1, u_arange])

            mp_sub = mask_p[b0:b1]
            mn_sub = mask_n[b0:b1]
            if np.any(mp_sub):
                vp_val[b0:b1][mp_sub] = block_val[mp_sub]
            if np.any(mn_sub):
                vn_val[b0:b1][mn_sub] = block_val[mn_sub]

        has_p = dp < 1e11
        has_n = dn < 1e11
        both = has_p & has_n

        t_frac = np.where(
            both,
            dp / np.maximum(dp + dn, 1e-8),
            np.where(has_p, 0.0, 1.0),
        )
        wp = (np.cos(0.5 * np.pi * t_frac) ** 2).astype(np.float32)
        out_all[z_start_idx:z_stop_idx] = np.where(has_p | has_n, wp * vp_val + (1.0 - wp) * vn_val, 0.0)

    if use_3tap:
        out_3 = out_all.reshape(nz, 3, nu)
        return np.ascontiguousarray(
            (0.25 * out_3[:, 0, :] + 0.50 * out_3[:, 1, :] + 0.25 * out_3[:, 2, :]).T,
            dtype=np.float32,
        )
    return np.ascontiguousarray(out_all.T, dtype=np.float32)


def rebin_helical_to_fan_beam_trajectory_single_angle(args, proj_helic, s_angle, cache=None):
    """对单个输出扇束角完成螺旋轨迹 -> 2D 扇束正弦图重排（支持 `mci180` / `ssrb360` 与轴向 SSP `z`-filtering）。"""
    if cache is None:
        cache = _fan_rebin_cache(args)

    z_resampled = cache["z_resampled"]
    mode = cache["rebin_mode"]
    fwhm = cache["z_filter_fwhm"]

    if mode == "ssrb360":
        if fwhm <= 0.0:
            return _rebin_ssrb360_at_z_vector(args, proj_helic, s_angle, z_resampled, cache)
        delta = 0.5 * fwhm
        return (
            0.25 * _rebin_ssrb360_at_z_vector(args, proj_helic, s_angle, z_resampled - delta, cache)
            + 0.50 * _rebin_ssrb360_at_z_vector(args, proj_helic, s_angle, z_resampled, cache)
            + 0.25 * _rebin_ssrb360_at_z_vector(args, proj_helic, s_angle, z_resampled + delta, cache)
        ).astype(np.float32)

    if mode != "mci180":
        raise ValueError(f"Unsupported `rebin_mode`: {mode}. Expected 'mci180' or 'ssrb360'.")

    prebuilt = _build_mci180_candidates_for_angle(args, proj_helic.shape[0], s_angle, cache)
    return _rebin_mci180_fused_single_angle(args, proj_helic, s_angle, cache, prebuilt_cands=prebuilt)


def rebin_helical_to_fan_beam_trajectory(args, proj_helic):
    """串行执行螺旋锥束到 2D 扇束轨迹重排。"""
    cache = _fan_rebin_cache(args)
    proj_rebinned = np.empty((args.rotview, args.nu, args.nz_rebinned), dtype=np.float32)

    for s_angle in tqdm.tqdm(range(args.rotview), desc=f"Rebin helical to fan-beam ({cache['rebin_mode']})"):
        proj_rebinned[s_angle] = rebin_helical_to_fan_beam_trajectory_single_angle(
            args,
            proj_helic,
            s_angle,
            cache=cache,
        )

    return proj_rebinned
