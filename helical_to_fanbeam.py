# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Chenhe Du. Modified and refactored from faebstn96/helix2fan (Apache-2.0);
# see NOTICE and LICENSE.md for attribution and license details.

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import tqdm
from joblib import Parallel, delayed

from utils.helper import save_to_tiff_stack_with_metadata
from utils.read_data import read_dicom
from utils.rebinning_functions import (
    build_curved_to_flat_cache,
    build_fan_rebin_cache,
    rebin_curved_to_flat_detector,
    rebin_curved_to_flat_detector_single_angle,
    rebin_helical_to_fan_beam_trajectory,
    rebin_helical_to_fan_beam_trajectory_single_angle,
    resolve_z_filter_fwhm,
)


def _attach_geometry(args, geometry):
    """把读取阶段恢复出的几何量附加到 argparse namespace。"""
    for key, value in geometry.items():
        setattr(args, key, value)
    args.resolved_z_filter_fwhm = float(resolve_z_filter_fwhm(args.z_filter_fwhm, args))


def _split_indices(length, n_jobs):
    """把角度维均匀切成若干静态块。"""
    n_chunks = max(1, min(int(n_jobs), int(length)))
    return [chunk for chunk in np.array_split(np.arange(length, dtype=np.int32), n_chunks) if len(chunk) > 0]


def _rebin_curved_chunk(args, raw_projections, proj_flat_detector, angle_indices, cache):
    """线程工作函数：处理一段曲面到平面的视角块（支持原地覆写节省内存）。"""
    for i_angle in angle_indices:
        idx = int(i_angle)
        proj_flat_detector[idx] = rebin_curved_to_flat_detector_single_angle(
            args,
            raw_projections,
            idx,
            cache=cache,
        )


def _parallel_rebin_curved_to_flat(args, raw_projections, inplace=False):
    """多线程执行 curved-detector -> flat-detector 重排。"""
    cache = build_curved_to_flat_cache(args)
    angle_chunks = _split_indices(raw_projections.shape[0], args.n_jobs)
    proj_flat_detector = raw_projections if inplace else np.empty_like(raw_projections, dtype=np.float32)
    Parallel(n_jobs=args.n_jobs, prefer="threads", require="sharedmem")(
        delayed(_rebin_curved_chunk)(
            args,
            raw_projections,
            proj_flat_detector,
            angle_chunk,
            cache,
        )
        for angle_chunk in tqdm.tqdm(angle_chunks, desc="Rebin curved to flat detector")
    )
    return proj_flat_detector


def _rebin_fan_chunk(args, proj_flat_detector, proj_fan_geometry, s_angles, cache):
    """线程工作函数：处理一段 fan-angle 的螺旋到扇束重排。"""
    for s_angle in s_angles:
        proj_fan_geometry[int(s_angle)] = rebin_helical_to_fan_beam_trajectory_single_angle(
            args,
            proj_flat_detector,
            int(s_angle),
            cache=cache,
        )


def _parallel_rebin_helical_to_fan(args, proj_flat_detector):
    """多线程执行 helical cone-beam -> 2D fan-beam 重排。"""
    cache = build_fan_rebin_cache(args)
    s_angle_chunks = _split_indices(args.rotview, args.n_jobs)
    proj_fan_geometry = np.empty((args.rotview, args.nu, args.nz_rebinned), dtype=np.float32)
    Parallel(n_jobs=args.n_jobs, prefer="threads", require="sharedmem")(
        delayed(_rebin_fan_chunk)(
            args,
            proj_flat_detector,
            proj_fan_geometry,
            s_angle_chunk,
            cache,
        )
        for s_angle_chunk in tqdm.tqdm(
            s_angle_chunks,
            desc=f"Rebin helical to fan-beam ({cache['rebin_mode']})",
        )
    )
    return proj_fan_geometry


def run(args):
    """执行完整的重排主流程。"""
    print(f"Processing scan {args.scan_id}.")

    # 1. 读取 DICOM-CT-PD 原始投影，并恢复精确的 float64 扫描几何。
    raw_projections, geometry = read_dicom(args)
    _attach_geometry(args, geometry)

    if args.save_all:
        save_path = Path(args.path_out) / f"{args.scan_id}_curved_helix_projections.tif"
        save_to_tiff_stack_with_metadata(raw_projections, save_path, metadata=vars(args))

    # 2. 曲面探测器 -> 居中虚拟平面探测器重排。
    # 非 `--save_all` 模式下直接原地复用 `raw_projections` 内存，避免双份 11 GB 大数组驻留。
    inplace_stage1 = not bool(args.save_all)
    if args.no_multiprocessing or args.n_jobs == 1:
        proj_flat_detector = rebin_curved_to_flat_detector(args, raw_projections, inplace=inplace_stage1)
    else:
        proj_flat_detector = _parallel_rebin_curved_to_flat(args, raw_projections, inplace=inplace_stage1)

    if args.save_all:
        save_path = Path(args.path_out) / f"{args.scan_id}_flat_helix_projections.tif"
        save_to_tiff_stack_with_metadata(proj_flat_detector, save_path, metadata=vars(args))
        sitk.WriteImage(
            sitk.GetImageFromArray(proj_flat_detector),
            f"{args.path_out}/{args.scan_id}_flat_helix_projections.nii.gz",
        )

    # 3. 螺旋轨迹投影重排为 2D fan-beam 正弦图堆栈（默认采用无接缝共轭射线 `mci180` + `cos^2` 羽化）。
    if args.no_multiprocessing or args.n_jobs == 1:
        proj_fan_geometry = rebin_helical_to_fan_beam_trajectory(args, proj_flat_detector)
    else:
        proj_fan_geometry = _parallel_rebin_helical_to_fan(args, proj_flat_detector)

    save_path = Path(args.path_out) / f"{args.scan_id}_flat_fan_projections.tif"
    save_to_tiff_stack_with_metadata(proj_fan_geometry, save_path, metadata=vars(args))
    sitk.WriteImage(
        sitk.GetImageFromArray(proj_fan_geometry),
        f"{args.path_out}/{args.scan_id}_flat_fan_projections.nii.gz",
    )

    print(
        f"Finished ({args.rebin_mode}, z_filter_fwhm={args.resolved_z_filter_fwhm:.2f} mm, "
        f"shape={tuple(proj_fan_geometry.shape)}). Results saved at {save_path.resolve()}."
    )
    return proj_fan_geometry


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path_dicom", type=str, required=True, help="Local path of helical projection data.")
    parser.add_argument("--path_out", type=str, default="out", help="Output path of rebinned data.")
    parser.add_argument("--scan_id", type=str, default="scan_001", help="Custom scan ID.")
    parser.add_argument(
        "--idx_proj_start",
        type=int,
        default=0,
        help="First index of helical projections that are processed.",
    )
    parser.add_argument(
        "--idx_proj_stop",
        type=int,
        default=None,
        help="End index (exclusive) of helical projections processed; defaults to None (all projections).",
    )
    parser.add_argument(
        "--rebin_mode",
        type=str,
        default="mci180",
        choices=["mci180", "ssrb360"],
        help="Helical rebinning algorithm: 'mci180' (conjugate-ray 180-MCI with cos^2 feathering) or 'ssrb360'.",
    )
    parser.add_argument(
        "--z_filter_fwhm",
        type=str,
        default="auto",
        help="Axial triangular SSP filter width [mm] ('auto' -> 1.15 mm for non-FFS GE, 0.0 for z-FFS Siemens).",
    )
    parser.add_argument(
        "--z_spacing",
        type=str,
        default="1.0",
        help="Rebinned axial slice spacing [mm], or 'native' for native isocenter detector row thickness.",
    )
    parser.add_argument(
        "--no_crop_valid_z",
        dest="no_crop_valid_z",
        action="store_true",
        help="Keep incomplete half-pitch boundary slices at scan start and scan end.",
    )
    parser.add_argument("--save_all", dest="save_all", action="store_true", help="Save intermediate results.")
    parser.add_argument(
        "--no_multiprocessing",
        dest="no_multiprocessing",
        action="store_true",
        help="Switch off multithreading and run serially.",
    )
    parser.add_argument("--n_jobs", type=int, default=8, help="Number of CPU threads used for loading and rebinning.")
    run(parser.parse_args())
