# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Chenhe Du. Modified and refactored from faebstn96/helix2fan (Apache-2.0);
# see NOTICE and LICENSE.md for attribution and license details.

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from tqdm import tqdm

from utils.helper import load_tiff_stack_with_metadata, save_to_json, save_to_tiff_stack
from utils.iterative_reconstruction import (
    build_exact_fan_to_parallel_context,
    build_fanbeam_operator,
    precompute_iterative_weights,
    prepare_sinogram_batch,
    reconstruct_batch,
)
from utils.recon_utils import (
    build_recon_geometry,
    build_recon_tag,
    require_projection_metadata,
    resolve_device,
    resolve_flip_u_setting,
    save_preview_figure,
    set_image_geometry,
)


def _reconstruct_volume(args, projections, metadata, flip_u_for_recon, device):
    """按 batch 组织 slice 并调用统一 GPU 重建后端，几何与迭代归一化权重仅在循环外初始化一次。"""
    method = str(args.method).lower()
    fbp_mode = str(getattr(args, "fbp_mode", "exact")).lower()
    center = (float(getattr(args, "center_x", 0.0)), float(getattr(args, "center_y", 0.0)))
    batch_size = max(1, min(int(args.batch_size), projections.shape[2]))

    radon = build_fanbeam_operator(
        metadata,
        det_count=projections.shape[1],
        image_size=args.image_size,
        voxel_size=args.voxel_size,
        device=device,
        center=center,
    )

    fan_to_par_ctx = None
    if method == "fbp" and fbp_mode == "exact":
        fan_to_par_ctx = build_exact_fan_to_parallel_context(
            metadata,
            det_count=projections.shape[1],
            image_size=args.image_size,
            voxel_size=args.voxel_size,
            device=device,
            center=center,
        )

    precomputed_weights = precompute_iterative_weights(
        radon=radon,
        method=method,
        num_angles=projections.shape[0],
        image_size=args.image_size,
        det_count=projections.shape[1],
        num_subsets=args.num_subsets,
        device=device,
    )

    num_slices = int(projections.shape[2])
    image_size = int(args.image_size)
    det_count = int(projections.shape[1])
    antitrunc_ch = int(getattr(args, "antitruncation_channels", 28))

    # 当显存充裕时，一次性将连续 `[angle, det, slice]` 正弦图拷入 GPU 并在显存内完成高速 `permute(2, 0, 1)`，
    # 避免 CPU 端在末尾维度跨步切片导致的数十秒缓存失配开销（显存不足时自动退化为逐 batch 传输）。
    gpu_sinograms_all = None
    if str(device).startswith("cuda") and torch.cuda.is_available():
        try:
            dev_obj = torch.device(device)
            dev_idx = torch.cuda.current_device() if dev_obj.index is None else dev_obj.index
            free_vram, _ = torch.cuda.mem_get_info(dev_idx)
            proj_bytes = int(np.prod(projections.shape)) * 4
            if proj_bytes * 2.5 + (512 * 1024 * 1024) < free_vram:
                sino_host = np.array(projections, dtype=np.float32, copy=not projections.flags.writeable)
                sino_gpu = torch.from_numpy(sino_host).to(device=device, dtype=torch.float32)
                if flip_u_for_recon:
                    sino_gpu = torch.flip(sino_gpu, dims=[1])
                gpu_sinograms_all = sino_gpu.permute(2, 0, 1).contiguous()
                del sino_gpu
        except Exception:
            gpu_sinograms_all = None

    recon_out = np.empty((num_slices, image_size, image_size), dtype=np.float32)
    batch_iterator = range(0, num_slices, batch_size)
    desc = f"Reconstructing slices ({method})"

    for start_idx in tqdm(batch_iterator, desc=desc):
        stop_idx = min(start_idx + batch_size, num_slices)
        if gpu_sinograms_all is not None:
            sinogram_batch = gpu_sinograms_all[start_idx:stop_idx]
        else:
            sinogram_batch = prepare_sinogram_batch(
                projections,
                start_idx,
                stop_idx,
                flip_u_for_recon=flip_u_for_recon,
                device=device,
            )

        with torch.no_grad():
            recon_batch = reconstruct_batch(
                radon=radon,
                sinograms=sinogram_batch,
                method=method,
                image_size=image_size,
                det_count=det_count,
                num_iters=args.num_iters,
                relaxation=args.relaxation,
                num_subsets=args.num_subsets,
                fbp_filter=args.fbp_filter,
                enforce_nonnegativity=args.enforce_nonnegativity,
                fbp_mode=fbp_mode,
                fan_to_par_ctx=fan_to_par_ctx,
                antitruncation_channels=antitrunc_ch,
                precomputed_weights=precomputed_weights,
            )

        recon_out[start_idx:stop_idx] = recon_batch.detach().cpu().numpy()

    return recon_out


def _convert_to_hu(recon, metadata):
    """按水线衰减系数在 `float32` 原位空间换算为 HU，并做 `int16` 饱和钳位防止高密度金属溢出回绕。"""
    hu_factor = float(metadata.get("hu_factor", 0.0186))
    scale = np.float32(1000.0 / hu_factor)
    hu_float = np.asarray(recon, dtype=np.float32) * scale
    hu_float -= np.float32(1000.0)
    np.rint(hu_float, out=hu_float)
    np.clip(hu_float, -32768.0, 32767.0, out=hu_float)
    return hu_float.astype(np.int16)


def _save_reconstruction_outputs(
    path_out,
    scan_id,
    recon_tag,
    voxel_size,
    recon_float,
    recon_hu,
    spacing,
    origin,
    direction,
):
    """同时写出浮点线衰减系数 NIfTI、HU NIfTI 与 HU TIFF（与 README 规范完全对齐）。"""
    recon_float_image = sitk.GetImageFromArray(recon_float)
    set_image_geometry(recon_float_image, spacing, origin, direction)
    sitk.WriteImage(
        recon_float_image,
        str(path_out / f"{scan_id}_recon_{recon_tag}_{voxel_size}.nii.gz"),
    )

    recon_hu_image = sitk.GetImageFromArray(recon_hu)
    set_image_geometry(recon_hu_image, spacing, origin, direction)
    sitk.WriteImage(
        recon_hu_image,
        str(path_out / f"{scan_id}_recon_HU_{recon_tag}_{voxel_size}.nii.gz"),
    )

    save_to_tiff_stack(recon_hu, path_out / f"{scan_id}_recon_{recon_tag}.tif")


def _build_output_metadata(args, metadata, spacing, origin, direction, flip_u_for_recon, device):
    metadata_out = dict(metadata)
    metadata_out.update(
        {
            "recon_method": str(args.method).lower(),
            "recon_fbp_mode": str(getattr(args, "fbp_mode", "exact")).lower(),
            "recon_antitruncation_channels": int(getattr(args, "antitruncation_channels", 28)),
            "recon_num_iters": int(args.num_iters),
            "recon_relaxation": float(args.relaxation),
            "recon_num_subsets": int(args.num_subsets),
            "recon_batch_size": int(args.batch_size),
            "recon_enforce_nonnegativity": bool(args.enforce_nonnegativity),
            "recon_image_size": int(args.image_size),
            "recon_voxel_size": float(args.voxel_size),
            "recon_center_mm": [float(getattr(args, "center_x", 0.0)), float(getattr(args, "center_y", 0.0))],
            "recon_spacing": list(spacing),
            "recon_origin": list(origin),
            "recon_direction": list(direction),
            "recon_coordinate_system": "algorithmic physical mm coordinates around gantry isocenter",
            "flip_u_for_recon_resolved": bool(flip_u_for_recon),
            "device": device,
            "fbp_filter": args.fbp_filter,
        }
    )
    return metadata_out


def run_reco(args):
    """重建脚本主入口。"""
    path_out = Path(args.path_out)
    path_out.mkdir(parents=True, exist_ok=True)

    projections, metadata = load_tiff_stack_with_metadata(Path(args.path_proj))
    require_projection_metadata(metadata)

    flip_u_for_recon = resolve_flip_u_setting(args.flip_u_for_recon, metadata)
    device = resolve_device(args.device)
    recon_tag = build_recon_tag(
        method=args.method,
        fbp_filter=args.fbp_filter,
        num_iters=args.num_iters,
        relaxation=args.relaxation,
        num_subsets=args.num_subsets,
        enforce_nonnegativity=args.enforce_nonnegativity,
        fbp_mode=getattr(args, "fbp_mode", "exact"),
    )

    recon = _reconstruct_volume(args, projections, metadata, flip_u_for_recon, device)
    recon_hu = _convert_to_hu(recon, metadata)

    center = (float(getattr(args, "center_x", 0.0)), float(getattr(args, "center_y", 0.0)))
    spacing, origin, direction = build_recon_geometry(
        args.voxel_size,
        metadata,
        center=center,
        image_size=args.image_size,
    )

    _save_reconstruction_outputs(
        path_out=path_out,
        scan_id=args.scan_id,
        recon_tag=recon_tag,
        voxel_size=args.voxel_size,
        recon_float=recon,
        recon_hu=recon_hu,
        spacing=spacing,
        origin=origin,
        direction=direction,
    )

    metadata_out = _build_output_metadata(args, metadata, spacing, origin, direction, flip_u_for_recon, device)
    save_to_json(metadata_out, path_out / f"{args.scan_id}_metadata.json")
    save_preview_figure(path_out / "example_recon.png", projections, recon_hu, args.method)

    print(f"Reconstruction saved to {path_out}.")
    return projections, recon_hu, metadata_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path_proj", type=str, required=True, help="Local path of fan beam projection data.")
    parser.add_argument("--path_out", type=str, default="out", help="Output path of reconstructed data.")
    parser.add_argument("--scan_id", type=str, default="L067", help="Custom scan ID.")
    parser.add_argument("--image_size", type=int, default=512, help="Size of reconstructed image.")
    parser.add_argument("--voxel_size", type=float, default=1.0, help="In-slice voxel size [mm].")
    parser.add_argument("--center_x", type=float, default=0.0, help="Reconstruction target center X offset [mm].")
    parser.add_argument("--center_y", type=float, default=0.0, help="Reconstruction target center Y offset [mm].")
    parser.add_argument(
        "--method",
        type=str,
        default="fbp",
        choices=["fbp", "cg", "art", "sart", "sirt"],
        help="Reconstruction algorithm.",
    )
    parser.add_argument(
        "--fbp_mode",
        type=str,
        default="exact",
        choices=["exact", "fanbeam_adjoint"],
        help="FBP backprojection mode: 'exact' (GPU fan-to-parallel analytic FBP) or 'fanbeam_adjoint'.",
    )
    parser.add_argument(
        "--antitruncation_channels",
        type=int,
        default=28,
        help="Short-range raised-cosine edge extrapolation width [channels] to suppress FOV truncation rings (0=off).",
    )
    parser.add_argument("--num_iters", type=int, default=20, help="Number of iterations for iterative methods.")
    parser.add_argument("--relaxation", type=float, default=1.0, help="Relaxation parameter used by ART/SART/SIRT.")
    parser.add_argument("--num_subsets", type=int, default=8, help="Number of ordered subsets used by SART.")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Number of slices reconstructed together as one torch-radon batch.",
    )
    parser.add_argument(
        "--enforce_nonnegativity",
        action="store_true",
        help="Clamp iterative reconstruction updates to non-negative values.",
    )
    parser.add_argument(
        "--flip_u_for_recon",
        type=str,
        choices=["auto", "true", "false"],
        default="auto",
        help="Whether to flip detector-u before reconstruction.",
    )
    parser.add_argument(
        "--fbp_filter",
        type=str,
        default="hann",
        choices=["ram-lak", "ramp", "shepp-logan", "cosine", "hamming", "hann"],
        help="Filter used for FBP.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda"],
        help="Device used for torch-radon reconstruction.",
    )
    run_reco(parser.parse_args())
