import time
from typing import Dict, Optional

import numpy as np
import open3d as o3d
import torch
import torch as th

import utils.chamfer_render_physics as crp
from utils.input_cache import FixedInputCache, PicassoLocalRefinementCache
from utils.renderer import TorchVoxelMaskRenderer


def fpd(pc: np.ndarray, seed: int = 0):
    """Approximate furthest-pair distance using random subsampling."""
    n_points = pc.shape[0]
    sample_n = int(np.sqrt(n_points))
    rng = np.random.default_rng(seed)
    rand_idx = rng.choice(n_points, size=sample_n, replace=False)

    max_d = 0.0
    furthest_pair = (None, None)
    for i in range(sample_n):
        for j in range(i + 1, sample_n):
            a, b = rand_idx[i], rand_idx[j]
            d = np.linalg.norm(pc[a] - pc[b])
            if d > max_d:
                max_d = d
                furthest_pair = (pc[a], pc[b])
    return max_d, furthest_pair


def compute_robust_t_init(
    depth_img: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    depth_scale: float = 1.0,
    percentile_low: float = 5,
    percentile_high: float = 95,
):
    """Compute a translation seed from masked depth."""
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    v_coords, u_coords = np.where(mask > 0)
    if len(v_coords) == 0:
        raise ValueError("Empty mask - cannot compute t_init")

    depths = depth_img[v_coords, u_coords].astype(np.float64) / depth_scale
    valid_mask = (depths > 0.01) & (depths < 50.0)
    if valid_mask.sum() < 1:
        raise ValueError("Insufficient valid depth points in mask")

    u_coords = u_coords[valid_mask]
    v_coords = v_coords[valid_mask]
    depths = depths[valid_mask]

    x = (u_coords - cx) * depths / fx
    y = (v_coords - cy) * depths / fy
    z = depths
    pts_3d = np.stack([x, y, z], axis=1)

    z_min = np.percentile(z, percentile_low)
    z_max = np.percentile(z, percentile_high)
    keep = (z >= z_min) & (z <= z_max)
    pts_filtered = pts_3d[keep]

    if len(pts_filtered) < 10:
        z_min = np.percentile(z, 10)
        z_max = np.percentile(z, 90)
        keep = (z >= z_min) & (z <= z_max)
        pts_filtered = pts_3d[keep]

    t_init = pts_filtered.mean(axis=0)
    return t_init, pts_filtered


def fast_filter_depth_points(
    pts_3d: np.ndarray,
    depth_values: Optional[np.ndarray] = None,
    far_percentile: float = 95,
    min_points: int = 100,
    voxel_size: Optional[float] = None,
    max_points: Optional[int] = None,
    random_seed: int = 0,
):
    """Fast demo-friendly filter: depth trim, optional voxel downsample, optional random cap."""
    if len(pts_3d) == 0:
        return pts_3d, np.ones(len(pts_3d), dtype=bool)

    if depth_values is None:
        depth_values = pts_3d[:, 2]

    z_threshold = np.percentile(depth_values, far_percentile)
    keep = depth_values <= z_threshold
    pts_filtered = pts_3d[keep]

    if len(pts_filtered) < min_points:
        z_threshold = np.percentile(depth_values, 90)
        keep = depth_values <= z_threshold
        pts_filtered = pts_3d[keep]

    if voxel_size is not None and voxel_size > 0 and len(pts_filtered) > 0:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.ascontiguousarray(pts_filtered, dtype=np.float64))
        pcd = pcd.voxel_down_sample(voxel_size)
        pts_filtered = np.asarray(pcd.points)

    if max_points is not None and max_points > 0 and len(pts_filtered) > max_points:
        rng = np.random.default_rng(random_seed)
        idx = rng.choice(len(pts_filtered), size=max_points, replace=False)
        pts_filtered = pts_filtered[idx]

    return pts_filtered, keep


def make_picasso_refinement_cache(
    rotation_center: Optional[np.ndarray] = None,
    device: Optional[str] = None,
    use_local_refinement: bool = False,
    local_refinement_kwargs: Optional[Dict] = None,
):
    if use_local_refinement:
        if rotation_center is None:
            raise ValueError("rotation_center is required for local refinement")
        kwargs = dict(local_refinement_kwargs or {})
        return PicassoLocalRefinementCache(
            R_center=np.asarray(rotation_center, dtype=np.float32),
            device=device,
            **kwargs,
        )
    return FixedInputCache(device=device)


def run_picasso_single_scale(
    depth: np.ndarray,
    ob_mask: np.ndarray,
    K: np.ndarray,
    mesh,
    tgt_np: np.ndarray,
    parents_poses=None,
    parents_meshes=None,
    voxel: float = 0.05,
    device: str = "cuda:0",
    use_physics: bool = True,
    rotation_center: Optional[np.ndarray] = None,
    use_local_refinement: bool = False,
    local_refinement_kwargs: Optional[Dict] = None,
    debug_visualize_physics: bool = False,
):
    """Align one mesh to one masked depth cloud."""
    timing = {}

    stage_start = time.perf_counter()
    src_np = np.asarray(mesh.vertices, dtype=np.float64)
    d_src, _ = fpd(src_np)
    scale_norm = d_src
    timing["mesh_normalization_sec"] = float(time.perf_counter() - stage_start)

    stage_start = time.perf_counter()
    src_np_scaled = (src_np / scale_norm).astype(np.float64, copy=True)
    tgt_np_scaled = (tgt_np / scale_norm).astype(np.float64, copy=True)

    src_pcd = o3d.geometry.PointCloud()
    tgt_pcd = o3d.geometry.PointCloud()
    src_pcd.points = o3d.utility.Vector3dVector(src_np_scaled)
    tgt_pcd.points = o3d.utility.Vector3dVector(tgt_np_scaled)

    if voxel is not None and voxel > 0:
        src_pcd = src_pcd.voxel_down_sample(voxel)
        tgt_pcd = tgt_pcd.voxel_down_sample(voxel)
    timing["pointcloud_build_and_downsample_sec"] = float(time.perf_counter() - stage_start)

    stage_start = time.perf_counter()
    src_np_scaled_sub = np.asarray(src_pcd.points)
    tgt_np_scaled_sub = np.asarray(tgt_pcd.points)
    if src_np_scaled_sub.shape[0] == 0 or tgt_np_scaled_sub.shape[0] == 0:
        timing["post_downsample_extract_sec"] = float(time.perf_counter() - stage_start)
        return np.eye(4, dtype=np.float64), float("inf"), True, 0.0, timing

    mu_src = src_np_scaled_sub.mean(axis=0)
    mu_tgt = tgt_np_scaled_sub.mean(axis=0)
    R_init = np.eye(3, dtype=np.float32)
    timing["post_downsample_extract_sec"] = float(time.perf_counter() - stage_start)

    stage_start = time.perf_counter()
    try:
        t_init_world, _ = compute_robust_t_init(
            depth_img=depth,
            mask=ob_mask.astype(np.uint8),
            K=K,
            percentile_low=45,
            percentile_high=55,
        )
        t_init = (t_init_world / scale_norm) - mu_src
    except Exception:
        t_init = mu_tgt - mu_src
    timing["t_init_sec"] = float(time.perf_counter() - stage_start)

    if parents_poses is None:
        parents_poses = {}
    if parents_meshes is None:
        parents_meshes = {}

    stage_start = time.perf_counter()
    cache = make_picasso_refinement_cache(
        rotation_center=rotation_center,
        device=device,
        use_local_refinement=use_local_refinement,
        local_refinement_kwargs=local_refinement_kwargs,
    )
    dev = cache.device
    dtype = cache.dtype
    timing["cache_setup_sec"] = float(time.perf_counter() - stage_start)

    stage_start = time.perf_counter()
    gt_mask_th = torch.from_numpy(ob_mask.astype(np.float32)).to(dev)
    gt_depth_th = torch.from_numpy(depth.astype(np.float32)).to(dev)
    mask_renderer = TorchVoxelMaskRenderer(
        mesh_trimesh=mesh,
        K_np=K,
        H=depth.shape[0],
        W=depth.shape[1],
        gt_mask=gt_mask_th,
        gt_depth=gt_depth_th,
        render_size=50,
        margin=5,
        voxel_size=0.01,
        max_batch=2**6,
    )
    timing["mask_renderer_setup_sec"] = float(time.perf_counter() - stage_start)

    stage_start = time.perf_counter()
    src_input = th.from_numpy(src_np_scaled_sub).to(device=dev, dtype=dtype)
    tgt_input = th.from_numpy(tgt_np_scaled_sub).to(device=dev, dtype=dtype)
    timing["tensor_transfer_sec"] = float(time.perf_counter() - stage_start)

    start = time.perf_counter()
    best_R, best_t, _, violates_physics = crp.hierarchical_coarse_to_fine_physics_cad(
        src_input,
        tgt_input,
        R_init,
        t_init,
        scale=scale_norm,
        parents_poses=parents_poses,
        obj_mesh=mesh,
        parents_shape_meshes=parents_meshes,
        device=dev,
        use_physics=use_physics,
        global_sampling=True,
        fixed_cache=cache,
        mask_renderer=mask_renderer,
        debug_visualize=debug_visualize_physics,
    )
    runtime_sec = float(time.perf_counter() - start)
    timing["optimizer_sec"] = runtime_sec

    stage_start = time.perf_counter()
    best_R_np = (
        best_R.detach().cpu().numpy() if isinstance(best_R, th.Tensor) else np.asarray(best_R)
    )
    best_t_np = (
        best_t.detach().cpu().numpy() if isinstance(best_t, th.Tensor) else np.asarray(best_t)
    )
    best_t_np = best_t_np * scale_norm

    src_transformed = (best_R_np @ src_np.T).T + best_t_np
    from pytorch3d.ops import knn_points

    src_torch = torch.from_numpy(src_transformed).float().to(dev)
    tgt_torch = torch.from_numpy(tgt_np).float().to(dev)
    knn = knn_points(tgt_torch.unsqueeze(0), src_torch.unsqueeze(0), K=1, return_nn=False)
    loss = knn.dists[0, :, 0].mean().item()
    timing["postprocess_and_loss_sec"] = float(time.perf_counter() - stage_start)

    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = best_R_np
    pose[:3, 3] = best_t_np
    timing["num_src_points_after_downsample"] = int(src_np_scaled_sub.shape[0])
    timing["num_tgt_points_after_downsample"] = int(tgt_np_scaled_sub.shape[0])
    timing["use_physics"] = bool(use_physics)
    timing["use_local_refinement"] = bool(use_local_refinement)
    return pose, loss, violates_physics, runtime_sec, timing


def align_mesh_to_depth_mask(
    depth: np.ndarray,
    ob_mask: np.ndarray,
    K: np.ndarray,
    mesh,
    parents_poses=None,
    parents_meshes=None,
    voxel: float = 0.05,
    device: str = "cuda:0",
    use_physics: bool = True,
    scale_min: float = 1.0,
    scale_max: float = 1.0,
    num_levels: int = 1,
    num_samples_per_level: int = 1,
    rotation_center: Optional[np.ndarray] = None,
    use_local_refinement: bool = False,
    local_refinement_kwargs: Optional[Dict] = None,
    debug_visualize_physics: bool = False,
    filter_voxel_size: Optional[float] = None,
    filter_max_points: Optional[int] = None,
    filter_far_percentile: float = 95,
):
    """Hierarchical Picasso alignment with optional physics and scale search."""
    timing = {}

    stage_start = time.perf_counter()
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    valid = ob_mask.astype(bool) & (depth > 0)
    vs, us = np.where(valid)
    if vs.size == 0:
        return {
            "pose": np.eye(4, dtype=np.float64),
            "scale": 1.0,
            "loss": float("inf"),
            "violates_physics": True,
            "timing": {"inner_call_runtime_sec": 0.0, "num_inner_calls": 0},
            "target_points": np.zeros((0, 3), dtype=np.float64),
        }

    zs = depth[vs, us].astype(np.float64)
    xs = (us - cx) * zs / fx
    ys = (vs - cy) * zs / fy
    tgt_np_raw = np.stack([xs, ys, zs], axis=1)
    timing["target_extraction_sec"] = float(time.perf_counter() - stage_start)

    stage_start = time.perf_counter()
    tgt_np, _ = fast_filter_depth_points(
        pts_3d=tgt_np_raw,
        depth_values=tgt_np_raw[:, 2],
        far_percentile=filter_far_percentile,
        min_points=100,
        voxel_size=filter_voxel_size,
        max_points=filter_max_points,
    )
    timing["filter_mode"] = "fast"
    timing["target_filtering_sec"] = float(time.perf_counter() - stage_start)
    timing["num_target_points_raw"] = int(tgt_np_raw.shape[0])
    timing["num_target_points_filtered"] = int(tgt_np.shape[0])
    timing["filter_voxel_size"] = None if filter_voxel_size is None else float(filter_voxel_size)
    timing["filter_max_points"] = None if filter_max_points is None else int(filter_max_points)

    all_results = []
    total_runtime_sec = 0.0
    total_calls = 0
    per_scale_timings = []
    current_min = scale_min
    current_max = scale_max
    best_valid = None
    best_overall = None

    for level in range(num_levels):
        scales_to_test = np.linspace(current_min, current_max, num_samples_per_level)
        tested_scales = {round(float(r["scale"]), 8) for r in all_results}
        scales_to_test = [
            float(s) for s in scales_to_test if round(float(s), 8) not in tested_scales
        ]
        if len(scales_to_test) == 0:
            break

        for obj_scale in scales_to_test:
            stage_start = time.perf_counter()
            mesh_scaled = mesh.copy()
            mesh_scaled.vertices *= obj_scale
            pose, loss, violates, runtime_sec, single_scale_timing = run_picasso_single_scale(
                depth=depth,
                ob_mask=ob_mask,
                K=K,
                mesh=mesh_scaled,
                tgt_np=tgt_np,
                parents_poses=parents_poses,
                parents_meshes=parents_meshes,
                voxel=voxel,
                device=device,
                use_physics=use_physics if level == num_levels - 1 else False,
                rotation_center=rotation_center,
                use_local_refinement=use_local_refinement,
                local_refinement_kwargs=local_refinement_kwargs,
                debug_visualize_physics=debug_visualize_physics,
            )
            total_runtime_sec += runtime_sec
            total_calls += 1
            single_scale_timing["scale"] = float(obj_scale)
            single_scale_timing["level"] = int(level + 1)
            single_scale_timing["total_single_scale_sec"] = float(time.perf_counter() - stage_start)
            per_scale_timings.append(single_scale_timing)

            result = {
                "level": level + 1,
                "scale": obj_scale,
                "pose": pose,
                "loss": float(loss),
                "violates_physics": bool(violates),
                "runtime_sec": float(runtime_sec),
            }
            all_results.append(result)

            if not violates and (best_valid is None or loss < best_valid["loss"]):
                best_valid = result
            if best_overall is None or loss < best_overall["loss"]:
                best_overall = result

        if level < num_levels - 1:
            refine_target = best_valid if best_valid is not None else best_overall
            all_sorted = sorted(all_results, key=lambda x: x["scale"])
            best_idx = next(
                i for i, entry in enumerate(all_sorted)
                if abs(entry["scale"] - refine_target["scale"]) < 1e-8
            )
            if best_idx == 0:
                left_neighbor = current_min
                right_neighbor = all_sorted[min(best_idx + 1, len(all_sorted) - 1)]["scale"]
            elif best_idx == len(all_sorted) - 1:
                left_neighbor = all_sorted[best_idx - 1]["scale"]
                right_neighbor = current_max
            else:
                left_neighbor = all_sorted[best_idx - 1]["scale"]
                right_neighbor = all_sorted[best_idx + 1]["scale"]
            margin = (right_neighbor - left_neighbor) * 0.1
            current_min = max(scale_min, left_neighbor - margin)
            current_max = min(scale_max, right_neighbor + margin)

    best = best_valid if best_valid is not None else best_overall
    return {
        "pose": best["pose"],
        "scale": float(best["scale"]),
        "loss": float(best["loss"]),
        "violates_physics": bool(best["violates_physics"]),
        "timing": {
            "inner_call_runtime_sec": float(total_runtime_sec),
            "num_inner_calls": int(total_calls),
            "target_extraction_sec": timing["target_extraction_sec"],
            "target_filtering_sec": timing["target_filtering_sec"],
            "num_target_points_raw": timing["num_target_points_raw"],
            "num_target_points_filtered": timing["num_target_points_filtered"],
            "per_scale_timings": per_scale_timings,
        },
        "target_points": tgt_np,
    }
