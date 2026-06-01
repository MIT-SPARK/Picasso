from dataclasses import dataclass
from typing import List, Optional

import igl
import numpy as np
import open3d as o3d
import torch as th
import torch.nn.functional as F
import trimesh
from pytorch3d.ops import knn_points

import utils.sampling_helper as sh


@dataclass
class BestState:
    score: float
    R: np.ndarray
    t: np.ndarray


def _stack_to_torch(R_list: List[np.ndarray], t_list: List[np.ndarray], device, dtype):
    R_stack = th.from_numpy(np.stack(R_list, 0)).to(device=device, dtype=dtype)
    t_stack = th.from_numpy(np.stack(t_list, 0)).to(device=device, dtype=dtype)
    NR, NT = R_stack.shape[0], t_stack.shape[0]
    iR, it = th.arange(NR, device=device), th.arange(NT, device=device)
    gR, gT = th.meshgrid(iR, it, indexing="ij")
    return R_stack, t_stack, gR.reshape(-1), gT.reshape(-1)


def sdf_obb_world(points_world: th.Tensor, box_verts_world: th.Tensor) -> th.Tensor:
    P = points_world.float()
    V = box_verts_world.to(P.device).float()
    if V.ndim == 3:
        V = V.squeeze(0)

    c = V.mean(dim=0)
    Vc = V - c
    U, _, _ = th.linalg.svd(Vc.t() @ Vc)
    e = (Vc @ U).abs().max(dim=0).values
    q = ((P - c) @ U).abs() - e
    outside = th.clamp(q, min=0.0)
    dist_out = th.linalg.norm(outside, dim=1)
    dist_in = th.clamp(q.max(dim=1).values, max=0.0)
    return dist_out + dist_in


def visualize_obb_sdf(points_world: th.Tensor, box_verts_world: th.Tensor, axis_scale: float = 0.25):
    P = points_world.detach().cpu().float()
    V = th.as_tensor(box_verts_world).detach().cpu().float()
    if V.ndim == 3:
        V = V.squeeze(0)

    c = V.mean(dim=0)
    Vc = V - c
    U, _, _ = th.linalg.svd(Vc.t() @ Vc)
    e = (Vc @ U).abs().max(dim=0).values

    q = ((P - c) @ U).abs() - e
    outside = th.clamp(q, min=0.0)
    dist_out = th.linalg.norm(outside, dim=1)
    dist_in = th.clamp(q.max(dim=1).values, max=0.0)
    sdf = dist_out + dist_in

    s = sdf.numpy()
    m = max(np.abs(s).max(), 1e-6)
    t = 0.5 * (s / m) + 0.5
    colors = np.zeros((len(s), 3), dtype=np.float32)
    inside = s < 0
    colors[inside] = np.stack(
        [np.ones_like(t[inside]), 1 - 2 * t[inside], 1 - 2 * t[inside]],
        axis=1,
    )
    colors[~inside] = np.stack(
        [2 - 2 * t[~inside], 2 - 2 * t[~inside], np.ones_like(t[~inside])],
        axis=1,
    )

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(P.numpy())
    pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1))

    obb = o3d.geometry.OrientedBoundingBox(
        center=c.numpy(),
        R=U.numpy(),
        extent=(2.0 * e).numpy(),
    )
    obb_lines = o3d.geometry.LineSet.create_from_oriented_bounding_box(obb)
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=float(axis_scale * e.max()),
        origin=[0.0, 0.0, 0.0],
    )
    o3d.visualization.draw_geometries([pcd, obb_lines, frame])


def query_sdf_from_mesh(query: np.ndarray, mesh: trimesh.Trimesh):
    assert query.shape[1] == 3
    V = np.asarray(mesh.vertices)
    F_mesh = np.asarray(mesh.faces).astype(np.int64)
    return igl.signed_distance(
        np.asarray(query),
        V,
        F_mesh,
        igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER,
    )[0]


def _candidate_collision_and_distance_cad(
    R,
    t,
    s,
    src_pts,
    obj_mesh,
    parents_shape_meshes,
    parents_poses,
    device,
    debug_vis=False,
    epsilon=0.005,
):
    Rm = R
    tv = t * float(s)
    src_pts = src_pts.to(device) * s
    src_world = (Rm @ src_pts.T).T + tv[None, :]
    min_sdf = th.tensor(float("inf"), device=device)
    any_collision = False

    for key, value in parents_shape_meshes.items():
        if key == "Table":
            table_verts_world = th.as_tensor(value, device=device, dtype=src_world.dtype)
            sdf_par = sdf_obb_world(src_world, table_verts_world)
            if debug_vis:
                visualize_obb_sdf(src_world, table_verts_world)
        else:
            R_par_world, t_par_world = parents_poses[key]
            R_world_par = R_par_world.T
            t_world_par = -R_world_par @ t_par_world
            R_world_par = th.tensor(R_world_par, device=device, dtype=src_world.dtype)
            t_world_par = th.tensor(t_world_par, device=device, dtype=src_world.dtype)
            src_par = (R_world_par @ src_world.T).T + t_world_par[None, :]
            sdf_par = th.tensor(
                query_sdf_from_mesh(src_par.detach().cpu().numpy(), value),
                device=device,
                dtype=src_world.dtype,
            )

        if (sdf_par < -float(epsilon)).any():
            any_collision = True
        min_sdf = th.minimum(min_sdf, sdf_par.min())

    return bool(any_collision), float(min_sdf.item())


def idx_to_ijk(idx, gx, gy, gz, device=None):
    if device is not None:
        idx = idx.to(device)
    plane = gy * gz
    ix, rem = th.div(idx, plane, rounding_mode="floor"), idx % plane
    iy, iz = th.div(rem, gz, rounding_mode="floor"), rem % gz
    return ix, iy, iz


def neighborhood_union(center_idxs, gx, gy, gz, radius, device):
    NT = gx * gy * gz
    if center_idxs.numel() == 0:
        return th.zeros(NT, dtype=th.bool, device=device)
    cx, cy, cz = idx_to_ijk(center_idxs, gx, gy, gz, device=device)
    grid = th.zeros((1, 1, gx, gy, gz), dtype=th.float32, device=device)
    grid[0, 0, cx, cy, cz] = 1.0
    k = 2 * int(radius) + 1
    out = F.max_pool3d(grid, kernel_size=k, stride=1, padding=int(radius))
    return (out[0, 0] > 0).reshape(-1)


def quat_cdist(qA, qB):
    dots = th.matmul(qA, qB.T).abs().clamp(-1, 1)
    return th.sqrt(th.clamp(2 - 2 * dots, min=0.0))


def rotation_knn_indices(q_all, q_query, k):
    D = quat_cdist(q_query, q_all)
    return D.topk(k=k, largest=False).indices


def robust_chamfer_from_d2(
    d2: th.Tensor,
    delta: float = 0.05,
    kind: str = "geman_mcclure",
) -> th.Tensor:
    eps = th.finfo(d2.dtype).eps
    if kind == "huber":
        d = th.sqrt(d2 + eps)
        mask = d <= delta
        rho_quad = 0.5 * d2
        rho_linear = delta * (d - 0.5 * delta)
        return th.where(mask, rho_quad, rho_linear).mean(dim=1)
    if kind == "geman_mcclure":
        return (d2 / (d2 + (delta ** 2))).mean(dim=1)
    if kind == "truncated":
        return th.clamp(d2, max=delta**2).mean(dim=1)
    return d2.mean(dim=1)


def _chamfer_scores(src_pts, tgt_pts, R_stack, t_stack, iR_flat, it_flat, fixed_cache, t_init):
    device = src_pts.device
    NR, NT = R_stack.shape[0], t_stack.shape[0]

    def compute_chamfer_distance(X_b, queries):
        knn = knn_points(queries, X_b, K=1, return_nn=False)
        return robust_chamfer_from_d2(knn.dists.squeeze(-1))

    if NT < 1000:
        lin = iR_flat * t_stack.shape[0] + it_flat
        uniq_lin, inv = th.unique(lin, return_inverse=True)
        iuR = uniq_lin // t_stack.shape[0]
        iuT = uniq_lin % t_stack.shape[0]
        R_u = R_stack.index_select(0, iuR)
        t_u = t_stack.index_select(0, iuT)
        tgt_b = tgt_pts.unsqueeze(0)

        Ku = iuR.numel()
        sc_u = th.empty(Ku, dtype=th.float32, device=device)
        for s in range(0, Ku, 2**10):
            e = min(s + 2**10, Ku)
            R_b = R_u[s:e]
            t_b = t_u[s:e]
            X_b = th.einsum("nj,bjk->bnk", src_pts, R_b.transpose(1, 2)) + t_b[:, None, :]
            queries = tgt_b.expand(X_b.shape[0], -1, -1)
            sc_u[s:e] = compute_chamfer_distance(X_b, queries).to(th.float32)

        return sc_u.index_select(0, inv)

    topk_rot = fixed_cache.topk_rot
    k_nbR = fixed_cache.k_nbR
    gx = fixed_cache.gx
    gy = fixed_cache.gy
    gz = fixed_cache.gz
    radius = fixed_cache.radius
    topk_coarse = fixed_cache.topk_coarse
    all_t = fixed_cache.all_t
    coarse_idx = fixed_cache.coarse_idx
    t_b = fixed_cache.t_b + t_init
    bc = fixed_cache.bc
    RT_stack = fixed_cache.RT_stack
    q_all = fixed_cache.q_all
    rot_coarse_idx = fixed_cache.rot_coarse_idx

    scores = th.full((NR, NT), float("inf"), dtype=th.float32, device=device)
    tgt1 = tgt_pts.unsqueeze(0)
    tgt_coarse = tgt1.expand(bc, -1, -1)
    Q_b_coarse = tgt_coarse - t_b[:, None, :]

    for r_idx in rot_coarse_idx:
        RT = RT_stack[r_idx]
        X0 = th.einsum("nj,jk->nk", src_pts, RT)
        X_b = X0.unsqueeze(0).expand(bc, -1, -1)
        sc_coarse = compute_chamfer_distance(X_b, Q_b_coarse).to(th.float32)
        k = min(topk_coarse, sc_coarse.numel())
        topk_idx_local = th.topk(sc_coarse, k=k, largest=False).indices
        topk_tidx_global = coarse_idx.index_select(0, topk_idx_local)
        nb_mask_global = neighborhood_union(topk_tidx_global, gx, gy, gz, radius=radius, device=device)
        nb_idx = all_t[nb_mask_global]
        if nb_idx.numel() == 0:
            nb_idx = coarse_idx

        t_b2 = t_stack.index_select(0, nb_idx)
        X_b2 = X0.unsqueeze(0).expand(t_b2.shape[0], -1, -1)
        Q_b2 = tgt1.expand(t_b2.shape[0], -1, -1) - t_b2[:, None, :]
        sc_fine = compute_chamfer_distance(X_b2, Q_b2).to(th.float32)
        scores[r_idx].index_copy_(0, nb_idx, sc_fine)

    coarse_rows = scores.index_select(0, rot_coarse_idx)
    rot_best_vals, _ = th.min(coarse_rows, dim=1)
    kR = min(topk_rot, rot_best_vals.numel())
    topk_local = th.topk(rot_best_vals, k=kR, largest=False).indices
    topk_rot_idx = rot_coarse_idx.index_select(0, topk_local)

    q_seed = q_all.index_select(0, topk_rot_idx)
    nbR_knn = rotation_knn_indices(q_all, q_seed, k=k_nbR)
    rot_fine_idx = th.unique(nbR_knn.reshape(-1))
    if rot_fine_idx.numel() == 0:
        rot_fine_idx = topk_rot_idx

    if hasattr(th, "isin"):
        mask_not_coarse = ~th.isin(rot_fine_idx, rot_coarse_idx)
    else:
        temp_mask = th.ones(NR, dtype=th.bool, device=device)
        temp_mask[rot_coarse_idx] = False
        mask_not_coarse = temp_mask[rot_fine_idx]
    rot_fine_idx = rot_fine_idx[mask_not_coarse]

    if rot_fine_idx.numel() == 0:
        nbR_knn2 = rotation_knn_indices(q_all, q_seed, k=min(k_nbR + 1, NR))
        rot_fine_idx = th.unique(nbR_knn2.reshape(-1))
        if hasattr(th, "isin"):
            mask_not_seed = ~th.isin(rot_fine_idx, topk_rot_idx)
            mask_not_coarse = ~th.isin(rot_fine_idx, rot_coarse_idx)
        else:
            temp_mask_seed = th.ones(NR, dtype=th.bool, device=device)
            temp_mask_seed[topk_rot_idx] = False
            temp_mask_coarse = th.ones(NR, dtype=th.bool, device=device)
            temp_mask_coarse[rot_coarse_idx] = False
            mask_not_seed = temp_mask_seed[rot_fine_idx]
            mask_not_coarse = temp_mask_coarse[rot_fine_idx]
        rot_fine_idx = rot_fine_idx[mask_not_seed & mask_not_coarse]

    for r_idx in rot_fine_idx:
        RT = RT_stack[r_idx]
        X0 = th.einsum("nj,jk->nk", src_pts, RT)
        X_b = X0.unsqueeze(0).expand(bc, -1, -1)
        sc_coarse = compute_chamfer_distance(X_b, Q_b_coarse).to(th.float32)
        k = min(topk_coarse, sc_coarse.numel())
        topk_idx_local = th.topk(sc_coarse, k=k, largest=False).indices
        topk_tidx_global = coarse_idx.index_select(0, topk_idx_local)
        nb_mask_global = neighborhood_union(topk_tidx_global, gx, gy, gz, radius=radius, device=device)
        nb_idx = all_t[nb_mask_global]
        if nb_idx.numel() == 0:
            nb_idx = coarse_idx

        t_b2 = t_stack.index_select(0, nb_idx)
        X_b2 = X0.unsqueeze(0).expand(t_b2.shape[0], -1, -1)
        Q_b2 = tgt1.expand(t_b2.shape[0], -1, -1) - t_b2[:, None, :]
        sc_fine = compute_chamfer_distance(X_b2, Q_b2).to(th.float32)
        scores[r_idx].index_copy_(0, nb_idx, sc_fine)
    return scores[iR_flat, it_flat]


def score_candidates_gpu_physics_cad(
    src_pts,
    tgt_pts,
    R_stack,
    t_stack,
    iR_flat,
    it_flat,
    scale,
    parents_poses,
    obj_mesh,
    parents_shape_meshes,
    keep_all_scores=True,
    keep_topK=1,
    turn_on_physics=True,
    fixed_cache=None,
    t_init=None,
    mask_renderer=None,
    debug_visualize=False,
    epsilon=0.005,
):
    device = src_pts.device
    NR, NT = R_stack.shape[0], t_stack.shape[0]
    sc_all = _chamfer_scores(src_pts, tgt_pts, R_stack, t_stack, iR_flat, it_flat, fixed_cache, t_init)

    order = th.argsort(sc_all.to(th.float16))
    top_scores = []
    turn_on_physics_next_round = True
    s = float(scale) if not th.is_tensor(scale) else float(scale)

    if turn_on_physics:
        best_idx = None
        beam = min(128, order.numel())
        sel = order[:beam]
        iR_sel = iR_flat.index_select(0, sel)
        it_sel = it_flat.index_select(0, sel)
        R_sel = R_stack.index_select(0, iR_sel)
        T_sel = t_stack.index_select(0, it_sel)

        score_den = th.clamp(sc_all[sel[0]].abs(), min=1e-12)
        score_ratios = (sc_all[sel] - sc_all[sel[0]]) / score_den
        beam = max(1, int((score_ratios <= 0.5).sum().item()))
        sel = sel[:beam]
        R_sel = R_sel[:beam]
        T_sel = T_sel[:beam]

        rendered_depths = mask_renderer.render_depth(R_sel, T_sel * s)
        depth_violations = th.zeros(beam, dtype=th.bool, device=device)
        for i in range(beam):
            violates, _ = mask_renderer.check_depth_violation(rendered_depths[i])
            depth_violations[i] = violates

        collisions = th.zeros(beam, dtype=th.bool, device=device)
        clearances = th.full((beam,), float("inf"), dtype=th.float32, device=device)
        for j in range(beam):
            collides, clearance = _candidate_collision_and_distance_cad(
                R_sel[j],
                T_sel[j],
                s,
                src_pts,
                obj_mesh,
                parents_shape_meshes,
                parents_poses,
                device,
                debug_vis=debug_visualize,
                epsilon=epsilon,
            )
            collisions[j] = collides
            clearances[j] = clearance

        valid_mask = ~collisions & ~depth_violations & (clearances < float(epsilon))
        valid_indices = th.where(valid_mask)[0]

        if len(valid_indices) > 0:
            best_local_idx = valid_indices[0].item()
            best_idx = sel[best_local_idx].item()
            for local_idx in valid_indices[:keep_topK]:
                idx = sel[local_idx].item()
                top_scores.append(
                    (
                        float(sc_all[idx].item()),
                        int(iR_flat[idx].item()),
                        int(it_flat[idx].item()),
                    )
                )
        else:
            turn_on_physics_next_round = False
            best_idx = order[0].item()
            top_scores = [
                (
                    float(sc_all[best_idx].item()),
                    int(iR_flat[best_idx].item()),
                    int(it_flat[best_idx].item()),
                )
            ]

    if len(top_scores) == 0:
        turn_on_physics_next_round = False
        best_idx = order[0].item()
        top_scores = [
            (
                float(sc_all[best_idx].item()),
                int(iR_flat[best_idx].item()),
                int(it_flat[best_idx].item()),
            )
        ]

    best_score = float(sc_all[best_idx].item())
    best_iR = int(iR_flat[best_idx].item())
    best_it = int(it_flat[best_idx].item())

    best_per_R_dev = th.full((NR,), float("inf"), device=device, dtype=th.float32)
    best_per_R_dev.scatter_reduce_(0, iR_flat, sc_all, reduce="amin", include_self=True)
    best_per_T_dev = th.full((NT,), float("inf"), device=device, dtype=th.float32)
    best_per_T_dev.scatter_reduce_(0, it_flat, sc_all, reduce="amin", include_self=True)

    all_scores = sc_all.detach().cpu().numpy().astype(np.float32) if keep_all_scores else None
    best_per_R = best_per_R_dev.detach().cpu().numpy().astype(np.float64)
    best_per_T = best_per_T_dev.detach().cpu().numpy().astype(np.float64)

    return (
        best_score,
        best_iR,
        best_it,
        all_scores,
        best_per_R,
        best_per_T,
        top_scores,
        turn_on_physics_next_round,
    )


def _score_grid_physics_cad(
    src_th: th.Tensor,
    tgt_th: th.Tensor,
    scale,
    parents_poses,
    obj_mesh,
    parents_shape_meshes,
    keep_topK: int,
    device,
    dtype,
    R_locals=None,
    t_locals=None,
    turn_on_physics=True,
    fixed_cache=None,
    t_init=None,
    mask_renderer=None,
    debug_visualize=False,
):
    if R_locals is not None and t_locals is not None:
        R_stack, t_stack, iR_flat, it_flat = _stack_to_torch(R_locals, t_locals, device, dtype)
    else:
        R_locals = fixed_cache.R_locals
        t_locals = fixed_cache.t_locals + t_init.reshape(1, 3)
        R_stack = fixed_cache.R_stack
        t_init = th.tensor(t_init, device=fixed_cache.device, dtype=fixed_cache.dtype).reshape(1, 3)
        t_stack = fixed_cache.t_stack + t_init
        iR_flat = fixed_cache.iR_flat
        it_flat = fixed_cache.it_flat

    (
        best,
        iRbest,
        itbest,
        _all_scores,
        perR,
        perT,
        top,
        turn_on_physics_next_round,
    ) = score_candidates_gpu_physics_cad(
        src_th,
        tgt_th,
        R_stack,
        t_stack,
        iR_flat,
        it_flat,
        scale,
        parents_poses,
        obj_mesh,
        parents_shape_meshes,
        keep_all_scores=False,
        keep_topK=keep_topK,
        turn_on_physics=turn_on_physics,
        fixed_cache=fixed_cache,
        t_init=t_init,
        mask_renderer=mask_renderer,
        debug_visualize=debug_visualize,
    )

    candidates = [
        (float(s), R_locals[int(iR)], np.asarray(t_locals[int(it)], float))
        for (s, iR, it) in top
    ]
    best_state = BestState(float(best), R_locals[int(iRbest)], np.asarray(t_locals[int(itbest)], float))
    return candidates, best_state, perR, perT, top, turn_on_physics_next_round


def hierarchical_coarse_to_fine_physics_cad(
    src_th: th.Tensor,
    tgt_th: th.Tensor,
    R_init: np.ndarray,
    t_init: np.ndarray,
    scale=None,
    parents_poses=None,
    obj_mesh=None,
    parents_shape_meshes=None,
    beam_width: int = 1,
    rot_deg_schedule: List[float] = (90, 30, 6, 3),
    t_half_schedule: List[float] = (0.2, 0.05, 0.01, 0.005),
    t_steps_per_seed: List[int] = (5, 5, 5, 5),
    rot_step_deg_per_seed: List[int] = (15, 6, 2, 2),
    device: Optional[th.device] = None,
    global_sampling: bool = True,
    use_physics: bool = True,
    fixed_cache=None,
    mask_renderer=None,
    debug_visualize=False,
):
    assert len(rot_deg_schedule) == len(t_half_schedule)
    assert len(t_half_schedule) >= len(t_steps_per_seed)

    device = device or src_th.device
    dtype = th.float32
    seeds = [(R_init.copy(), np.asarray(t_init, float).copy())]
    best_global = BestState(float("inf"), R_init.copy(), np.asarray(t_init, float).copy())
    history = []
    turn_on_physics_next_round = True

    for L in range(len(rot_deg_schedule)):
        beam_K = beam_width
        deg = float(rot_deg_schedule[L])
        thalf = float(t_half_schedule[L])
        tsteps = int(t_steps_per_seed[L])

        all_cands = []
        perR_cat = []
        perT_cat = []
        merged_top = []
        best_level = BestState(float("inf"), None, None)

        if L == 0 and global_sampling:
            cands, bL, perR, perT, top, turn_on_physics_next_round = _score_grid_physics_cad(
                src_th,
                tgt_th,
                scale,
                parents_poses,
                obj_mesh,
                parents_shape_meshes,
                beam_K,
                device,
                dtype,
                turn_on_physics=use_physics,
                fixed_cache=fixed_cache,
                t_init=t_init,
                mask_renderer=mask_renderer,
                debug_visualize=debug_visualize,
            )
            all_cands += cands
            perR_cat.append(perR)
            perT_cat.append(perT)
            merged_top += top
            if bL.score < best_global.score:
                best_global = bL
            if bL.score < best_level.score:
                best_level = bL
        else:
            for (R_seed, t_seed) in seeds:
                R_locals = sh.sample_grid_SO3_tangent(
                    R_seed,
                    max_deg=deg,
                    step_deg=rot_step_deg_per_seed[L],
                )
                t_locals = np.asarray(t_seed) + sh.small_translation_grid(
                    temperature=thalf,
                    steps=tsteps,
                )
                cands, bL, perR, perT, top, turn_on_physics_next_round = _score_grid_physics_cad(
                    src_th,
                    tgt_th,
                    scale,
                    parents_poses,
                    obj_mesh,
                    parents_shape_meshes,
                    beam_K,
                    device,
                    dtype,
                    R_locals=R_locals,
                    t_locals=t_locals,
                    turn_on_physics=use_physics and turn_on_physics_next_round,
                    mask_renderer=mask_renderer,
                    debug_visualize=debug_visualize,
                )
                all_cands += cands
                perR_cat.append(perR)
                perT_cat.append(perT)
                merged_top += top
                if bL.score < best_global.score:
                    best_global = bL
                if bL.score < best_level.score:
                    best_level = bL

        all_cands.sort(key=lambda x: x[0])
        seeds = [(R.copy(), t.copy()) for (_, R, t) in all_cands[:beam_K]]

        merged_top.sort(key=lambda x: x[0])
        history.append(
            {
                "level": L,
                "deg": deg,
                "t_half": thalf,
                "t_steps": tsteps,
                "num_seen": len(all_cands),
                "best_score": best_global.score,
            }
        )

    final_violates = not turn_on_physics_next_round
    return best_global.R, best_global.t, history, final_violates
