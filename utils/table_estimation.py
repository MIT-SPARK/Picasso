import numpy as np
import torch


@torch.no_grad()
def estimate_ground_plane_ransac_fast(
    pc_map,
    valid_mask=None,
    *,
    roi_mask=None,
    num_iter=100,
    dist_thresh=0.005,
    min_inliers_ratio=0.02,
    near_radius_px=15,
    max_ransac_pts=8000,
    up_hint=None,
    rng=None,
):
    import torch.nn.functional as F

    _, H, W = pc_map.shape
    device = pc_map.device

    def to_hw(mask):
        if mask is None:
            return None
        if mask.dim() == 3:
            mask = mask.squeeze(0)
        return mask.bool()

    valid_full = to_hw(valid_mask)
    if valid_full is None:
        valid_full = torch.isfinite(pc_map).all(dim=0)

    roi_hw = to_hw(roi_mask)
    if roi_hw is None:
        roi_hw = torch.zeros((H, W), dtype=torch.bool, device=device)

    valid_no_roi = valid_full & (~roi_hw)
    k = 2 * near_radius_px + 1
    near_hw = F.max_pool2d(
        roi_hw.float()[None, None],
        kernel_size=k,
        stride=1,
        padding=near_radius_px,
    )[0, 0].bool()
    near_hw = near_hw & valid_no_roi

    pts_all = pc_map.permute(1, 2, 0).reshape(-1, 3)
    vm = valid_no_roi.reshape(-1)
    pts_valid = pts_all[vm]
    near_local = near_hw.reshape(-1)[vm]
    N = pts_valid.shape[0]

    if N < 100:
        return _failed_plane(device, H, W)

    sample_candidates = torch.nonzero(near_local, as_tuple=False).squeeze(1)
    if sample_candidates.numel() < 100:
        sample_candidates = torch.arange(N, device=device)

    if N > max_ransac_pts:
        perm = torch.randperm(N, device=device)[:max_ransac_pts]
        pts_r = pts_valid[perm]
        near_r = near_local[perm]
        sample_mask = torch.zeros(N, dtype=torch.bool, device=device)
        sample_mask[sample_candidates] = True
        keep = sample_mask[perm]
        sample_pool_r = torch.nonzero(keep, as_tuple=False).squeeze(1)
        if sample_pool_r.numel() < 100:
            sample_pool_r = torch.arange(pts_r.shape[0], device=device)
    else:
        pts_r = pts_valid
        near_r = near_local
        sample_pool_r = sample_candidates

    if rng is None:
        rng = torch.Generator(device=device).manual_seed(torch.seed())

    best_score = -1
    best_n, best_d = None, None
    for _ in range(num_iter):
        idx = sample_pool_r[
            torch.randint(0, sample_pool_r.numel(), (3,), generator=rng, device=device)
        ]
        p1, p2, p3 = pts_r[idx[0]], pts_r[idx[1]], pts_r[idx[2]]
        n = torch.cross(p2 - p1, p3 - p1)
        nn = torch.linalg.norm(n)
        if nn < 1e-8:
            continue
        n = n / nn
        d = -torch.dot(n, p1)

        dist = (pts_r @ n + d).abs()
        inliers = dist < dist_thresh
        score = (inliers & near_r).sum()
        if score > best_score:
            best_score = score
            best_n, best_d = n.clone(), d.clone()

    if best_n is None:
        return _failed_plane(device, H, W)

    dist_full = (pts_valid @ best_n + best_d).abs()
    best_inliers = dist_full < dist_thresh
    if best_inliers.sum().item() < int(min_inliers_ratio * N):
        return _failed_plane(device, H, W)

    P = pts_valid[best_inliers]
    centroid = P.mean(0, keepdim=True)
    Q = P - centroid
    _, _, Vh = torch.linalg.svd(Q, full_matrices=False)
    n_ref = Vh[-1]
    n_ref = n_ref / (torch.linalg.norm(n_ref) + 1e-12)
    d_ref = -torch.dot(n_ref, centroid.squeeze(0))

    if up_hint is not None:
        uh = up_hint / (torch.linalg.norm(up_hint) + 1e-12)
        if torch.dot(n_ref, uh) < 0:
            n_ref, d_ref = -n_ref, -d_ref

    dist_img = (pts_all @ n_ref + d_ref).abs()
    inliers_full = (dist_img < dist_thresh) & vm
    return {
        "normal": n_ref.float(),
        "d": d_ref.float(),
        "inlier_mask": inliers_full.reshape(H, W),
        "inlier_count": int(inliers_full.sum().item()),
        "success": True,
    }


def _failed_plane(device, H, W):
    return {
        "normal": torch.tensor([0.0, 0.0, 1.0], device=device),
        "d": torch.tensor(0.0, device=device),
        "inlier_mask": torch.zeros(H, W, dtype=torch.bool, device=device),
        "inlier_count": 0,
        "success": False,
    }


def rot_from_z_to_n(n):
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v = np.cross(z, n)
    s = np.linalg.norm(v)
    c = float(np.dot(z, n))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        return np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    vx = np.array(
        [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]],
        dtype=np.float64,
    )
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s**2))


def make_box_on_plane(n, d, size=(1.0, 0.6, 0.04)):
    L, W, T = size
    xs = [-L / 2, L / 2]
    ys = [-W / 2, W / 2]
    zs = [-T, 0.0]
    V_local = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float64)
    R = rot_from_z_to_n(n)
    p0 = -d * n
    V_world = (R @ V_local.T).T + p0
    F = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ],
        dtype=np.int32,
    )
    return V_world.astype(np.float64), F


def make_table_frame(n: np.ndarray, d: float):
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_hat = np.cross(a, n)
    x_hat /= np.linalg.norm(x_hat)
    y_hat = np.cross(n, x_hat)
    R_TW = np.stack([x_hat, y_hat, n], axis=0)
    p0 = -d * n
    return R_TW, p0


def estimate_table_from_depth(depth, K, masks):
    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    X = (uu - cx) * depth / fx
    Y = (vv - cy) * depth / fy
    pc_map_np = np.stack([X, Y, depth], axis=0)
    pc_map = torch.from_numpy(pc_map_np.astype(np.float32))
    depth_t = torch.from_numpy(depth.astype(np.float32))
    valid = torch.isfinite(pc_map).all(dim=0) & (depth_t > 0) & (depth_t < 50.0)

    roi_mask_union = torch.zeros((H, W), dtype=torch.bool)
    for mask in masks:
        if mask is not None and np.count_nonzero(mask) > 0:
            roi_mask_union |= torch.from_numpy(mask.astype(bool))

    gp = estimate_ground_plane_ransac_fast(
        pc_map,
        valid_mask=valid,
        roi_mask=roi_mask_union,
        num_iter=300,
        dist_thresh=0.005,
        min_inliers_ratio=0.02,
    )
    if gp["success"]:
        n = gp["normal"]
        d = gp["d"]
        if n[1] > 0:
            n = -n
            d = -d
    else:
        n = torch.tensor([0.0, -1.0, 0.0])
        d = torch.tensor(0.0)

    n = n.detach().cpu().numpy()
    d = float(d)
    R_TW_TABLE, P0_TABLE = make_table_frame(n, d)
    V_table, _ = make_box_on_plane(n, d, size=(20.0, 20.0, 1.0))
    return {
        "normal": n,
        "d": d,
        "R_TW_TABLE": R_TW_TABLE,
        "P0_TABLE": P0_TABLE,
        "table_vertices": V_table,
    }
