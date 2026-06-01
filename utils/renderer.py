import numpy as np
import torch


class TorchVoxelMaskRenderer:
    """Voxel depth renderer for candidate free-space checks."""

    def __init__(
        self,
        mesh_trimesh,
        K_np,
        H,
        W,
        gt_mask,
        gt_depth,
        z_near=0.05,
        z_far=10.0,
        max_batch=128,
        voxel_size=0.05,
        render_size=224,
        margin=20,
    ):
        self.H_full = int(H)
        self.W_full = int(W)
        self.render_size = int(render_size)
        self.margin = int(margin)
        self.z_near = float(z_near)
        self.z_far = float(z_far)
        self.max_batch = int(max_batch)

        self.K_full = np.asarray(K_np, dtype=np.float64)
        self.fx_full = float(self.K_full[0, 0])
        self.fy_full = float(self.K_full[1, 1])
        self.cx_full = float(self.K_full[0, 2])
        self.cy_full = float(self.K_full[1, 2])

        self._compute_crop_from_mask(gt_mask)
        self._adjust_intrinsics_for_crop()

        self.resize_scale = self.render_size / max(self.crop_w, self.crop_h)
        self.scaled_w = int(self.crop_w * self.resize_scale)
        self.scaled_h = int(self.crop_h * self.resize_scale)
        self.pad_left = (self.render_size - self.scaled_w) // 2
        self.pad_top = (self.render_size - self.scaled_h) // 2

        self.fx_render = self.fx_crop * self.resize_scale
        self.fy_render = self.fy_crop * self.resize_scale
        self.cx_render = self.cx_crop * self.resize_scale + self.pad_left
        self.cy_render = self.cy_crop * self.resize_scale + self.pad_top

        self.voxel_centers_np = self._mesh_to_voxels(mesh_trimesh, voxel_size)
        self.voxel_centers_th = torch.from_numpy(self.voxel_centers_np.astype("float32"))
        self.gt_depth_processed = self._process_gt_depth(gt_depth)
        self.process_gt_mask(gt_mask)

    def _process_gt_depth(self, gt_depth_full):
        if isinstance(gt_depth_full, torch.Tensor):
            gt_depth_crop = gt_depth_full[self.v_min:self.v_max, self.u_min:self.u_max]
            gt_depth_scaled = torch.nn.functional.interpolate(
                gt_depth_crop.unsqueeze(0).unsqueeze(0).float(),
                size=(self.scaled_h, self.scaled_w),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            gt_depth_padded = torch.zeros(
                (self.render_size, self.render_size),
                dtype=gt_depth_scaled.dtype,
                device=gt_depth_scaled.device,
            )
            gt_depth_padded[
                self.pad_top:self.pad_top + self.scaled_h,
                self.pad_left:self.pad_left + self.scaled_w,
            ] = gt_depth_scaled
            return gt_depth_padded

        from scipy.ndimage import zoom
        from skimage.transform import resize

        gt_depth_crop = gt_depth_full[self.v_min:self.v_max, self.u_min:self.u_max]
        gt_depth_scaled = zoom(gt_depth_crop, (self.resize_scale, self.resize_scale), order=1)
        if gt_depth_scaled.shape != (self.scaled_h, self.scaled_w):
            gt_depth_scaled = resize(
                gt_depth_scaled,
                (self.scaled_h, self.scaled_w),
                order=1,
                preserve_range=True,
                anti_aliasing=False,
            )
        gt_depth_padded = np.zeros((self.render_size, self.render_size), dtype=gt_depth_scaled.dtype)
        gt_depth_padded[
            self.pad_top:self.pad_top + self.scaled_h,
            self.pad_left:self.pad_left + self.scaled_w,
        ] = gt_depth_scaled
        return gt_depth_padded

    def _compute_crop_from_mask(self, gt_mask):
        if isinstance(gt_mask, torch.Tensor):
            mask_np = gt_mask.detach().cpu().numpy()
        else:
            mask_np = np.asarray(gt_mask)

        if mask_np.ndim == 3:
            mask_np = mask_np[0]

        rows = np.any(mask_np > 0, axis=1)
        cols = np.any(mask_np > 0, axis=0)

        if not rows.any() or not cols.any():
            print("[WARN] Empty GT mask, using center crop")
            h_center = self.H_full // 2
            w_center = self.W_full // 2
            size = min(self.H_full, self.W_full) // 2
            self.v_min = max(0, h_center - size)
            self.v_max = min(self.H_full, h_center + size)
            self.u_min = max(0, w_center - size)
            self.u_max = min(self.W_full, w_center + size)
        else:
            v_indices = np.where(rows)[0]
            u_indices = np.where(cols)[0]
            self.v_min = max(0, v_indices[0] - self.margin)
            self.v_max = min(self.H_full, v_indices[-1] + 1 + self.margin)
            self.u_min = max(0, u_indices[0] - self.margin)
            self.u_max = min(self.W_full, u_indices[-1] + 1 + self.margin)

        self.crop_h = self.v_max - self.v_min
        self.crop_w = self.u_max - self.u_min

    def _adjust_intrinsics_for_crop(self):
        self.fx_crop = self.fx_full
        self.fy_crop = self.fy_full
        self.cx_crop = self.cx_full - self.u_min
        self.cy_crop = self.cy_full - self.v_min

    def _mesh_to_voxels(self, mesh, voxel_size):
        return mesh.voxelized(pitch=voxel_size).points.astype(np.float32)

    def render_depth(self, R_batch, t_batch):
        if isinstance(R_batch, torch.Tensor):
            device = R_batch.device
            dtype = R_batch.dtype
            R = R_batch
            t = t_batch
            return_torch = True
        else:
            device = torch.device("cpu")
            dtype = torch.float32
            R = torch.from_numpy(np.asarray(R_batch)).to(device=device, dtype=dtype)
            t = torch.from_numpy(np.asarray(t_batch)).to(device=device, dtype=dtype)
            return_torch = False

        B = R.shape[0]
        H = W = self.render_size
        voxels = self.voxel_centers_th.to(device=device, dtype=dtype)
        depths_all = []

        for i in range(0, B, self.max_batch):
            end = min(i + self.max_batch, B)
            chunk_R = R[i:end]
            chunk_t = t[i:end]

            vox_cam = torch.matmul(voxels.unsqueeze(0), chunk_R.transpose(1, 2)) + chunk_t[:, None, :]
            x, y, z = vox_cam[..., 0], vox_cam[..., 1], vox_cam[..., 2]

            z_safe = torch.where(z > self.z_near, z, torch.ones_like(z))
            u = self.fx_render * x / z_safe + self.cx_render
            v = self.fy_render * y / z_safe + self.cy_render

            u_int = torch.round(u).to(torch.int64)
            v_int = torch.round(v).to(torch.int64)
            valid = (z > self.z_near) & (z < self.z_far)
            valid = valid & (u_int >= 0) & (u_int < W)
            valid = valid & (v_int >= 0) & (v_int < H)

            chunk_size = chunk_R.shape[0]
            depth_buffer = torch.full((chunk_size, H, W), float("inf"), device=device, dtype=dtype)
            b_idx, n_idx = torch.where(valid)
            if b_idx.numel() > 0:
                u_valid = u_int[b_idx, n_idx]
                v_valid = v_int[b_idx, n_idx]
                z_valid = z[b_idx, n_idx]
                linear_idx = b_idx * (H * W) + v_valid * W + u_valid
                depth_flat = depth_buffer.view(-1)
                depth_flat.scatter_reduce_(0, linear_idx, z_valid, reduce="amin", include_self=True)
                depth_buffer = depth_flat.view(chunk_size, H, W)

            depths_all.append(depth_buffer)

        depths = torch.cat(depths_all, dim=0)
        if return_torch:
            return depths.to(device=device, dtype=dtype)
        return depths.cpu().numpy()

    def check_depth_violation(self, rendered_depth, tolerance=0.01):
        gt_depth = self.gt_depth_processed
        gt_mask = self.gt_mask_processed

        if isinstance(rendered_depth, torch.Tensor):
            device = rendered_depth.device
            gt_depth = gt_depth.to(device) if isinstance(gt_depth, torch.Tensor) else torch.from_numpy(gt_depth).to(device)
            gt_mask = gt_mask.to(device) if isinstance(gt_mask, torch.Tensor) else torch.from_numpy(gt_mask).to(device)

        valid_comparison = (rendered_depth < float("inf")) & (gt_depth > 0) & (gt_mask > 0)
        if valid_comparison.sum() == 0:
            return False, 0.0

        violation = (gt_depth - rendered_depth) > tolerance
        if isinstance(violation, torch.Tensor):
            violation_count = (violation & valid_comparison).sum().item()
            valid_count = valid_comparison.sum().item()
        else:
            violation_count = (violation & valid_comparison).sum()
            valid_count = valid_comparison.sum()

        violation_ratio = violation_count / max(valid_count, 1)
        return violation_ratio > 0.1, violation_ratio

    def process_gt_mask(self, gt_mask_full):
        if isinstance(gt_mask_full, torch.Tensor):
            gt_crop = gt_mask_full[self.v_min:self.v_max, self.u_min:self.u_max]
            gt_scaled = torch.nn.functional.interpolate(
                gt_crop.unsqueeze(0).unsqueeze(0).float(),
                size=(self.scaled_h, self.scaled_w),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            gt_padded = torch.zeros(
                (self.render_size, self.render_size),
                dtype=gt_scaled.dtype,
                device=gt_scaled.device,
            )
            gt_padded[
                self.pad_top:self.pad_top + self.scaled_h,
                self.pad_left:self.pad_left + self.scaled_w,
            ] = gt_scaled
            self.gt_mask_processed = gt_padded
            return gt_padded

        from scipy.ndimage import zoom
        from skimage.transform import resize

        gt_crop = gt_mask_full[self.v_min:self.v_max, self.u_min:self.u_max]
        gt_scaled = zoom(gt_crop, (self.resize_scale, self.resize_scale), order=1)
        if gt_scaled.shape != (self.scaled_h, self.scaled_w):
            gt_scaled = resize(
                gt_scaled,
                (self.scaled_h, self.scaled_w),
                order=1,
                preserve_range=True,
                anti_aliasing=False,
            )
        gt_padded = np.zeros((self.render_size, self.render_size), dtype=gt_scaled.dtype)
        gt_padded[
            self.pad_top:self.pad_top + self.scaled_h,
            self.pad_left:self.pad_left + self.scaled_w,
        ] = gt_scaled
        self.gt_mask_processed = gt_padded
        return gt_padded
