
import utils.sampling_helper as sh
import torch as th
import numpy as np
from typing import List
from math import gcd, sqrt

def _stack_to_torch(R_list: List[np.ndarray], t_list: List[np.ndarray], device, dtype):
    R_stack = th.from_numpy(np.stack(R_list, 0)).to(device=device, dtype=dtype)
    t_stack = th.from_numpy(np.stack(t_list, 0)).to(device=device, dtype=dtype)
    NR, NT = R_stack.shape[0], t_stack.shape[0]
    iR, it = th.arange(NR, device=device), th.arange(NT, device=device)
    gR, gT = th.meshgrid(iR, it, indexing="ij")
    return R_stack, t_stack, gR.reshape(-1), gT.reshape(-1)

def idx_to_ijk(idx, gx, gy, gz, device=None):
    if device is not None:
        idx = idx.to(device)
    plane = gy * gz
    ix, rem = th.div(idx, plane, rounding_mode='floor'), idx % plane
    iy, iz = th.div(rem, gz, rounding_mode='floor'), rem % gz
    return ix, iy, iz


def coarse_mask_indices(gx, gy, gz, device):
    NT = gx * gy * gz
    all_idx = th.arange(NT, device=device)
    ix, iy, iz = idx_to_ijk(all_idx, gx, gy, gz, device=device)
    return (ix % 2 == 0) & (iy % 2 == 0) & (iz % 2 == 0)

def rotmat_to_quat(R):
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    t = m00 + m11 + m22
    w = th.sqrt(th.clamp(1.0 + t, min=0)) / 2.0
    x = th.sign(m21 - m12) * th.sqrt(th.clamp(1.0 + m00 - m11 - m22, min=0)) / 2.0
    y = th.sign(m02 - m20) * th.sqrt(th.clamp(1.0 - m00 + m11 - m22, min=0)) / 2.0
    z = th.sign(m10 - m01) * th.sqrt(th.clamp(1.0 - m00 - m11 + m22, min=0)) / 2.0
    q = th.stack([w, x, y, z], dim=-1)
    q = q / th.clamp(q.norm(dim=-1, keepdim=True), min=1e-12)
    q = th.where(q[..., :1] < 0, -q, q)
    return q

def covering_subset_indices_like_so3_grid_fib(N_total: int, M_subset: int, device=None):
    N_total = int(N_total)
    M_subset = int(M_subset)
    if M_subset <= 0 or N_total <= 0:
        return th.zeros((0,), dtype=th.long, device=device)

    s = _coprime_stride(N_total)
    idxs = [(s * t) % N_total for t in range(M_subset)]
    return th.as_tensor(idxs, dtype=th.long, device=device)


def _coprime_stride(n: int) -> int:
    if n <= 2:
        return 1
    phi = (1.0 + sqrt(5.0)) / 2.0
    s = int(round(n / phi))
    s = max(1, min(n - 1, s))
    if gcd(s, n) != 1:
        up = down = 0
        while True:
            up += 1
            if s + up < n and gcd(s + up, n) == 1:
                s = s + up
                break
            down += 1
            if s - down >= 1 and gcd(s - down, n) == 1:
                s = s - down
                break
    return s

class FixedInputCache:
    def __init__(self, device=None):
        self.R_locals = sh.so3_grid_fib(N=1024)
        self.t_locals = sh.small_translation_grid(
            temperature=0.501, steps=20
        )

        self.Nc_eff = 512
        self.NR = self.R_locals.shape[0]
        self.NT = self.t_locals.shape[0]

        if device is None:
            self.device = th.device("cuda" if th.cuda.is_available() else "cpu")
        else:
            self.device = th.device(device)
        self.dtype = th.float32

        self.R_stack, self.t_stack, self.iR_flat, self.it_flat = _stack_to_torch(
            self.R_locals, self.t_locals, self.device, self.dtype
        )
        self.topk_rot = 16
        self.k_nbR = 8
        self.g = int(round(self.NT ** (1 / 3)))
        self.gx = self.gy = self.gz = self.g
        self.topk_coarse = 16
        self.radius = 1

        self.coarse_mask = coarse_mask_indices(self.gx, self.gy, self.gz, device=self.device)
        self.all_t = th.arange(self.NT, device=self.device)
        self.coarse_idx = self.all_t[self.coarse_mask]
        self.t_b = self.t_stack.index_select(0, self.coarse_idx)
        self.bc = self.t_b.shape[0]

        self.RT_stack = self.R_stack.transpose(1, 2).contiguous()
        self.q_all = rotmat_to_quat(self.R_stack)
        self.rot_coarse_idx = covering_subset_indices_like_so3_grid_fib(
            N_total=self.NR,
            M_subset=self.Nc_eff,
            device=self.device
        )


class PicassoLocalRefinementCache:
    def __init__(
        self,
        R_center,
        device=None,
        rot_max_deg=30.0,
        rot_step_deg=5.0,
        translation_temperature=0.501,
        translation_steps=20,
        topk_rot=16,
        k_nbR=8,
        topk_coarse=16,
        radius=1,
        coarse_rotations=512,
    ):
        self.R_locals = sh.sample_grid_SO3_tangent(
            np.asarray(R_center, dtype=np.float32),
            max_deg=float(rot_max_deg),
            step_deg=float(rot_step_deg),
        )
        self.t_locals = sh.small_translation_grid(
            temperature=translation_temperature,
            steps=translation_steps,
        )

        self.Nc_eff = int(min(coarse_rotations, len(self.R_locals)))
        self.NR = len(self.R_locals)
        self.NT = self.t_locals.shape[0]

        if device is None:
            self.device = th.device("cuda" if th.cuda.is_available() else "cpu")
        else:
            self.device = th.device(device)
        self.dtype = th.float32

        self.R_stack, self.t_stack, self.iR_flat, self.it_flat = _stack_to_torch(
            self.R_locals, self.t_locals, self.device, self.dtype
        )
        self.topk_rot = int(min(topk_rot, self.NR))
        self.k_nbR = int(min(k_nbR, self.NR))
        self.g = int(round(self.NT ** (1 / 3)))
        self.gx = self.gy = self.gz = self.g
        self.topk_coarse = int(topk_coarse)
        self.radius = int(radius)

        self.coarse_mask = coarse_mask_indices(self.gx, self.gy, self.gz, device=self.device)
        self.all_t = th.arange(self.NT, device=self.device)
        self.coarse_idx = self.all_t[self.coarse_mask]
        self.t_b = self.t_stack.index_select(0, self.coarse_idx)
        self.bc = self.t_b.shape[0]

        self.RT_stack = self.R_stack.transpose(1, 2).contiguous()
        self.q_all = rotmat_to_quat(self.R_stack)
        self.rot_coarse_idx = covering_subset_indices_like_so3_grid_fib(
            N_total=self.NR,
            M_subset=self.Nc_eff,
            device=self.device,
        )
