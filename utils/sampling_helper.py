import math

import numpy as np

# ==================== Helpers & Sampling ====================
def hat(omega):
    x, y, z = omega
    return np.array([[0, -z, y],
                     [z,  0, -x],
                     [-y, x,  0]], dtype=float)

def exp_so3(omega):
    theta = np.linalg.norm(omega)
    if theta < 1e-12:
        return np.eye(3)
    K = hat(omega / theta)
    return np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * (K @ K)

def sample_grid_SO3_tangent(R0, max_deg=30.0, step_deg=5.0, include_zero=True):
    """
    Deterministic local grid in so(3), mapped via exp to SO(3).
    Creates a cube grid with spacing `step_deg`, prunes to geodesic ball ||omega||<=max_deg.
    """
    th_max = math.radians(max_deg)
    h = math.radians(step_deg)
    # Build a symmetric 1D grid around 0: e.g., [-2h,-h,0,h,2h,...]
    # Ensure coverage up to th_max along each axis
    m = int(math.ceil(th_max / h))
    vals = np.arange(-m, m+1) * h

    omegas = []
    for wx in vals:
        for wy in vals:
            for wz in vals:
                if wx==0 and wy==0 and wz==0 and not include_zero:
                    continue
                n = math.sqrt(wx*wx + wy*wy + wz*wz)
                if n <= th_max + 1e-12:
                    omegas.append(np.array([wx, wy, wz], dtype=float))

    # Map to rotations
    Rs = [R0 @ exp_so3(om) for om in omegas]
    return Rs

def small_translation_grid(temperature=0.02, steps=3, dtype=float):
    offs = np.linspace(-temperature, temperature, steps, dtype=dtype)
    grid = np.stack(np.meshgrid(offs, offs, offs, indexing='ij'), axis=-1).reshape(-1, 3)
    return grid

def so3_grid_fib(N, dtype=float, newton_iters=50, tol=1e-12):
    N = int(N)
    if N <= 0:
        return np.zeros((0, 3, 3), dtype=dtype)

    L0 = max(1, round((N / 2.0) ** (1 / 3)))
    best = None
    for dL in range(-3, 4):
        L = max(1, L0 + dL)
        M = max(1, int(round(N / L)))
        for tweak in (-1, 0, 1):
            Mt = max(1, M + tweak)
            cost = abs(Mt * L - N) + 0.2 * abs(Mt - 2 * L * L)
            if best is None or cost < best[0]:
                best = (cost, Mt, L)
    M, L = int(best[1]), int(best[2])
    while M * L < N:
        M += 1

    k = np.arange(M, dtype=dtype)
    z = 2.0 * (k + 0.5) / M - 1.0
    phi = (np.pi * (3.0 - np.sqrt(5.0))) * k
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    axes = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1).astype(dtype)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)

    u = (np.arange(L, dtype=dtype) + 0.5) / L
    a = np.pi * u
    for _ in range(newton_iters):
        f = a - np.sin(a) - np.pi * u
        df = 1.0 - np.cos(a)
        step = f / np.clip(df, 1e-15, None)
        a -= step
        if np.max(np.abs(step)) < tol:
            break
    a = np.clip(a, 0.0, np.pi).astype(dtype)

    ax = axes
    A = ax[:, :, None] * ax[:, None, :]
    ux, uy, uz = ax[:, 0], ax[:, 1], ax[:, 2]
    zeros = np.zeros_like(ux)
    K = np.stack([
        np.stack([ zeros,  -uz,   uy], axis=-1),
        np.stack([   uz, zeros,  -ux], axis=-1),
        np.stack([  -uy,   ux, zeros], axis=-1)
    ], axis=1)

    I = np.eye(3, dtype=dtype)[None, None, :, :]
    ca = np.cos(a)[None, :, None, None]
    sa = np.sin(a)[None, :, None, None]
    one_minus_ca = 1.0 - ca

    R = ca * I + one_minus_ca * A[:, None, :, :] + sa * K[:, None, :, :]
    R = R.reshape(-1, 3, 3)
    return np.ascontiguousarray(R[:N])





