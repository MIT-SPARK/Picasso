import numpy as np
import cv2
import os
import pyvista as pv
import trimesh


def depth2xyzmap(depth, K):
    invalid_mask = depth < 0.001
    H, W = depth.shape[:2]
    vs, us = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    zs = depth[vs, us]
    xs = (us - K[0, 2]) * zs / K[0, 0]
    ys = (vs - K[1, 2]) * zs / K[1, 1]
    xyz_map = np.stack((xs, ys, zs), axis=-1).astype(np.float32)
    xyz_map[invalid_mask] = 0
    return xyz_map


def add_mesh_with_texture(plotter, mesh, color=None, opacity=1.0):
    pv_mesh = pv.wrap(mesh)
    if color is not None:
        rgb = np.asarray(color, dtype=np.float64).reshape(-1)
        if rgb.size >= 3:
            plotter.add_mesh(pv_mesh, color=np.clip(rgb[:3], 0.0, 1.0), opacity=opacity)
            return

    if hasattr(mesh, "visual") and hasattr(mesh.visual, "vertex_colors"):
        colors = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(np.float32) / 255.0
        plotter.add_mesh(pv_mesh, scalars=colors, rgb=True, opacity=opacity)
    elif hasattr(mesh, "visual") and hasattr(mesh.visual, "material"):
        plotter.add_mesh(pv_mesh, opacity=opacity)
    elif hasattr(mesh, "visual") and hasattr(mesh.visual, "face_colors"):
        plotter.add_mesh(pv_mesh, opacity=opacity)
    else:
        plotter.add_mesh(pv_mesh, color="white", opacity=opacity)


def visualize_alignment(color, depth, K, solved_meshes, solved_poses, stride=6):
    xyz = depth2xyzmap(depth, K)
    pts = xyz[::stride, ::stride].reshape(-1, 3)
    colors = color[::stride, ::stride].reshape(-1, 3)
    valid = np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0)
    pts = np.ascontiguousarray(pts[valid], dtype=np.float64)
    colors = np.ascontiguousarray(colors[valid].astype(np.float64) / 255.0)

    plotter = pv.Plotter()
    plotter.set_background("white")
    plotter.add_axes()
    plotter.add_mesh(
        pv.PolyData(pts),
        scalars=np.ascontiguousarray(colors, dtype=np.float64),
        rgb=True,
        point_size=3.0,
        render_points_as_spheres=True,
        opacity=0.35,
    )
    palette = np.array(
        [
            [0.85, 0.20, 0.20],
            [0.12, 0.47, 0.71],
            [0.20, 0.63, 0.17],
            [1.00, 0.50, 0.05],
            [0.58, 0.40, 0.74],
            [0.55, 0.34, 0.29],
        ],
        dtype=np.float64,
    )

    for idx, node in enumerate(sorted(solved_meshes.keys(), key=lambda x: str(x))):
        if node == "Table":
            continue
        mesh = solved_meshes[node]
        pose = solved_poses[node]
        if mesh is None or pose is None or pose[0] is None:
            continue
        mesh_world = mesh.copy()
        R_obj, t_obj = pose
        mesh_world.vertices = (R_obj @ mesh_world.vertices.T).T + t_obj
        obj_color = palette[idx % len(palette)]
        add_mesh_with_texture(plotter, mesh_world, color=obj_color, opacity=0.9)

        try:
            sampled, _ = trimesh.sample.sample_surface(mesh_world, count=4000)
            plotter.add_mesh(
                pv.PolyData(sampled),
                color=obj_color,
                point_size=6.0,
                render_points_as_spheres=True,
                opacity=1.0,
            )
        except Exception:
            pass

    plotter.show(title="Picasso Physics Demo")


def get_predicted_meshes_in_camera_frame(solved_meshes, solved_poses):
    meshes_cam = []
    for node in sorted(solved_meshes.keys(), key=lambda x: str(x)):
        if node == "Table":
            continue
        mesh = solved_meshes[node]
        pose = solved_poses[node]
        if mesh is None or pose is None or pose[0] is None:
            continue
        R_obj, t_obj = pose
        mesh_cam = mesh.copy()
        mesh_cam.vertices = (R_obj @ mesh_cam.vertices.T).T + t_obj
        meshes_cam.append(mesh_cam)
    return meshes_cam


def make_ground_plane_mesh(plane, meshes_cam):
    normal = np.asarray(plane["normal"], dtype=np.float64)
    normal = normal / (np.linalg.norm(normal) + 1e-12)
    offset = float(plane["d"])

    if len(meshes_cam) > 0:
        all_verts = np.vstack([np.asarray(mesh.vertices) for mesh in meshes_cam])
        scene_center = all_verts.mean(axis=0)
        dist_to_plane = normal.dot(scene_center) + offset
        plane_center = scene_center - dist_to_plane * normal
        scene_min = all_verts.min(axis=0)
        scene_max = all_verts.max(axis=0)
        scene_diagonal = np.linalg.norm(scene_max - scene_min)
        plane_size = max(scene_diagonal * 1.1, 0.2)
    else:
        plane_center = -offset * normal
        plane_size = 1.0

    plane_mesh = pv.Plane(
        center=plane_center,
        direction=normal,
        i_size=plane_size,
        j_size=plane_size,
    )
    return plane_mesh, plane_size


def _scene_bounds(meshes):
    points = []
    for mesh in meshes:
        if isinstance(mesh, trimesh.Trimesh):
            points.append(np.asarray(mesh.vertices))
        elif hasattr(mesh, "points"):
            points.append(np.asarray(mesh.points))
    if not points:
        center = np.zeros(3, dtype=np.float64)
        radius = 1.0
        return center, radius
    all_pts = np.vstack(points)
    center = all_pts.mean(axis=0)
    radius = max(float(np.linalg.norm(all_pts.max(axis=0) - all_pts.min(axis=0))), 0.5)
    return center, radius


def _add_meshes_to_plotter(plotter, meshes):
    palette = np.array(
        [
            [0.85, 0.20, 0.20],
            [0.12, 0.47, 0.71],
            [0.20, 0.63, 0.17],
            [1.00, 0.50, 0.05],
            [0.58, 0.40, 0.74],
            [0.55, 0.34, 0.29],
        ],
        dtype=np.float64,
    )
    for idx, mesh in enumerate(meshes):
        if isinstance(mesh, trimesh.Trimesh):
            add_mesh_with_texture(plotter, mesh, color=palette[idx % len(palette)], opacity=0.95)
        else:
            plotter.add_mesh(mesh, color=[0.75, 0.75, 0.75], opacity=0.35)


def generate_multiple_view_screenshots(meshes, folder, prefix="picasso_reconstruction", image_size=(2560, 1440)):
    folder.mkdir(parents=True, exist_ok=True)
    center, radius = _scene_bounds(meshes)
    views = {
        "front": (center + np.array([0.0, -1.8 * radius, 0.7 * radius]), center, (0, 0, 1)),
        "side": (center + np.array([1.8 * radius, 0.0, 0.7 * radius]), center, (0, 0, 1)),
        "top": (center + np.array([0.0, 0.0, 2.0 * radius]), center, (0, 1, 0)),
        "orbit": (center + np.array([1.4 * radius, -1.4 * radius, 0.9 * radius]), center, (0, 0, 1)),
    }

    for name, camera_position in views.items():
        plotter = pv.Plotter(off_screen=True, window_size=image_size)
        plotter.set_background("white")
        _add_meshes_to_plotter(plotter, meshes)
        plotter.camera_position = camera_position
        plotter.camera.zoom(1.2)
        plotter.screenshot(str(folder / f"{prefix}_{name}.png"))
        plotter.close()


def cam_traj_fn_orbit(i, pl):
    """Simple orbiting camera trajectory for PyVista."""
    if i == 0:
        pl.camera_position = "xy"
        pl.camera.azimuth = 10
        pl.camera.roll = 180
        pl.camera.elevation = 30
    else:
        pl.camera.azimuth = 10 + i * 2
        pl.camera.roll = 180 - i * 0.025
        pl.camera.elevation = 30 - i * 0.25


VIDEO_EXTS = {".mp4", ".gif", ".avi", ".mov"}


def generate_video_from_meshes(meshes, cam_traj_fn, length, path, fps=30):
    """Make an orbiting video around the meshes as a real video file."""
    path = str(path)
    root, ext = os.path.splitext(path)
    if ext.lower() not in VIDEO_EXTS:
        path = root + ".mp4"

    pl = pv.Plotter(off_screen=True)
    pl.open_movie(path, framerate=fps)

    for mesh in meshes:
        add_mesh_with_texture(pl, mesh)

    pl.show(auto_close=False)
    cam_traj_fn(0, pl)
    pl.write_frame()
    for i in range(1, length):
        cam_traj_fn(i, pl)
        pl.update()
        pl.write_frame()
    pl.close()


def save_rgb_and_mask_overlay(color, masks, folder, frame_key):
    rgb_bgr = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(folder / f"rgb_{frame_key}.jpg"), rgb_bgr)

    mask_union = np.zeros(color.shape[:2], dtype=np.uint8)
    for mask in masks:
        if mask is not None:
            mask_union = np.maximum(mask_union, mask.astype(np.uint8))

    overlay = color.copy()
    overlay[mask_union > 0] = (
        0.55 * overlay[mask_union > 0] + 0.45 * np.array([0, 255, 0])
    ).astype(np.uint8)
    cv2.imwrite(str(folder / f"rgb_masked_{frame_key}.jpg"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


def dump_reconstruction_video(
    plane,
    solved_meshes,
    solved_poses,
    output_dir,
    scene_name,
    frame_key,
    length=100,
):
    folder = output_dir / "videos" / f"scene_{scene_name}_view_{frame_key}"
    folder.mkdir(parents=True, exist_ok=True)

    meshes_cam = get_predicted_meshes_in_camera_frame(solved_meshes, solved_poses)
    plane_mesh, plane_size = make_ground_plane_mesh(plane, meshes_cam)
    meshes_for_video = [*meshes_cam, plane_mesh]

    print(f"\n[Video] Generating visualization for frame {frame_key}...")
    print(f"  Ground plane mesh created (size: {plane_size:.2f}m)")
    print(f"  Video will show {len(meshes_cam)} objects + ground plane")

    video_path = folder / "mesh_video.mp4"
    try:
        generate_video_from_meshes(
            meshes_for_video,
            cam_traj_fn_orbit,
            length=length,
            path=video_path,
            fps=30,
        )
        print(f"  Video saved to {video_path}")
    except Exception as exc:
        print(f"  [WARN] Video generation failed: {exc}")
