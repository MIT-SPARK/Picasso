import json
import re
from pathlib import Path

import cv2
import numpy as np
import trimesh


class PicassoSceneReader:
    """Small frame-oriented reader for the Picasso dataset."""

    def __init__(self, scene_dir, zfar=np.inf, resize=1.0):
        self.scene_dir = Path(scene_dir)
        self.resize = resize
        self.zfar = zfar
        self._mesh_cache = {}

        self.color_files = sorted((self.scene_dir / "rgb").glob("*.png"))
        if len(self.color_files) == 0:
            self.color_files = sorted((self.scene_dir / "rgb").glob("*.jpg"))
        if len(self.color_files) == 0:
            raise FileNotFoundError(f"No RGB images found in {self.scene_dir / 'rgb'}")

        with open(self.scene_dir / "intrinsics.json", "r") as ff:
            intrinsics = json.load(ff)
        self.K = np.array(intrinsics["camera_intrinsics"]["K"], dtype=np.float64).reshape(3, 3)

        self.frame_keys = [path.stem for path in self.color_files]
        self.pose_gt = {}
        for pose_file in sorted((self.scene_dir / "pose").glob("*.json")):
            with open(pose_file, "r") as ff:
                self.pose_gt[pose_file.stem] = json.load(ff)

    def get_frame_index(self, frame):
        if isinstance(frame, int):
            return frame
        frame = str(frame)
        if frame.isdigit():
            return int(frame)
        if frame not in self.frame_keys:
            raise KeyError(f"Unknown frame id: {frame}")
        return self.frame_keys.index(frame)

    def get_frame_key(self, frame_idx):
        return self.frame_keys[frame_idx]

    def get_K(self, frame_idx):
        K = self.K.copy()
        if self.resize != 1:
            K[:2, :2] *= self.resize
        return K

    def get_color(self, frame_idx):
        color = cv2.imread(str(self.color_files[frame_idx]), cv2.IMREAD_COLOR)
        if color is None:
            raise FileNotFoundError(f"Color file not readable: {self.color_files[frame_idx]}")
        color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
        if self.resize != 1:
            color = cv2.resize(color, fx=self.resize, fy=self.resize, dsize=None)
        return color

    def get_depth(self, frame_idx):
        color_file = self.color_files[frame_idx]
        depth_file = (self.scene_dir / "depth" / color_file.name).with_suffix(".npy")
        if depth_file.exists():
            depth = np.load(depth_file)
        else:
            depth_file = depth_file.with_suffix(".png")
            if not depth_file.exists():
                raise FileNotFoundError(f"Depth file not found for {color_file.name}")
            depth = cv2.imread(str(depth_file), -1).astype(np.float32) * 1e-3
        if self.resize != 1:
            depth = cv2.resize(
                depth,
                fx=self.resize,
                fy=self.resize,
                dsize=None,
                interpolation=cv2.INTER_NEAREST,
            )
        depth = depth.astype(np.float32)
        depth[depth < 0.001] = 0
        depth[depth > self.zfar] = 0
        return depth

    def get_frame_objects(self, frame_idx):
        frame_key = self.get_frame_key(frame_idx)
        frame_data = self.pose_gt.get(frame_key)
        if frame_data is None:
            return []
        return frame_data.get("objects", [])

    def get_instance_ids_in_image(self, frame_idx):
        return np.arange(len(self.get_frame_objects(frame_idx)), dtype=np.int32)

    def get_instance_label(self, frame_idx, ob_id):
        return self.get_frame_objects(frame_idx)[int(ob_id)]["object_name"]

    def get_mask(self, frame_idx, ob_id):
        frame_key = self.get_frame_key(frame_idx)
        mask_file = self.scene_dir / "mask" / f"{frame_key}_{int(ob_id)}.png"
        if not mask_file.exists():
            raise FileNotFoundError(f"Mask file not found: {mask_file}")
        mask = cv2.imread(str(mask_file), -1)
        if self.resize != 1:
            mask = cv2.resize(
                mask,
                fx=self.resize,
                fy=self.resize,
                dsize=None,
                interpolation=cv2.INTER_NEAREST,
            )
        return mask > 0

    def get_gt_mesh_file(self, frame_idx, ob_id):
        object_name = self.get_instance_label(frame_idx, ob_id)
        model_dir = self.scene_dir.parent.parent / "model"
        candidates = [model_dir / object_name / f"{object_name}.obj"]

        base_name = re.sub(r"\d+$", "", object_name)
        if base_name and base_name != object_name:
            candidates.append(model_dir / base_name / f"{base_name}.obj")

        for mesh_file in candidates:
            if mesh_file.exists():
                return mesh_file

        matching_objs = sorted(model_dir.glob(f"{base_name or object_name}*/**/*.obj"))
        if len(matching_objs) == 1:
            return matching_objs[0]

        tried = "\n  ".join(str(path) for path in candidates)
        raise FileNotFoundError(f"Mesh file not found for '{object_name}'. Tried:\n  {tried}")

    def get_gt_mesh(self, frame_idx, ob_id):
        object_name = self.get_instance_label(frame_idx, ob_id)
        if object_name not in self._mesh_cache:
            mesh = trimesh.load(
                self.get_gt_mesh_file(frame_idx, ob_id),
                force="mesh",
            )
            self._mesh_cache[object_name] = mesh
        return self._mesh_cache[object_name].copy()


def collect_parent_context(dag, node, solved_poses, solved_meshes, reader, frame_idx, table_vertices):
    parent_poses = {"Table": (None, None)}
    parent_meshes = {"Table": [table_vertices]}
    if dag is None:
        return parent_poses, parent_meshes

    for parent in dag.predecessors(node):
        if parent == "Table":
            continue
        if parent not in solved_poses or parent not in solved_meshes:
            continue
        pose_entry = solved_poses[parent]
        mesh_entry = solved_meshes[parent]
        if pose_entry is None or pose_entry[0] is None or mesh_entry is None:
            continue
        label = f"{reader.get_instance_label(frame_idx, int(parent))}_{int(parent)}"
        parent_poses[label] = pose_entry
        parent_meshes[label] = mesh_entry
    return parent_poses, parent_meshes
