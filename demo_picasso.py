import argparse
import json
from pathlib import Path

from utils.demo_visualization import dump_reconstruction_video, visualize_alignment
from utils.graph_utils import load_dependency_graph
from utils.picasso_scene import PicassoSceneReader, collect_parent_context
from utils.table_estimation import estimate_table_from_depth


def solve_scene(args):
    from utils.picasso_release import align_mesh_to_depth_mask

    scene_dir = Path(args.scene_dir) if args.scene_dir else Path(args.picasso_dir) / "test" / args.scene
    reader = PicassoSceneReader(scene_dir, zfar=args.zfar)
    frame_idx = reader.get_frame_index(args.frame)
    frame_key = reader.get_frame_key(frame_idx)

    graph_json = (
        Path(args.dependency_graph_json)
        if args.dependency_graph_json
        else Path(__file__).resolve().parent
        / "dependency_graph_picasso_dataset"
        / scene_dir.name
        / "dependency_graph.json"
    )
    dag, order = load_dependency_graph(graph_json)

    color = reader.get_color(frame_idx) if args.visualize else None
    depth = reader.get_depth(frame_idx)
    K = reader.get_K(frame_idx)
    object_ids = reader.get_instance_ids_in_image(frame_idx)
    masks = [reader.get_mask(frame_idx, ob_id) for ob_id in object_ids]

    plane = estimate_table_from_depth(depth, K, masks)
    solved_poses = {"Table": (None, None)}
    solved_meshes = {"Table": [plane["table_vertices"]]}
    object_results = []

    processing_order = [node for node in order if node != "Table"]
    if args.max_objects is not None:
        processing_order = processing_order[: args.max_objects]
    print(f"[Picasso Demo] scene={scene_dir.name} frame={frame_key}")
    print(f"[Picasso Demo] processing order={processing_order}")

    for node in processing_order:
        ob_id = int(node)
        label = reader.get_instance_label(frame_idx, ob_id)
        mask = reader.get_mask(frame_idx, ob_id)
        mesh = reader.get_gt_mesh(frame_idx, ob_id)

        parent_poses, parent_meshes = collect_parent_context(
            dag,
            node,
            solved_poses,
            solved_meshes,
            reader,
            frame_idx,
            plane["table_vertices"],
        )

        result = align_mesh_to_depth_mask(
            depth=depth,
            ob_mask=mask,
            K=K,
            mesh=mesh,
            parents_poses=parent_poses,
            parents_meshes=parent_meshes,
            voxel=args.voxel,
            device=args.device,
            use_physics=not args.disable_physics,
            scale_min=args.scale_min,
            scale_max=args.scale_max,
            num_levels=args.num_levels,
            num_samples_per_level=args.num_samples_per_level,
            debug_visualize_physics=args.debug_visualize_physics,
            filter_voxel_size=args.filter_voxel_size,
            filter_max_points=args.filter_max_points,
            filter_far_percentile=args.filter_far_percentile,
        )

        mesh_final = mesh.copy()
        mesh_final.vertices *= result["scale"]
        pose = result["pose"]
        solved_poses[node] = (pose[:3, :3], pose[:3, 3])
        solved_meshes[node] = mesh_final

        print(
            f"  object {ob_id} ({label}): "
            f"loss={result['loss']:.6f}, scale={result['scale']:.4f}, "
            f"physics={'violate' if result['violates_physics'] else 'ok'}"
        )
        object_results.append(
            {
                "object_id": ob_id,
                "label": label,
                "pose": pose.tolist(),
                "scale": float(result["scale"]),
                "loss": float(result["loss"]),
                "violates_physics": bool(result["violates_physics"]),
            }
        )

    output_dir = Path(args.output_dir) / scene_dir.name / str(frame_key)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "results.json"
    with open(result_path, "w") as ff:
        json.dump(
            {
                "scene": scene_dir.name,
                "frame": frame_key,
                "graph_json": str(graph_json),
                "use_physics": not args.disable_physics,
                "plane": {
                    "normal": plane["normal"].tolist(),
                    "d": float(plane["d"]),
                    "R_TW_TABLE": plane["R_TW_TABLE"].tolist(),
                    "P0_TABLE": plane["P0_TABLE"].tolist(),
                },
                "objects": object_results,
            },
            ff,
            indent=2,
        )
    print(f"[Picasso Demo] wrote {result_path}")

    if args.visualize:
        visualize_alignment(color, depth, K, solved_meshes, solved_poses, stride=args.vis_stride)

    if args.dump_video:
        dump_reconstruction_video(
            plane=plane,
            solved_meshes=solved_meshes,
            solved_poses=solved_poses,
            output_dir=Path(args.output_dir),
            scene_name=scene_dir.name,
            frame_key=str(frame_key),
            length=args.video_length,
        )


def build_argparser():
    parser = argparse.ArgumentParser(description="GT-shape Picasso physics demo")
    parser.add_argument("--picasso_dir", type=str, default="/home/jimmyyu/datasets/Picasso")
    parser.add_argument("--scene", type=str, default="rack_cup_bowl")
    parser.add_argument("--scene_dir", type=str, default=None)
    parser.add_argument("--frame", type=str, default="0")
    parser.add_argument("--dependency_graph_json", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--zfar", type=float, default=5.0)
    parser.add_argument("--voxel", type=float, default=0.05)
    parser.add_argument("--scale_min", type=float, default=1.0)
    parser.add_argument("--scale_max", type=float, default=1.0)
    parser.add_argument("--num_levels", type=int, default=1)
    parser.add_argument("--num_samples_per_level", type=int, default=1)
    parser.add_argument("--disable_physics", action="store_true")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--vis_stride", type=int, default=6)
    parser.add_argument("--dump_video", action="store_true")
    parser.add_argument("--video_length", type=int, default=100)
    parser.add_argument("--debug_visualize_physics", action="store_true")
    parser.add_argument("--max_objects", type=int, default=None)
    parser.add_argument("--filter_voxel_size", type=float, default=0.005)
    parser.add_argument("--filter_max_points", type=int, default=12000)
    parser.add_argument("--filter_far_percentile", type=float, default=95.0)
    return parser


if __name__ == "__main__":
    solve_scene(build_argparser().parse_args())
