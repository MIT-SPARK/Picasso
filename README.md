<h2 align="center">
  <b>Picasso: Holistic Scene Reconstruction<br>with Physics-Constrained Sampling</b>

  <b><i>RSS 2026</i></b>
</h2>

<p align="center">
  <a href="https://arxiv.org/abs/2602.08058"><img src="https://img.shields.io/badge/Paper-arXiv-red?style=plastic&logo=adobeacrobatreader&logoColor=red" alt="Paper arXiv"></a>
  <a href="https://drive.google.com/drive/folders/1SYQuy_wqKPX4u-_EMdrUTY7LQmDcESW5"><img src="https://img.shields.io/badge/Dataset-Google%20Drive-green?style=plastic&logo=googledrive&logoColor=green" alt="Dataset"></a>
  <a href="https://www.youtube.com/watch?v=8Xj3u5O0Sss"><img src="https://img.shields.io/badge/Video-YouTube-blue?style=plastic&logo=youtube&logoColor=blue" alt="Video"></a>
</p>

<p align="center">
    <a href="https://xihangyu630.github.io/">Xihang Yu</a><sup>1</sup>,
    <a href="https://www.rajattalak.com/">Rajat Talak</a><sup>2</sup>,
    <a href="https://lorenzos.io/">Lorenzo Shaikewitz</a><sup>1</sup>,
    <a href="https://lucacarlone.mit.edu/">Luca Carlone</a><sup>1</sup>
</p>

<p align="center">
    <sup>1</sup>Massachusetts Institute of Technology &nbsp;&nbsp; <sup>2</sup> National University of Singapore
</p>

<p align="center">
    <img src="media/block_diagram.png" width="100%" alt="Picasso pipeline block diagram">
</p>

Picasso presents holistic, physics-constrained reconstruction of contact-rich multi-object scenes. While geometrically accurate reconstructions can still be physically implausible under occlusion and sensor noise, Picasso reasons over the scene jointly instead of reconstructing each object in isolation. We also introduce the Picasso dataset, a benchmark of 10 real-world contact-rich scenes.

## News
- ![](https://img.shields.io/badge/New!-8A2BE2) [2026-04-27] Picasso is accepted to RSS 2026.
- [2026-02-08] Picasso preprint is available on [arXiv](https://arxiv.org/abs/2602.08058).
- [2025-02-08] The Picasso dataset is available on [Google Drive](https://drive.google.com/drive/folders/1SYQuy_wqKPX4u-_EMdrUTY7LQmDcESW5).

## Installation
Create an environment with Python 3.11:

```bash
conda create -n picasso python=3.11
conda activate picasso
```

Install PyTorch, PyTorch3D, and the remaining Python dependencies. The exact PyTorch/PyTorch3D command depends on your CUDA version; for the rest of the stack:

```bash
pip install numpy scipy scikit-image opencv-python open3d pyvista trimesh networkx libigl
```


## Data

Download the Picasso dataset using:

```
wget -O data.zip "https://drive.usercontent.google.com/download?id=1v9l7VZ7OByZit9nhoAYW2VwbsjGEHEwJ&export=download&confirm=yes"
unzip data.zip
rm data.zip
```

The Picasso dataset contains 10 real-world contact-rich scenes:

<p align="center">
    <img src="media/picasso_dataset.png" width="90%" alt="Picasso dataset teaser">
</p>

The demo expects the dataset root to look like:

```text
Picasso/
├── model/
│   └── <object_name>/
│       └── <object_name>.obj
└── test/
    └── <scene_name>/
        ├── rgb/
        │   └── 0.jpg
        ├── depth/
        │   └── 0.npy or 0.png or 0.conf
        ├── mask/
        │   └── 0_<object_id>.png
        ├── pose/
        │   └── 0.json
        ├── intrinsics.json
        |
        └── scene_gt.json
```

Dependency graphs for the released scenes are included in:

```text
dependency_graph_picasso_dataset/<scene_name>/dependency_graph.json
```

Each graph describes support/dependency edges, for example `Table -> holder -> bowl`.

## Demo

Run the demo on the `holder_bowl` scene:

```bash
python demo_picasso.py \
  --picasso_dir Picasso \
  --scene holder_bowl \
  --frame 9 \
  --device cuda:0 \
  --output_dir ./output
  --dump_video
  --visualize
```

Useful arguments:
- `--scene`: scene name under `Picasso/test`.
- `--frame`: frame index or frame key.
- `--dependency_graph_json`: override the default dependency graph.
- `--disable_physics`: use geometric matching without physics filtering.
- `--scale_min`, `--scale_max`: search object scale range.
- `--num_levels`, `--num_samples_per_level`: scale-search refinement settings.
- `--max_objects`: process only the first N non-table graph nodes.
- `--output_dir`: result directory, default `./output`.
- `--dump_video`: save an orbiting video of the final predicted scene.
- `--video_length`: number of frames in the output video, default `100`.
- `--visualize`: enable the interactive PyVista visualization window.

### Output

The demo writes pose results to:

```text
output/<scene>/<frame_key>/results.json
```

When `--dump_video` is enabled, it also writes:

```text
output/videos/scene_<scene>_view_<frame_key>/mesh_video.mp4
```

For example, the `holder_bowl` demo above should produce a video like this:

<p align="center">
  <img src="media/mesh_video.gif" width="90%" alt="Picasso reconstruction video preview">
</p>

If you see a reconstruction preview like this, your installation is working successfully.
