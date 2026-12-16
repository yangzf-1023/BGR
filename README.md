<div align="center">

# Geometry beyond Learned Confidence: Bounded Geometry Refinement for Feed-Forward 3D Reconstruction

### AAAI 2027

Zhifan Yang<sup>#</sup>, Weiqi Zhang<sup>#</sup>, Junsheng Zhou, Yu-Shen Liu<sup>*</sup>

**School of Software, Tsinghua University**

<sup>#</sup> Equal contribution &nbsp;&nbsp; <sup>*</sup> Corresponding author

</div>

---

## Abstract

Feed-forward 3D reconstruction models predict dense points and per-point confidence scores for filtering. These models also predict cameras and depth across views, so cross-view geometric consistency can be computed for free. But geometry alone is not a reliable substitute for learned confidence. It works well when views overlap and baselines are wide, yet fails when they are not. Our key observation is that geometry still helps after accounting for what confidence already captures. Specifically, geometric consistency retains a partial correlation with point error even after conditioning on learned confidence. In other words, among points that confidence ranks similarly, geometry still distinguishes good from bad. We turn this observation into Bounded Geometry Refinement (BGR). BGR removes the component of geometry already explained by confidence, weights the remainder by its stability across views, and applies a bounded correction in rank space. When geometric evidence is weak or absent, it returns the original ranking untouched. Across diverse static and dynamic benchmarks, BGR improves average reliability ranking and selective-risk performance over each model's native confidence.

## Pipeline

<div align="center">
  <img src="assets/pipeline.png" width="90%"/>
</div>

*Figure 1. Static BGR pipeline.* A frozen feed-forward backbone processes unposed images $\{I_i\}_{i=1}^{N}$ in one forward pass; its prediction heads output cameras, dense depth or point maps, and per-point confidence $c_i$. Using only these outputs, BGR produces a refined score $S_i^{\mathrm{BGR}}$ for filtering the reconstructed 3D point cloud.

## Getting Started

### 1. Installation

**Clone and set up the BGR environment:**

```bash
git clone https://github.com/yangzf-1023/BGR
cd BGR
pip install -r requirements.txt
```

For GPU runs, install the PyTorch build matching your CUDA version before
installing the requirements.

**Set up the model repositories and checkpoints:**

Place the upstream model repositories under `third_party/` and download the
corresponding checkpoints to `checkpoints/`.

| Model | Upstream repository | Local code | Checkpoint |
|---|---|---|---|
| VGGT-Ω | [vggt-omega](https://github.com/facebookresearch/vggt-omega) | `third_party/vggt-omega` | `checkpoints/VGGT-Omega/vggt_omega_1b_512.pt` |
| Depth Anything 3 | [Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) | `third_party/Depth-Anything-3` | `checkpoints/DA3-LARGE-1.1` |
| Pi3X | [Pi3](https://github.com/yyfz/Pi3) | `third_party/Pi3` | `checkpoints/Pi3X` |
| VGGT | [vggt](https://github.com/facebookresearch/vggt) | `third_party/vggt` | `checkpoints/VGGT-1B/model.safetensors` |

Pinned commits and third-party licenses are listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

### 2. Data Preparation

Organize the datasets as follows:

```text
data/
├── raw/dtu/
│   ├── Rectified/scan24/ ...
│   └── SampleSet/MVS Data/Calibration/cal18/
├── eval/dtu/
│   ├── Points/stl/
│   └── ObsMask/
└── raw/external_generalization/
    ├── 7scenes/7Scenes/
    ├── replica/Replica/
    └── replica_gt/cull_replica_mesh/
```

Generate the deterministic 49-view manifests for 7-Scenes and Replica:

```bash
python -m bgr prepare-manifests --dataset all --root .
```

### 3. Evaluation

Run a single dataset/model/scene:

```bash
python -m bgr run-scene \
  --dataset 7-Scenes \
  --model da3 \
  --scene chess \
  --device cuda
```

Run the full static benchmark:

```bash
python -m bgr run-benchmark \
  --datasets DTU-15,7-Scenes,Replica \
  --models omega,da3,pi3x,vggt_d \
  --device cuda
```

If the model dependencies require separate environments, run
`--stages forward,geometry` in the model environment and
`--stages align,evaluate` in the evaluation environment. Existing artifacts are
reused automatically.

## Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{yang2027bgr,
  title     = {Geometry beyond Learned Confidence: Bounded Geometry Refinement for Feed-Forward 3D Reconstruction},
  author    = {Yang, Zhifan and Zhang, Weiqi and Zhou, Junsheng and Liu, Yu-Shen},
  booktitle = {AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## Acknowledgements

Our codebase builds upon [VGGT](https://github.com/facebookresearch/vggt),
[VGGT-Omega](https://github.com/facebookresearch/vggt-omega),
[Pi3](https://github.com/yyfz/Pi3), and
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3). We thank
the authors for their excellent work.
