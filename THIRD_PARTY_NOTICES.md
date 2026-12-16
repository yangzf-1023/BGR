# Third-Party Notices

No model weights, datasets, or third-party model source trees are bundled in
this repository. The reproduction resolves them from the upstream projects
below.

## Model Code

| Model | Repository | Pinned commit | Checkpoint |
|---|---|---|---|
| VGGT | https://github.com/facebookresearch/vggt | `a288dd0f14786c93483e45524328726ab7b1b4ce` | `facebook/VGGT-1B` |
| VGGT-Omega | https://github.com/facebookresearch/vggt-omega | `39a0cb8af88554f15ddcb5354cd52bde588fa014` | `facebook/VGGT-Omega` (gated) |
| Pi3 / Pi3X | https://github.com/yyfz/Pi3 | `9fa3ddb3f8d53041f8b2738df404f62223bbaa7b` | `yyfz233/Pi3X@bb1deea4d7423de5b30691739cb451a3f57dc1d5` |
| Depth Anything 3 | https://github.com/ByteDance-Seed/Depth-Anything-3 | `e74fd796e96b7e781a5506fd8503b6bd7232513c` | `depth-anything/DA3-LARGE-1.1@0e109ae307c5982f319a67cf6f9f99ccdc0ec97c` |

Checkpoint and source licenses are governed by the respective upstream
projects. The upstream checkpoint manifest marks VGGT-1B, Pi3X, and
DA3-LARGE-1.1 weights as non-commercial; VGGT-Omega access is gated. Verify the
upstream terms before redistribution or commercial use.

## Datasets

- DTU MVS 2014: J. R. Jensen et al., "Large Scale Multi-view Stereopsis
  Evaluation", CVPR 2014. Official data from DTU Compute.
- 7-Scenes: J. Shotton et al., "Scene Coordinate Regression Forests for Camera
  Relocalization in RGB-D Images", CVPR 2013.
- Replica: J. Straub et al., "Replica: A Digital Replica of Indoor Spaces",
  arXiv 2019; NICE-SLAM RGB-D trajectories and meshes.

Dataset files remain subject to their original terms and are not included.
