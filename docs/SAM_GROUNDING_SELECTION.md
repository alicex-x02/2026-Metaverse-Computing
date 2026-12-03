# SAM selection

| Candidate | Applicability |
| --- | --- |
| Meta SAM 3 | Provides semantic segmentation with concept prompts. Its model weights require Hugging Face access and the published setup is GPU-oriented. We did not run it locally. [Official source](https://github.com/facebookresearch/sam3) |
| Segment Any 3D Gaussians (SAGA) | Learns a feature field for a specific Gaussian scene with rendered views and mask supervision. The extra training and registered inputs do not fit this pilot. [Project and code](https://jumpat.github.io/SAGA/) |
| SAM 3D Objects | Reconstructs a 3D object from one masked image. Its output does not establish instance membership in the existing Seem Kirke Gaussian cloud. [Official source](https://github.com/facebookresearch/sam-3d-objects) |
| MobileSAM ViT-T | Point and box prompting with public lightweight weights and verified CPU inference. A visible-pixel lookup allows it to constrain regions on the existing voxel conversion. The labels are manually prompted. [Official source and license](https://github.com/ChaoningZhang/MobileSAM) |

Selected MobileSAM ViT-T at commit `f706ad9c4eb7f219c00d9050e46328518ffb65d2`, Apache-2.0. The checkpoint is `weights/mobile_sam.pt`, 40,728,226 bytes, SHA-256 `6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f`. [Pinned source](https://github.com/ChaoningZhang/MobileSAM/tree/f706ad9c4eb7f219c00d9050e46328518ffb65d2)

The verified local system was an Intel Core i5-1240P with 16 logical CPUs and about 7.6 GiB of WSL RAM. Windows reported Intel Iris Xe. WSL had no NVIDIA runtime confirmed and no `nvidia-smi`. The Linux filesystem showed about 928 GiB free at inspection and the project volume about 323 GiB. School A5000 access remained unverified because there was no identifiable confirmed connection. The alternative ran on four CPU threads in an isolated Python 3.11 venv, with PyTorch 2.6.0+cpu, torchvision 0.21.0+cpu and timm 0.9.16. Six masks across three views took 4.821 seconds end to end. Peak RAM was not measured. No external compute, paid segmentation service or additional training was required.

The pilot has registered voxel projections. A registered Gaussian renderer with per-pixel splat visibility and the original scene's Gaussian-to-voxel mapping could support a future Gaussian-level lift. The publisher-rendered reference was used for visual comparison only.
