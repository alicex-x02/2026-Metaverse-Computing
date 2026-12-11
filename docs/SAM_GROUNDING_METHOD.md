# SAM-assisted voxel-view grounding

The CPU conversion of the existing Gaussian PLY supplies the initial BlockData. `prepare_sam_views` renders six orthographic voxel views. Each includes its projection basis, camera direction, affine pixel origin and scale, resolution, coordinates and world offset. A companion raster encodes the frontmost rendered block face as a local voxel ID. Zero denotes background. The renderer is an offline block preview. The published Seem Kirke render is a separate reference without a known camera.

MobileSAM ran on front, back and isometric renders using the point and box prompts in [seem_kirke_pilot.yml](../configs/sam/seem_kirke_pilot.yml). Prompts picked the long nave wall and roof. Narrow openings, tower subdivisions and the stair shape were excluded because the voxel views did not provide a reliable prompt for them in this pilot. The masks, overlays, candidate scores, chosen predicted IoU, runtime, projection checksums and prompt coordinates are in the grounding folder. The predicted mask IoU was 0.927–0.976 and is the network's own mask score.

| Mask | Front pixels | Back pixels | Isometric pixels | Retained voxels |
| --- | ---: | ---: | ---: | ---: |
| Wall | 37,681 | 38,297 | 21,113 | 316 |
| Roof | 44,928 | 38,882 | 24,181 | 432 |

A voxel votes positive in one view when at least 55% of its visible pixels lie in that mask. The lift retains a voxel only with positive votes from at least two distinct views and at least 60% of its prompted visible views. It excludes all 95 voxel IDs with overlapping semantic assignments. Only visible occupied blocks can vote. The fused regions show stronger support on the front and in the oblique view, leaving much of the back façade unlabeled. The result stores exact local coordinates, bounding boxes, supporting views, inference mask hashes and the immutable initial NPZ hash. There is no verified Gaussian-to-voxel instance correspondence or independent ground-truth mask IoU.

Method 03 validates the PLY, BlockData identity, transform, artifact hashes, multi-view count and occupied cells before constructing its API client. The SAM wall and roof enter the same planner as additional region candidates. They still require evidence from the publisher's image before editing. Luna inspected the SAM roof and linked the SAM wall to the reference at confidence 0.59. The edit threshold was 0.75. Luna described the roof correspondence as tentative at 0.62 and returned “nave roof,” which the exact-label validator left unresolved. No mutation was requested.

## Reproduce the grounding

Use the standard project environment for projection and lifting. Create a separate Python 3.11 venv for upstream MobileSAM inference.

```bash
rev=f706ad9c4eb7f219c00d9050e46328518ffb65d2
sam_root="$HOME/.cache/reality2craft-sam"
sam_env="$HOME/.venvs/reality2craft-sam"
mkdir -p "$sam_root"
curl -fL "https://codeload.github.com/ChaoningZhang/MobileSAM/tar.gz/$rev" -o "$sam_root/mobile-sam-$rev.tar.gz"
tar -xzf "$sam_root/mobile-sam-$rev.tar.gz" -C "$sam_root"
sam_code="$sam_root/MobileSAM-$rev"
python -m venv "$sam_env"
"$sam_env/bin/pip" install 'torch==2.6.0+cpu' 'torchvision==0.21.0+cpu' --index-url https://download.pytorch.org/whl/cpu
"$sam_env/bin/pip" install 'timm==0.9.16' pillow numpy pyyaml
checkpoint="$sam_code/weights/mobile_sam.pt"
printf '%s  %s\n' 6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f "$checkpoint" | sha256sum -c -
source_dir=outputs/gaussian_conversion/demo-building/resolution_64
grounding=outputs/grounding/demo-building/pilot-v1
python -m scripts.prepare_sam_views --source "$source_dir" --output "$grounding"
PYTHONPATH="$sam_code" "$sam_env/bin/python" -m scripts.run_sam_segmentation --views "$grounding" \
  --prompts configs/sam/seem_kirke_pilot.yml --checkpoint "$checkpoint" --revision "$rev"
python -m scripts.lift_sam_masks --views "$grounding" --source "$source_dir"
```

Use a fresh output directory to repeat the grounding and point `sam_manifest` in a dedicated Method config at the new manifest. The default pilot bundle is `outputs/grounding/demo-building/pilot-v1/`. Both segmentation and lifting preserve existing output folders.

## GitHub image archive

![back roof.overlay](results/media/grounding/demo-building/v1/unrecorded/multiple-or-unrecorded/grounding/3fdc7c6c7096/back_roof.overlay.png)

[All archived images for this experiment](results/galleries/grounding/README.md) · [Source credits](results/CREDITS.md)
