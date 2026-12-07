"""Run real MobileSAM box/point inference on registered voxel renders on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from PIL import Image


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def segment(root: Path, prompts: Path, checkpoint: Path, revision: str, *, automatic: bool = False,
            prompt_source: str | None = None) -> None:
    import torch
    from mobile_sam import SamPredictor, sam_model_registry

    started = perf_counter()
    torch.set_num_threads(4)
    model = sam_model_registry["vit_t"]()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    predictor = SamPredictor(model.eval())
    views = json.loads((root / "views.json").read_text(encoding="utf-8"))
    output = root / "masks"
    output.mkdir(exist_ok=False)
    rows = []
    with torch.inference_mode():
        for view_id, labels in yaml.safe_load(prompts.read_text(encoding="utf-8")).items():
            view_start = perf_counter()
            files = views["views"][view_id]
            png = root / files["image"]
            pixels = np.array(Image.open(png).convert("RGB"))
            predictor.set_image(pixels)
            for label, entry in labels.items():
                start = perf_counter()
                points = np.asarray(entry["points"])
                masks, scores, _ = predictor.predict(
                    point_coords=points[:, :2], point_labels=points[:, 2],
                    box=np.asarray(entry["box"]), multimask_output=True,
                )
                choice = int(np.argmax(scores))
                mask = masks[choice]
                stem = output / f"{view_id}_{label}"
                binary = stem.with_suffix(".png")
                Image.fromarray(mask.astype(np.uint8) * 255).save(binary)
                alternatives = []
                if automatic:
                    for index, alternative in enumerate(masks):
                        artifact = stem.with_suffix(f".candidate_{index}.png")
                        Image.fromarray(alternative.astype(np.uint8) * 255).save(artifact)
                        alternatives.append({"path": str(artifact.relative_to(root)), "sha256": sha(artifact)})
                overlay = pixels.copy()
                overlay[mask] = 0.45 * pixels[mask] + 0.55 * np.array([235, 38, 117])
                overlay_file = stem.with_suffix(".overlay.png")
                Image.fromarray(overlay).save(overlay_file)
                rows.append({
                    "view": view_id, "label": label, "prompt": entry,
                    "image_sha256": sha(png), "visibility_sha256": sha(root / files["visible_voxels"]),
                    "camera_sha256": sha(root / files["camera"]),
                    "mask": str(binary.relative_to(root)), "mask_sha256": sha(binary),
                    "overlay": str(overlay_file.relative_to(root)), "sam_predicted_iou": float(scores[choice]),
                    "candidate_scores": scores.tolist(), "mask_pixels": int(mask.sum()),
                    "seconds": round(perf_counter() - start, 3),
                    **({"alternatives": alternatives} if automatic else {}),
                })
            print(f"{view_id}: {perf_counter() - view_start:.1f}s", flush=True)
    (root / "segmentation.json").write_text(json.dumps({
        "method": "MobileSAM ViT-T", "revision": revision, "source": "https://github.com/ChaoningZhang/MobileSAM",
        "checkpoint_sha256": sha(checkpoint), "device": "cpu", "torch": torch.__version__,
        "prompt_source": prompt_source or (
            "automatic_geometry" if automatic else "manual box and positive/negative clicks on registered voxel images"),
        "prompt_file_sha256": sha(prompts),
        "runtime_seconds": round(perf_counter() - started, 3), "masks": rows,
    }, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--automatic", action="store_true")
    parser.add_argument("--prompt-source")
    args = parser.parse_args()
    segment(args.views, args.prompts, args.checkpoint, args.revision, automatic=args.automatic,
            prompt_source=args.prompt_source)


if __name__ == "__main__":
    main()
