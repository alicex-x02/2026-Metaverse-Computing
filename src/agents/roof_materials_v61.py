"""Reference roof crops, real texture patches and one shared Luna decision."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from src.agents.functional_agent import LiveDecision, image_input
from src.agents.functional_tools import EditPolicy
from src.agents.openai_client import OpenAIClient, load_settings
from src.agents.roof_hierarchy_v61 import inherited_materials
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.budget import M18_PHASE, PILOT_CAMPAIGN, BudgetLedger
from src.experiments.registry import model_settings, read_yaml
from src.experiments.schemas import MethodConfig, StrictConfig
from src.geometry.editing_preview import montage
from src.minecraft.functional_blocks import full_support, registry

PROMPT = Path("prompts/semantic_agent/v6_1/roof_materials.md")
# Traced on the verified publisher RGB image only. These 2D samples never enter voxel grounding.
PHOTO_REGIONS = {
    "main_roof": [(235, 374), (430, 369), (430, 465), (194, 452)],
    "raised_roof": [(187, 163), (224, 262), (194, 309), (153, 252)],
}


class RoofDecision(StrictConfig):
    main_appearance: str
    spire_appearance: str
    shared_material: str
    main_override: str | None
    spire_override: str | None
    reason: str


def lab(rgb):
    normalized = np.asarray(rgb, dtype=float) / 255
    linear = np.where(normalized <= .04045, normalized/12.92, ((normalized+.055)/1.055)**2.4)
    xyz = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750],
                    [.0193339, .1191920, .9503041]]) @ linear
    color = xyz / [.95047, 1, 1.08883]
    f = np.where(color > (6/29)**3, np.cbrt(color), color/(3*(6/29)**2)+4/29)
    return np.array([116*f[1]-16, 500*(f[0]-f[1]), 200*(f[1]-f[2])])


def reference_patches(reference, folder, regions=None):
    patches = {}
    with Image.open(reference) as source:
        image = source.convert("RGB")
    for role, corners in (PHOTO_REGIONS if regions is None else regions).items():
        coords = [(round(x * image.width/750), round(y * image.height/750)) for x, y in corners]
        mask = Image.new("1", image.size)
        ImageDraw.Draw(mask).polygon(coords, fill=1)
        pixels = np.asarray(image)[np.asarray(mask)]
        lo, hi = np.quantile(pixels.mean(1), [.15, .85])
        kept = pixels[(pixels.mean(1) >= lo) & (pixels.mean(1) <= hi)]
        rgb = np.median(kept, axis=0)
        dest = folder / f"{role}_photo.png"
        preview = Image.new("RGB", image.size, "#e2e8f0")
        preview.paste(image, mask=mask)
        preview.crop(mask.getbbox()).save(dest)
        patches[role] = {"file": str(dest), "polygon_image_pixels": coords, "retained_samples": len(kept),
                         "median_rgb": rgb.tolist(), "lab": lab(rgb).round(3).tolist()}
    return patches


def prepare_evidence(source, opts, shared, regions=None):
    shared.mkdir(parents=True, exist_ok=True)
    patches = reference_patches(source.reference, shared, regions)
    atlas_path = Path(opts["atlas"])
    atlas = load_json(atlas_path)
    entries = {row["name"]: row for row in atlas["blocks"]}
    choices = {}
    image_path = atlas_path.with_suffix(".png")
    with Image.open(image_path) as source_image:
        image = source_image.convert("RGBA")
    step = image.width // (3 * atlas["atlasSize"])
    if step < 1 or image.height != image.width or image.width != step * 3 * atlas["atlasSize"]:
        raise ValueError("Texture atlas layout cannot be decoded.")
    for block in opts["roof_candidates"]:
        name = f"minecraft:{block}"
        entry = entries[name]
        texture = atlas["textures"][entry["faces"]["up"]]
        x, y = ((texture[key] * 3 + 1) * step for key in ("atlasColumn", "atlasRow"))
        patch = image.crop((x, y, x+step, y+step))
        rgb = np.asarray(patch.convert("RGB")).mean(axis=(0, 1))
        expected = np.array([texture["colour"][key] for key in "rgb"]) * 255
        if np.max(abs(rgb-expected)) > 12:
            raise ValueError(f"Atlas patch mismatches the recorded texture color for {name}.")
        dest = shared / f"{block}_texture.png"
        patch.resize((96, 96), Image.Resampling.NEAREST).save(dest)
        selectable = name in registry() and not registry()[name] and full_support(name) and entry["colour"]["a"] == 1
        choices[name] = {"file": str(dest), "rgb": rgb.round(2).tolist(), "selectable": selectable,
                         "delta_e_76": {key: round(float(np.linalg.norm(lab(rgb)-row["lab"])), 2)
                                          for key, row in patches.items()}}
    montage([(name.partition(":")[-1], Path(row["file"])) for name, row in choices.items()],
            shared / "texture_palette.png", 4, 158, 110)
    evidence = {"reference_regions": patches, "candidates": choices, "atlas_sha256": sha256_file(atlas_path),
                "atlas_image_sha256": sha256_file(image_path), "reference_sha256": sha256_file(source.reference)}
    write_json(shared / "material_candidate_analysis.json", evidence)
    return evidence


def material_choices(decision, historical, evidence):
    allowed = {key for key, row in evidence["candidates"].items() if row["selectable"]}
    chosen = {"main_roof": decision.main_override, "raised_roof": decision.spire_override}
    overrides = {role: block for role, block in chosen.items() if block is not None}
    if not {decision.shared_material, *overrides.values()} <= allowed:
        raise ValueError("The Luna decision referenced a non-editable roof material.")
    return inherited_materials(historical, decision.shared_material, overrides)


def live_materials(source, shared, evidence, historical):
    output = shared / "canonical_material_registry.json"
    if output.is_file():
        frozen = load_json(output)
        if frozen["reference_sha256"] != evidence["reference_sha256"]:
            raise ValueError("The archived roof decision belongs to a different publisher reference.")
        return frozen
    budget = BudgetLedger(Path("outputs/budget") / PILOT_CAMPAIGN)
    ledger = load_json(budget.path)
    summary = BudgetLedger.summary(ledger)
    if summary["unknown_or_in_progress_pairs"] or summary["working_remaining_usd"] <= 0:
        raise ValueError("M-18 requires settled historical usage and remaining working budget.")
    if any(row["phase"] == M18_PHASE for row in ledger["requests"]):
        raise ValueError("An M-18 material request is already recorded. Recover it from the archived response.")
    profile, issue = model_settings(Path.cwd(), MethodConfig(method="llm", mode="live"), source.opts["model_profile"])
    if issue or not profile or profile.model_id != "gpt-6-luna":
        raise ValueError("Roof selection requires the existing Luna alias.")
    api = OpenAIClient(load_settings()).client
    if str(api.base_url).rstrip("/") != "https://api.openai.com/v1" or api.models.retrieve(profile.model_id).id != profile.model_id:
        raise ValueError("The official API did not confirm Luna access.")
    write_json(shared / "starting_budget.json", summary)
    policy = EditPolicy.model_validate({**read_yaml(Path("configs/agents/v3/editing_policy.yml")),
                                       "max_output_tokens": 2000, "max_requests": 2})
    context = SimpleNamespace(model=profile.model_copy(update={"api_budget_usd": .10}), root=Path.cwd(),
                              live_opt_in=True, output_dir=shared, campaign_id=PILOT_CAMPAIGN, budget_phase=M18_PHASE)
    client = LiveDecision(context, policy, shared)
    payload = {"historical_materials": historical, "reference_samples": evidence["reference_regions"],
               "textures": evidence["candidates"],
               "selectable": [key for key, row in evidence["candidates"].items() if row["selectable"]]}
    prompt = PROMPT.read_text(encoding="utf-8") + "\n" + json.dumps(payload, ensure_ascii=False)
    photos = [source.reference, *(Path(entry["file"]) for entry in evidence["reference_regions"].values()),
              shared / "texture_palette.png"]
    decision = client.request("roof_material_inheritance", prompt, RoofDecision, tuple(image_input(path) for path in photos))
    choices = material_choices(decision, historical, evidence)
    frozen = {"model": profile.model_id, "reasoning": profile.reasoning_effort, "reference_sha256": evidence["reference_sha256"],
              "atlas_sha256": evidence["atlas_sha256"], "prompt_sha256": sha256_file(PROMPT),
              "decision": decision.model_dump(), "components": choices}
    write_json(shared / "api_summary.json", client.usage())
    write_json(output, frozen)
    return frozen
