"""Plan and run offline experiments with a shared immutable initial cache."""

import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from pydantic import TypeAdapter

from src.agents.functional_tools import EditPolicy
from src.agents.grounding.sam_adapter import SamAdapter
from src.agents.methods import METHODS
from src.agents.openai_client import GenerationBudget, load_settings
from src.experiments.artifacts import (
    InitialPlan,
    ensure_initial,
    initial_plan,
    load_json,
    write_json,
)
from src.experiments.budget import (
    ASTRA,
    LIMITS,
    M13_PHASES,
    M16_PHASES,
    M21_PHASE,
    M22_PHASE,
    M22_RECOVERY,
    MODELS,
    PILOT_CAMPAIGN,
    TOTAL,
    V2_LIMITS,
    V3_LIMITS,
    V4_PHASES,
    V5_PHASES,
    BudgetLedger,
)
from src.experiments.evaluator import (
    FUTURE_METRICS,
    check_geometry,
    common_validation,
    evaluate,
)
from src.experiments.registry import ROOT, model_settings, read_yaml, scene_settings
from src.experiments.schemas import (
    MethodConfig,
    MethodContext,
    ModelProfile,
    Scene,
    Slug,
)
from src.geometry.gaussian_voxelization import sha256_file
from src.minecraft.block_data import BlockData
from src.minecraft.functional_blocks import registry as functional_registry

SLUG = TypeAdapter(Slug)


@dataclass
class RunPlan:
    root: Path
    scene: Scene
    config_path: Path
    config: MethodConfig
    model_request: str | None
    model: ModelProfile | None
    resolution: int
    backend: str
    seed: int | None
    initial: InitialPlan | None
    legacy: dict
    references: tuple[Path, ...]
    cameras: Path | None
    status: str
    requirements: list[str]
    live_opt_in: bool = False
    campaign_id: str = "kirke-live-pilot-v1"
    budget_phase: str = "comparison"

    @property
    def fingerprint(self) -> str | None:
        return self.initial.fingerprint if self.initial else None

    def describe(self) -> dict:
        agent_config = self.root / self.config.agent_config
        best_config = self.root / self.config.best_model
        return {
            "scene_id": self.scene.scene_id, "scene": self.scene.model_dump(mode="json"),
            "method": self.config.method, "mode": self.config.mode, "experiment_config_path": str(self.config_path),
            "experiment_config": self.config.model_dump(mode="json"),
            "model_request": self.model_request, "model_profile": self.model.model_dump(mode="json") if self.model else None,
            "resolved_model_id": self.model.model_id if self.model and self.config.mode == "live" else None,
            "actual_model_id": None, "live_opt_in": self.live_opt_in,
            "campaign_id": self.campaign_id, "budget_phase": self.budget_phase,
            "agent_version": self.config.agent_version if self.config.method != "baseline" else None,
            **self.provenance(),
            "cost_preflight": self.cost_preflight(),
            "best_model_record": read_yaml(best_config) if self.model_request == "best" and best_config.is_file() else None,
            "agent_config_sha256": sha256_file(agent_config) if self.config.method != "baseline" and agent_config.is_file() else None,
            "resolution": self.resolution, "requested_backend": self.backend,
            "backend": self.initial.spec["backend"] if self.initial else None,
            "seed": self.seed, "seed_applied": False,
            "reference_images": [{"path": str(path), "exists": path.is_file(),
                                  "sha256": sha256_file(path) if path.is_file() else None} for path in self.references],
            "camera_metadata": {"path": str(self.cameras), "exists": self.cameras.is_file(),
                                "sha256": sha256_file(self.cameras) if self.cameras.is_file() else None} if self.cameras else None,
            "input_fingerprint": self.fingerprint, "initial_identity": self.initial.spec if self.initial else None,
            "status": self.status, "requirements": self.requirements,
        }

    def provenance(self) -> dict:
        if self.config.agent_version == "v1" or not self.config.semantic_agent:
            return {}
        path = self.root / self.config.semantic_agent
        if not path.is_file():
            return {}
        opts = read_yaml(path)
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True, check=False)
        sam = self.root / self.config.sam_manifest if self.config.sam_manifest else None
        ledger = self.root / "outputs/budget" / self.campaign_id / "budget_ledger.json"
        sam_info = load_json(sam.parent / "segmentation.json") if sam and sam.is_file() and (sam.parent / "segmentation.json").is_file() else {}
        return {"git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
                "agent_code_sha256": {str(p.relative_to(self.root)): sha256_file(p) for p in
                                      sorted((self.root / "src/agents").rglob("*.py"))},
                "prompt_hashes": {p.name: sha256_file(p) for p in sorted((self.root / opts["prompts"]).glob("*.md"))},
                "policy_sha256": sha256_file(self.root / opts["policy"]),
                "component_policy_sha256": sha256_file(self.root / opts["component_policy"])
                if self.config.agent_version == "v3" else None,
                "tool_registry_sha256": sha256_file(self.root / opts["tools"]),
                "grounding_config_sha256": sha256_file(self.config_path),
                "sam_manifest_sha256": sha256_file(sam) if sam and sam.is_file() else None,
                "sam_checkpoint_sha256": sam_info.get("checkpoint_sha256"),
                "sam_model_revision": sam_info.get("revision"),
                "campaign_budget_snapshot": BudgetLedger.summary(load_json(ledger)) if ledger.is_file() else None,
                "grounding_provider": "geometry+automatic_voxel_sam" if self.config.grounding else "geometry"}

    def cost_preflight(self) -> dict | None:
        if (self.config.mode != "live" or not self.config.semantic_agent or not self.model
                or self.model.model_id not in MODELS):
            return None
        path = self.root / self.config.semantic_agent
        if not path.is_file() or not (self.root / "configs/openai.yml").is_file():
            return None
        prices = load_settings(self.root).prices
        if self.model.model_id not in prices:
            return None
        policy = EditPolicy.model_validate(read_yaml(self.root / read_yaml(path)["policy"]))
        tokens = (self.model.max_output_tokens if self.config.agent_version in {"v4", "v5"} else
                  min(policy.max_output_tokens, self.model.max_output_tokens))
        bound = GenerationBudget(policy.max_input_tokens, self.model.api_budget_usd).estimate(
            prices[self.model.model_id], policy.max_input_tokens, tokens,
        )
        pairs = (4 * (self.config.max_iterations or 5) if self.config.agent_version == "v5" else
                 min(policy.max_requests // 2, 5) if self.config.agent_version == "v4" else
                 min(policy.max_requests // 2, 3 + min(policy.max_feedback_iterations, self.model.max_iterations)))
        ledger = self.root / "outputs/budget" / self.campaign_id / "budget_ledger.json"
        cap = BudgetLedger.summary(load_json(ledger))["working_ceiling_usd"] if ledger.is_file() else TOTAL
        return {"max_input_tokens_per_generation": policy.max_input_tokens, "max_output_tokens_per_generation": tokens,
                "max_http_requests_in_current_flow": 2 * pairs, "reservation_per_pair_usd": bound,
                "raw_maximum_for_current_flow_usd": round(pairs * bound, 8),
                "run_cap_usd": self.model.api_budget_usd, "phase_cap_usd": LIMITS[self.budget_phase],
                "campaign_target_cap_usd": cap}


def plan_run(scene_id: str, method: str, resolution: int, backend: str, *,
             model: str | None = None, config_path: Path | None = None, input_dir: Path | None = None,
             seed: int | None = None, root: Path = ROOT, live_opt_in: bool = False,
             campaign_id: str = "kirke-live-pilot-v1", budget_phase: str = "comparison",
             focus_run: Path | None = None, max_iterations: int | None = None, early_stopping: bool | None = None,
             resume_checkpoint: Path | None = None) -> RunPlan:
    SLUG.validate_python(scene_id)
    SLUG.validate_python(campaign_id)
    if budget_phase not in LIMITS:
        raise ValueError("Unknown campaign budget phase.")
    if method not in METHODS or resolution not in {32, 64, 128} or backend not in {"cpu", "auto", "gpu"}:
        raise ValueError("Unsupported method, resolution or backend.")
    path = (root / (config_path or Path("configs/experiments") / f"{method}.yml")).resolve()
    config = MethodConfig.model_validate(read_yaml(path))
    if any(item is not None for item in (max_iterations, early_stopping, resume_checkpoint)):
        if config.agent_version != "v5":
            raise ValueError("Iteration and checkpoint options require V5.")
        config = MethodConfig.model_validate({**config.model_dump(), **{
            key: value for key, value in {"max_iterations": max_iterations, "early_stopping": early_stopping,
                                          "resume_checkpoint": resume_checkpoint}.items() if value is not None}})
    if focus_run is not None:
        if config.agent_version != "v4":
            raise ValueError("Only V4 supports a targeted localization follow-up.")
        config = config.model_copy(update={"focus_run": (root / focus_run).resolve()})
    if config.sam_manifest and "{scene}" in str(config.sam_manifest):
        config = config.model_copy(update={"sam_manifest": Path(str(config.sam_manifest).replace("{scene}", scene_id))})
    if budget_phase == "comparison" and config.live_budget_phase:
        budget_phase = config.live_budget_phase
    if config.agent_version == "v2" and config.mode == "live":
        if budget_phase == "comparison":
            budget_phase = "v2_sam" if method == "llm_sam" else "v2_comparison"
        if (budget_phase not in V2_LIMITS.keys() | {M22_PHASE, M22_RECOVERY} or campaign_id != PILOT_CAMPAIGN
                or not (root / "outputs/budget" / campaign_id / "budget_ledger.json").is_file()):
            raise ValueError("V2 live runs must use a V2 phase in the original persistent campaign.")
    elif config.agent_version == "v3" and config.mode == "live":
        if budget_phase == "comparison":
            budget_phase = "v3_comparison"
        if (budget_phase not in V3_LIMITS | M13_PHASES or campaign_id != PILOT_CAMPAIGN
                or not (root / "outputs/budget" / campaign_id / "budget_ledger.json").is_file()):
            raise ValueError("V3 live runs require a V3 phase in the original cumulative campaign.")
    elif config.agent_version == "v5":
        if (scene_id != "demo-building" and budget_phase != M22_PHASE) or resolution not in {64, 128} or input_dir is not None:
            raise ValueError("V5 is scoped to the archived Seem Kirke inputs.")
        if config.mode == "live" and (budget_phase not in V5_PHASES.keys() | M16_PHASES.keys() | {M21_PHASE, M22_PHASE} or campaign_id != PILOT_CAMPAIGN
                                    or not (root / "outputs/budget" / campaign_id / "budget_ledger.json").is_file()):
            raise ValueError("V5 paid runs require the existing cumulative ledger and a V5 phase.")
        if config.mode == "live" and config.max_iterations == 10 and (not config.resume_checkpoint or
                budget_phase not in {"v5_extension", "v5_terra"}):
            raise ValueError("Paid extension to ten requires the original trajectory checkpoint and authorized extension phase.")
    elif config.agent_version == "v4":
        if (scene_id != "demo-building" and budget_phase != M22_PHASE) or resolution not in {64, 128} or input_dir is not None:
            raise ValueError("The V4 experiment is scoped to the archived Seem Kirke 64/128 inputs.")
        if (config.mode == "live" and (budget_phase not in V4_PHASES.keys() | {M22_PHASE} or campaign_id != PILOT_CAMPAIGN
                or not (root / "outputs/budget" / campaign_id / "budget_ledger.json").is_file())):
            raise ValueError("V4 paid execution requires the original cumulative ledger and a V4 phase.")
    elif budget_phase in (V2_LIMITS | V3_LIMITS | M13_PHASES | V4_PHASES | V5_PHASES | M16_PHASES):
        raise ValueError("V2 phases are reserved for live V2 methods.")
    if config.method != method or ((method == "baseline") != (config.mode == "baseline")):
        raise ValueError("The configuration method or mode does not match --method.")
    if (method == "llm_sam") != (config.grounding == "sam"):
        raise ValueError("Only llm_sam uses the SAM grounding configuration.")
    scene, legacy = scene_settings(root, config, scene_id, input_dir)
    request = model or config.model or {"llm": "gpt_a", "llm_sam": "best"}.get(method)
    if request is not None:
        SLUG.validate_python(request)
    if method == "baseline" and request is not None:
        raise ValueError("Baseline does not accept a model profile.")
    profile, issue = model_settings(root, config, request)
    if budget_phase == M21_PHASE:
        study = read_yaml(root / "configs/m21_resolution_study.yml")
        gate_path = root / "outputs/reports/m21-resolution-study/geometry_diagnostics/quality_gate.json"
        archive = root / "outputs/gaussian_conversion/demo-building/resolution_128/block_data.npz"
        gate = load_json(gate_path) if gate_path.is_file() else {}
        if (config.agent_version != "v5" or method != "llm" or config.mode != "live" or resolution != 128
                or backend != "cpu" or not profile or profile.model_id != "gpt-6-luna"
                or scene_id != study["scene"] or request != study["grounding"]["model_profile"]
                or study["grounding"]["mode"] != "boxes"
                or not gate.get("ready") or gate.get("r128_block_sha256") != sha256_file(archive)):
            raise ValueError("M-21 requires the verified R128 CPU gate, V5 Boxes groundwork and Luna.")
    if budget_phase in M16_PHASES or config.shared_perception or (profile and profile.model_id == ASTRA):
        expected_phase = {"llm": "m16_boxes", "llm_sam": "m16_sam"}.get(method)
        if (config.agent_version != "v5" or config.mode != "live" or budget_phase != expected_phase
                or not config.shared_perception or not profile or profile.model_id != ASTRA
                or profile.reasoning_effort != "medium" or resolution != 64 or backend != "cpu"
                or (config.max_iterations or 5) > 5 or not config.early_stopping):
            raise ValueError("M-16 requires paired 64-block CPU Astra V5 with shared Astra perception and early stopping.")
    if config.agent_version in {"v4", "v5"} and profile and config.semantic_agent and (root / config.semantic_agent).is_file():
        ceiling = (study["grounding"]["output_token_ceiling"] if budget_phase == M21_PHASE
                   else read_yaml(root / config.semantic_agent)["output_token_ceiling"])
        if budget_phase == M22_PHASE and config.agent_version == 'v5':
            ceiling = 5600
        profile = profile.model_copy(update={"max_output_tokens": ceiling})
    missing = [issue] if issue else []
    initial = None
    if scene.status == "pending_input":
        missing.append(f"Missing Gaussian PLY: {scene.input_ply}")
    elif resolution not in scene.supported_resolutions:
        missing.append(f"Resolution {resolution} is not configured for {scene_id}.")
    elif backend == "gpu":
        missing.append("GPU backend is disabled in this offline experiment framework.")
    else:
        try:
            initial = initial_plan(root, scene, config.gaussian_config, resolution)
        except (KeyError, OSError, TypeError, ValueError) as error:
            missing.append(str(error))
    if method != "baseline" and not (root / config.agent_config).is_file():
        missing.append(f"Missing Agent configuration: {root / config.agent_config}")
    if config.semantic_agent and not (root / config.semantic_agent).is_file():
        missing.append(f"Missing functional Agent configuration: {root / config.semantic_agent}")
    if budget_phase in M13_PHASES:
        gate_path = root / "outputs/reports/m13-generalization" / scene_id / "quality_gate.json"
        gate = load_json(gate_path) if gate_path.is_file() else {}
        if (not initial or gate.get("status") not in {"ready", "ready_with_limitations"}
                or gate.get("input_fingerprint") != initial.fingerprint
                or not any((root / ref).is_file() for ref in scene.reference_images)):
            missing.append("M-13 requires a passed offline quality gate for this exact input and a local reference.")
    if budget_phase in {M22_PHASE, M22_RECOVERY}:
        report = root / "outputs/reports/m22-generalization"
        verified = load_json(report / "scene_manifest.json").get(scene_id, {})
        matrix = load_json(report / "experiment_matrix.json")
        expected_status = "failed" if budget_phase == M22_RECOVERY else "pending"
        if (budget_phase == M22_RECOVERY and (scene_id, config.agent_version) != ("house-low-density", "v2")
                or not initial or verified.get("input_fingerprint") != initial.fingerprint or campaign_id != PILOT_CAMPAIGN
                or verified.get("geometry_gate", {}).get("status") not in {"ready", "ready_with_limitations"}
                or resolution != 64 or backend != "cpu" or method != "llm" or config.mode != "live"
                or not profile or profile.model_id != "gpt-6-luna" or input_dir is not None or config.focus_run
                or not any(r["scene"] == scene_id and r["method"] == config.agent_version and r["status"] == expected_status
                           for r in matrix)):
            raise ValueError("M-22 requires an eligible Luna Boxes condition and an audited immutable R64 input.")
        if budget_phase == M22_RECOVERY:
            profile = profile.model_copy(update={"max_output_tokens": 5600, "api_budget_usd": .05})
    sam_path = root / config.sam_manifest if config.sam_manifest else None
    sam_ready = method == "llm_sam" and (config.agent_version in {"v4", "v5"} or sam_path is not None and sam_path.is_file())
    if (method == "llm" or sam_ready) and config.mode == "live":
        if not profile or profile.availability_status != "verified" or not profile.model_id:
            missing.append("The requested profile has no verified API model ID.")
        elif live_opt_in:
            settings = load_settings(root)
            if settings.api_key is None or profile.model_id not in settings.prices:
                missing.append("Live execution requires an API key and an explicitly priced model.")
            if profile.model_id not in MODELS:
                missing.append("The model is outside the approved pilot model list.")
            if (config.agent_version in {"v4", "v5"} and budget_phase not in M16_PHASES
                    and profile.model_id not in {"gpt-6-luna", "gpt-6.1-terra"}):
                missing.append("This campaign supports Luna and Terra only.")
            if profile.provider != "openai" or not {"image_input", "structured_outputs"} <= set(profile.supported_features):
                missing.append("Live execution requires an OpenAI profile with declared multimodal Structured Outputs support.")
        if not (config.semantic_agent and live_opt_in):
            missing.append("Live LLM execution requires a functional Agent configuration and --live opt-in.")
    status = "blocked" if missing else "ready"
    if method == "llm_sam" and not sam_ready:
        if not missing:
            status = "not_implemented"
        missing.append("Registered MobileSAM artifacts are missing. Run CPU inference and mask lifting first.")
    references = tuple((root / path).resolve() for path in scene.reference_images)
    cameras = (root / scene.cameras).resolve() if scene.cameras else None
    return RunPlan(root, scene, path, config, request, profile, resolution, backend, seed, initial,
                   legacy, references, cameras, status, missing, live_opt_in, campaign_id, budget_phase)


def _run_id(run_name: str | None) -> str:
    prefix = f"{SLUG.validate_python(run_name)[:24]}-" if run_name else ""
    return prefix + datetime.now(UTC).strftime("%y%m%dT%H%M%SZ-") + uuid4().hex[:12]


def _finalize_blocked(path: Path, config: dict, status: str, issues: list[str], manifest: dict | None = None) -> dict:
    status_info = {"status": status, "requirements": issues}
    write_json(path / "status.json", status_info)
    write_json(path / "input_manifest.json", manifest if manifest is not None else {
        "input_fingerprint": config["input_fingerprint"], "identity": config["initial_identity"],
        "input_ply": config["scene"]["input_ply"], "initial_block_data_sha256": None,
        "coordinate_transform": None,
    })
    usage_file = path / "failed_model_usage.json"
    write_json(path / "metrics.json", {**FUTURE_METRICS, "method_status": status,
                                       "model_usage": load_json(usage_file) if usage_file.is_file() else None,
                                       "runtime_seconds": None, "quality": None})
    write_json(path / "validation_report.json", {"valid": None, "minecraft_in_game": "not_tested"})
    (path / "error_log.txt").write_text("\n".join(issues) + "\n", encoding="utf-8")
    return {**status_info, "run_dir": str(path)}


def run_once(plan: RunPlan, output: Path, *, run_name: str | None = None, requested_repeats: int = 1) -> dict:
    run_id = _run_id(run_name)
    profile_path = plan.model_request or "no_model"
    directory = (output / plan.scene.scene_id / (plan.fingerprint or "unresolved") / f"resolution_{plan.resolution}"
                 / plan.config.method / profile_path / run_id)
    directory.mkdir(parents=True, exist_ok=False)
    config = {**plan.describe(), "run_id": run_id, "run_name": run_name, "requested_repeats": requested_repeats,
              "reference_images_consumed": False}
    write_json(directory / "run_config.json", config)
    if plan.status != "ready":
        return _finalize_blocked(directory, config, plan.status, plan.requirements)
    write_json(directory / "status.json", {"status": "running"})
    manifest = None
    try:
        start = perf_counter()
        cached_m22 = plan.budget_phase in {M22_PHASE, M22_RECOVERY}
        cache_output = plan.root / "outputs/experiments" if cached_m22 else output
        if cached_m22 and not (cache_output/"_initial"/plan.fingerprint).is_dir():
            raise ValueError("M-22 requires the original cached Baseline.")
        cache_dir, manifest, reuse = ensure_initial(plan.root, cache_output, plan.initial, plan.legacy)
        initial_seconds = round(perf_counter() - start, 6)
        # Source location and scene metadata belong to this run, even if another scene warmed the cache.
        manifest = {**manifest, "input_ply": str(plan.scene.input_ply), "cache_usage": reuse,
                    "cache_dir": str(cache_dir), "scene_id": plan.scene.scene_id}
        write_json(directory / "input_manifest.json", manifest)
        method = METHODS[plan.config.method]()
        scratch_root = output / "_work"
        scratch_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=scratch_root) as scratch:
            work = Path(scratch) / "input"
            work.mkdir()
            for name in ("block_data.npz", "building.schem", "provenance.json"):
                shutil.copyfile(cache_dir / name, work / name)
            context = MethodContext(
                root=plan.root, scene=plan.scene, initial=BlockData.load_npz(work / "block_data.npz"),
                working_input=work, input_ply=plan.scene.input_ply,
                coordinate_transform=manifest["coordinate_transform"],
                reference_images=plan.references, camera_metadata=plan.cameras, config=plan.config,
                model=plan.model,
                grounding_provider=SamAdapter(plan.root / plan.config.sam_manifest,
                                              require_automatic=plan.config.agent_version != "v1")
                if plan.config.sam_manifest else None,
                seed=plan.seed, output_dir=directory, palette=plan.initial.colors,
                live_opt_in=plan.live_opt_in,
                campaign_id=plan.campaign_id, budget_phase=plan.budget_phase,
                voxel_correspondence=Path(manifest["origin"].get("path", cache_dir)) / "voxel_data.npz",
            )
            start = perf_counter()
            method.prepare(context)
            result = method.run(context)
            result.runtime_seconds = round(perf_counter() - start, 6)
            if result.status != "completed":
                return _finalize_blocked(directory, config, result.status, [result.error or result.status], manifest)
            # Export into the private directory first so a failed validation publishes no final build.
            draft = Path(scratch) / "result"
            draft.mkdir()
            if result.final is None:
                raise ValueError("Completed method returned no BlockData.")
            check_geometry(result.final)
            method.export(result, context, draft)
            allowed = (set(context.palette) if plan.config.method == "baseline"
                       else set(read_yaml(plan.root / plan.config.agent_config)["palette"]))
            if plan.config.semantic_agent and plan.config.method != "baseline":
                allowed |= set(functional_registry())
            validation = common_validation(result.final, draft, allowed, known_initial=context.initial)
            if not validation["valid"]:
                raise ValueError(f"Method output failed validation: {validation}")
            validation.update(result.validation)
            agent_validation = validation.get("agent")
            if isinstance(agent_validation, dict) and agent_validation.get("valid") is False:
                raise ValueError("The existing agent rejected its edited result.")
            initial = BlockData.load_npz(cache_dir / "block_data.npz")
            metrics = evaluate(initial, result.final)
            if isinstance(agent_validation, dict) and "exterior_preservation_proxy" in agent_validation:
                metrics["exterior_preservation"] = agent_validation["exterior_preservation_proxy"]
                metrics["interior_reachability"] = agent_validation["navigation"]["external_to_interior_reachable"]
                metrics["functional_blocks"] = agent_validation["functional_blocks"]
                metrics["interior_hollowing"] = agent_validation["interior"]
            metrics.update(method_status=result.status, runtime_seconds=result.runtime_seconds,
                           initial_preparation_seconds=initial_seconds, model_usage=result.model_usage,
                           schematic_validated=validation["schematic_roundtrip"],
                           initial_block_data_sha256=manifest["initial_block_data_sha256"],
                           final_block_data_sha256=sha256_file(draft / "block_data.npz"),
                           output_file_size_bytes=sum(item.stat().st_size for item in draft.rglob("*") if item.is_file()))
            if result.actions is not None:
                write_json(draft / "executed_actions.json", result.actions)
            write_json(draft / "validation_report.json", validation)
            write_json(draft / "metrics.json", metrics)
            for item in draft.iterdir():
                item.rename(directory / item.name)
            if result.model_usage and result.model_usage.get("generation_requests"):
                config["actual_model_id"] = result.model_usage["model_id"]
                config["reference_images_consumed"] = any(path.is_file() for path in plan.references)
                write_json(directory / "run_config.json", config)
        write_json(directory / "status.json", {"status": result.status, "requirements": []})
        return {"status": result.status, "run_dir": str(directory), "initial_reuse": reuse}
    except NotImplementedError as error:
        return _finalize_blocked(directory, config, "not_implemented", [str(error)], manifest)
    except Exception as error:  # noqa: BLE001 - Record failures at the method boundary so the matrix can continue.
        return _finalize_blocked(directory, config, "failed", [f"{type(error).__name__}: {error}"], manifest)


def execute_plan(plan: RunPlan, output: Path, *, repeats: int = 1, run_name: str | None = None) -> list[dict]:
    if repeats < 1:
        raise ValueError("Repeat count must be positive.")
    count = 1 if plan.config.method == "baseline" or plan.status != "ready" else repeats
    return [run_once(plan, output, run_name=run_name, requested_repeats=repeats) for _ in range(count)]
