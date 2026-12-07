"""Immutable checkpoints, task retrieval and stopping rules for V5."""

from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp

from src.experiments.artifacts import load_json, object_hash, sha256_file, write_json
from src.minecraft.block_data import BlockData, read_schematic, write_schematic

DONE = {"completed", "already_appropriate", "not_applicable"}
OPENINGS = {"door", "window"}


def initialize(entries):
    return {
        "semantic": entries,
        "tasks": {key: {"status": "pending", "views": [], "target": None, "attempts": 0, "history": []}
                  for key, entry in entries.items() if entry["presence"] == "present"},
        "spatial": {}, "actions": [], "failures": [], "evaluation": [], "states": [], "no_progress": 0,
    }


def select(memory, limit=4, max_attempts=2):
    choices = []
    for key, task in memory["tasks"].items():
        entry = memory["semantic"][key]
        role, category = entry["structural_role"], entry["semantic_type"]
        if (task["status"] in DONE or task["attempts"] >= max_attempts
                or not (role.endswith(("wall", "roof")) or category in OPENINGS)):
            continue
        importance = 3 if role.startswith("main") else 2 if role.startswith("raised") else 1
        choices.append((task["attempts"], -importance, key))
    # Two names may denote the same structural surface. Keep the strongest deterministic representative.
    selected, roles = [], set()
    for _, _, key in sorted(choices):
        role = memory["semantic"][key]["structural_role"]
        if role not in roles or role == "opening":
            selected.append(key)
        if role != "opening":
            roles.add(role)
        if len(selected) == limit:
            break
    return selected


def retrieve(memory, keys):
    return {key: {"component": memory["semantic"][key], "task": {
        k: v for k, v in memory["tasks"][key].items() if k != "history"},
        "prior_outcomes": memory["tasks"][key]["history"][-3:],
        "failures": [row for row in memory["failures"] if row["instance_id"] == key][-3:],
        "previous_evidence": [{k: v for k, v in item.items() if k not in {"geometry", "sam", "opening"}}
                              for item in memory["spatial"].get(key, [])[-2:]],
    } for key in keys}


def content_hash(blocks):
    return object_hash(sorted((list(p), block) for p, block in blocks.items()))


def stop_reason(memory, number, ceiling, *, early, budget=False):
    if budget:
        return "budget_exhausted"
    if number >= ceiling:
        return "iteration_ceiling"
    if early and memory["no_progress"] >= 2:
        return "two_rounds_without_quality_or_new_grounding"
    if not select(memory):
        return "no_remaining_feasible_tasks"
    return None


def matches_schematic(data, path):
    return data.to_mock_world().blocks == read_schematic(path).to_mock_world().blocks


def commit_checkpoint(stage, final, data, memory, manifest, *, source=None):
    if final.exists():
        raise FileExistsError(f"Immutable checkpoint already exists: {final}")
    target = stage / "block_data.npz"
    if source:
        copyfile(source, target)
    else:
        data.save_npz(target)
    schematic = stage / "building.schem"
    write_schematic(data, schematic)
    if not matches_schematic(data, schematic):
        raise ValueError("Checkpoint schematic differs from its BlockData.")
    write_json(stage / "agent_memory.json", memory)
    write_json(stage / "checkpoint.json", {**manifest, "output_sha256": sha256_file(target),
                                          "schematic_sha256": sha256_file(schematic),
                                          "memory_sha256": sha256_file(stage / "agent_memory.json")})
    stage.rename(final)
    return load_json(final / "checkpoint.json")


def checkpoint_stage(output, number):
    return output / f"iteration_{number:03}", output.joinpath(mkdtemp(prefix=f".iteration_{number:03}-", dir=output))


def restore(path, identity):
    manifest = load_json(path / "checkpoint.json")
    if manifest["identity"] != identity or manifest["status"] not in {"initial", "accepted", "no_edit", "rolled_back"}:
        raise ValueError("Incompatible or uncommitted V5 checkpoint.")
    state = path / "block_data.npz"
    memory = path / "agent_memory.json"
    if (sha256_file(state) != manifest["output_sha256"] or sha256_file(memory) != manifest["memory_sha256"]
            or sha256_file(path / "building.schem") != manifest["schematic_sha256"]):
        raise ValueError("Checkpoint state, memory, or schematic hash mismatch.")
    data = BlockData.load_npz(state)
    if not matches_schematic(data, path / "building.schem"):
        raise ValueError("Stored checkpoint NPZ and schematic disagree.")
    return data, load_json(memory), manifest


def resume_chain(checkpoint, identity):
    chain = []
    while checkpoint:
        _, _, manifest = restore(checkpoint, identity)
        if chain:
            child = chain[-1]
            if (child["input_sha256"] != manifest["output_sha256"] or child["number"] != manifest["number"] + 1
                    or child["parent_sha256"] != sha256_file(checkpoint / "checkpoint.json")):
                raise ValueError("Broken checkpoint parent hash or iteration ordering.")
        chain.append(manifest)
        checkpoint = Path(manifest["parent_path"]) if manifest.get("parent_path") else None
    if chain[-1]["number"] != 0:
        raise ValueError("Missing baseline checkpoint in resume chain.")
    return list(reversed(chain))
