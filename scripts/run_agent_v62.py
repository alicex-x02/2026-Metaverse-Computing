"""Build Mojang texture evidence and run the three material-only V6.2 ablations."""

import argparse
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from src.agents.frozen_material_agent_v62 import evaluate, loaded, run, select
from src.agents.material_retrieval_v62 import rankings, reference, swatch, swatch_assets
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.registry import read_yaml
from src.geometry.editing_preview import montage
from src.minecraft.palette_v62 import Assets, build

REPORT = Path("outputs/reports/agent-v6-2")
CONFIG = Path("configs/agents/v6_2/materials.yml")


def label(row):
    scores = "/".join(f"{s:.1f}" for s in row["components"].values())
    return f"{row['block'].split(':')[-1]} | {row['family']} | {scores} mean {row['color_score']:.1f}"


def prepare(source, opts, shared, client, registry_reports):
    palette, manifest = build(client, registry_reports, shared, opts)
    started = perf_counter()
    refs = reference(source.reference, shared)
    sample_seconds = perf_counter()-started
    started = perf_counter()
    result = rankings(palette, refs, opts, source.historical, shared)
    ranking_seconds = perf_counter()-started
    with ZipFile(client) as archive:
        swatch_assets(Assets(archive), palette, {row["block"] for table in result.values() for row in table["shortlist"]},
                      shared/"swatches")
    for group, table in result.items():
        montage([(label(row), swatch(shared, row["block"])) for row in table["shortlist"]],
                shared/f"{group}_sheet.png", 2, 380, 100)
    history = load_json(Path("outputs/reports/agent-v3/prior_artifact_hashes.json"))
    if not all(sha256_file(Path(path)) == digest for path,digest in history.items()):
        raise ValueError("An archived experiment artifact changed.")
    write_json(shared/"timing.json", {"palette_build_seconds": manifest["build_seconds"], "palette_cache_hit": manifest["cache_hit"],
               "palette_cache_load_seconds": manifest["load_seconds"], "texture_extraction_seconds": manifest["texture_extraction_seconds"],
               "reference_analysis_seconds": sample_seconds, "candidate_retrieval_seconds": ranking_seconds})
    write_json(shared/"historical_validation.json", {"frozen_hashes": source.hashes, "checked_earlier_artifacts": len(history)})
    print({k: manifest[k] for k in ("registered", "resolved", "eligible", "excluded", "cache_hit")})
    print({group: [table["color_best"], table["semantic_best"]] for group,table in result.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "offline", "full"))
    parser.add_argument("--client-jar", type=Path)
    parser.add_argument("--reports", type=Path, default=REPORT/"source/generated/reports")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    source = loaded()
    opts = read_yaml(CONFIG)
    shared = REPORT/"shared"
    if args.action == "prepare":
        if args.client_jar is None:
            parser.error("prepare requires --client-jar from the verified 1.19.2 installation.")
        prepare(source, opts, shared, args.client_jar, args.reports)
        return
    tables = load_json(shared/"candidate_rankings.json")
    appearance = load_json(shared/"reference_appearance.json")
    if sha256_file(source.reference) != appearance["reference_sha256"]:
        raise ValueError("Prepared reference evidence differs from the frozen reference.")
    timing = load_json(shared/"timing.json")
    index = REPORT/"run_index.json"
    runs = load_json(index) if index.is_file() else {}
    if args.action == "offline":
        for variant, field in (("color-only", "color_best"), ("semantic-retrieval", "semantic_best")):
            choices = {group: table[field] for group,table in tables.items()}
            runs[variant] = str(run(source, variant, choices, {"stage": variant, "selection": choices}, opts, tables, shared, REPORT, timing))
    else:
        if not args.live:
            parser.error("full requires explicit --live consent for one Luna decision.")
        choices, plan = select(source, shared, tables, appearance["components"], opts)
        runs["full"] = str(run(source, "full", choices, plan, opts, tables, shared, REPORT, timing))
    write_json(index, runs)
    write_json(REPORT/"historical_evaluation.json", evaluate(source.data, source, source.historical, tables, opts))
    print(runs)


if __name__ == "__main__":
    main()
