"""Publish a sealed V5 checkpoint left in staging after a filesystem interruption."""

import argparse
import re
import time
from pathlib import Path

from src.agents.refinement_v5 import restore, resume_chain
from src.experiments.artifacts import load_json, sha256_file


def publish(stage):
    if stage.is_symlink():
        raise ValueError("A checkpoint staging directory must be a real local directory.")
    stage = stage.resolve()
    if not re.fullmatch(r"\.iteration_\d{3}-[a-zA-Z0-9_]+", stage.name):
        raise ValueError("Expected a V5 checkpoint staging directory.")
    seal = load_json(stage / "checkpoint.json")
    identity = load_json(stage.parent / "run_manifest.json")["identity"]
    _, _, record = restore(stage, identity)
    dest = stage.parent / f"iteration_{seal['number']:03}"
    if dest != Path(record["path"]).resolve() or dest.exists():
        raise ValueError("The sealed checkpoint publication target is invalid or occupied.")
    if record["number"]:
        previous = Path(record["parent_path"])
        chain = resume_chain(previous, identity)
        if (chain[-1]["output_sha256"] != record["input_sha256"]
                or chain[-1]["number"] + 1 != record["number"]
                or sha256_file(previous / "checkpoint.json") != record["parent_sha256"]):
            raise ValueError("The staged checkpoint cannot be joined to its recorded parent.")
    for attempt in range(5):
        if dest.exists():
            raise FileExistsError(dest)
        try:
            return stage.rename(dest)
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.2 * (attempt + 1))
    raise RuntimeError("Checkpoint publication did not complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    print(publish(parser.parse_args().stage))
