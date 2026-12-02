"""Extract visible architectural features from one reference JPEG."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from typing import Literal

from openai import APIError, APIStatusError
from PIL import Image
from pydantic import BaseModel, ConfigDict, ValidationError

from src.agents.openai_client import (
    PROJECT_ROOT,
    GenerationBudget,
    OpenAIClient,
    load_settings,
)

AGENT = "structure_analysis"
BUDGET = GenerationBudget(max_input_tokens=8192, max_cost_usd=1.0)
MAX_OUTPUT_TOKENS = 1600
IMAGE_DETAIL = "high"
PROMPT = (
    "Analyze the visible exterior of the primary building in this reference photograph for a Minecraft "
    "reconstruction. Return a concise summary and up to seven useful architectural parts. For each part, "
    "name its visible shape, apparent material (or unknown), and the visual evidence. Separate background "
    "from architecture. Mark uncertain materials as such. Include view limitations in uncertainties. "
    "Do not infer hidden surfaces, interior layout, exact dimensions, or compass directions."
)


class ArchitecturalPart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    shape: str
    apparent_material: str
    visual_evidence: str
    confidence: Literal["low", "medium", "high"]


class SemanticPerception(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    parts: list[ArchitecturalPart]
    background: list[str]
    uncertainties: list[str]


class SemanticPerceptionResult(BaseModel):
    image: str
    sha256: str
    model: str
    reasoning_effort: str
    image_size: tuple[int, int]
    max_input_tokens: int
    max_output_tokens: int
    max_cost_usd: float
    estimated_run_upper_usd: float
    result: SemanticPerception


def load_perception(result_path: Path, image_path: Path) -> SemanticPerceptionResult:
    """Read observations for downstream stages after verifying their source file."""
    record = SemanticPerceptionResult.model_validate_json(result_path.read_text(encoding="utf-8"))
    with image_path.open("rb") as image:
        if hashlib.file_digest(image, "sha256").hexdigest() != record.sha256:
            raise ValueError("The photo does not match the saved perception result.")
    return record


def analyze_photo(client: OpenAIClient, jpeg: bytes) -> SemanticPerception:
    data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    result = client.generate(AGENT, PROMPT, image_urls=(data_url,), image_detail=IMAGE_DETAIL,
                             schema=SemanticPerception, budget=BUDGET, max_output_tokens=MAX_OUTPUT_TOKENS)
    if not isinstance(result, SemanticPerception) or not result.parts:
        raise ValueError("No usable architectural observations were returned.")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="submit one metered generation after preflight")
    mode.add_argument("--verify", action="store_true", help="verify the saved result against the JPEG without API calls")
    args = parser.parse_args()
    if args.verify:
        try:
            record = load_perception(args.output, args.image)
        except (OSError, ValueError):
            print("The saved result or source photo could not be verified.")
            return 1
        print(f"Verified photo and {len(record.result.parts)} architectural observations.")
        return 0
    try:
        settings = load_settings()
        model, effort = settings.resolve(AGENT)
        with Image.open(args.image) as image:
            dimensions = image.size
            if image.format != "JPEG" or max(dimensions) > 1600:
                parser.error("Use a reference JPEG up to 1600 pixels on its longest side.")
        price = settings.prices.get(model)
        if price is None:
            parser.error("No pricing is configured for the selected model.")
        reserved = BUDGET.estimate(price, BUDGET.max_input_tokens, MAX_OUTPUT_TOKENS)
        if reserved > BUDGET.max_cost_usd:
            parser.error("Configured token ceilings exceed the test budget.")
        plan = {"model": model, "reasoning_effort": effort, "image_size": dimensions,
                "max_input_tokens": BUDGET.max_input_tokens, "max_output_tokens": MAX_OUTPUT_TOKENS,
                "max_cost_usd": BUDGET.max_cost_usd, "estimated_run_upper_usd": round(reserved, 6)}
        print(json.dumps(plan), flush=True)
        if not args.live:
            return 0
        if args.output.exists():
            parser.error("Output already exists. Choose a different path for a new run.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        jpeg = args.image.read_bytes()
        result = analyze_photo(OpenAIClient(settings), jpeg)
        record = SemanticPerceptionResult(
            image=str(args.image), sha256=hashlib.sha256(jpeg).hexdigest(), **plan, result=result,
        )
        with args.output.open("x", encoding="utf-8") as file:
            file.write(record.model_dump_json(indent=2) + "\n")
    except APIStatusError as exc:
        print(f"OpenAI HTTP {exc.status_code}. See the usage log for the request stage.")
        return 1
    except (APIError, OSError, RuntimeError, ValidationError, ValueError) as exc:
        print(f"Semantic perception ended with {type(exc).__name__}. See the usage log for the request stage.")
        return 1
    print(f"Saved {args.output.resolve().relative_to(PROJECT_ROOT)}" if args.output.resolve().is_relative_to(PROJECT_ROOT)
          else f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
