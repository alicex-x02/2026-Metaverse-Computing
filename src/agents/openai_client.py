"""Responses API configuration, model access checks, and usage logging."""

import argparse
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal, TypeVar

import yaml
from dotenv import dotenv_values
from openai import APIError, APIStatusError, OpenAI
from openai.lib._pydantic import to_strict_json_schema
from openai.types.responses import Response, ResponseInputContent, ResponseUsage
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Effort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
Output = TypeVar("Output", bound=BaseModel)


@dataclass(frozen=True)
class GenerationBudget:
    max_input_tokens: int
    max_cost_usd: float

    def estimate(self, price: "Price", input_tokens: int, max_output_tokens: int) -> float:
        # Reserve input charges for both the count and generation, with a 10% margin.
        input_rate = max(price.input, price.cached_input, price.cache_write)
        return 1.1 * (2 * input_tokens * input_rate + max_output_tokens * price.output) / 1_000_000


class ModelProfiles(BaseModel):
    default: str = Field(min_length=1)
    fallback: str = Field(min_length=1)
    light: str = Field(min_length=1)


class AgentSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = Field(default=None, min_length=1)
    reasoning_effort: Effort | None = None


class Price(BaseModel):
    input: float = Field(ge=0)
    cached_input: float = Field(ge=0)
    output: float = Field(ge=0)
    cache_write: float = Field(ge=0)

    def estimate(self, usage: ResponseUsage) -> float | None:
        details = usage.input_tokens_details
        written = getattr(details, "cache_write_tokens", 0) or 0
        breakdown = getattr(details, "cache_write_tokens_details", None)
        if breakdown and breakdown.ttl_12h_tokens:
            # Only the 30-minute cache write rate is configured.
            return None
        regular = usage.input_tokens - details.cached_tokens - written
        if regular < 0:
            return None
        input_cost = regular * self.input + details.cached_tokens * self.cached_input
        input_cost += written * self.cache_write
        output_cost = usage.output_tokens * self.output
        if usage.input_tokens > 272_000:
            input_cost *= 2
            output_cost *= 1.5
        return round((input_cost + output_cost) / 1_000_000, 12)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    models: ModelProfiles
    reasoning_effort: Effort
    agents: dict[str, AgentSettings]
    prices: dict[str, Price]
    api_key: SecretStr | None = Field(default=None, exclude=True)

    def resolve(self, agent: str) -> tuple[str, Effort]:
        override = self.agents[agent]
        profiles = self.models.model_dump()
        model = profiles.get(override.model, override.model) if override.model else profiles["default"]
        return model, override.reasoning_effort or self.reasoning_effort


def load_settings(root: Path = PROJECT_ROOT) -> Settings:
    config = yaml.safe_load((root / "configs/openai.yml").read_text(encoding="utf-8"))
    values = dotenv_values(root / ".env", interpolate=False)

    def value(name: str) -> str | None:
        return os.environ.get(name, "").strip() or (values.get(name) or "").strip() or None

    for profile, variable in (
        ("default", "OPENAI_MODEL"),
        ("fallback", "OPENAI_FALLBACK_MODEL"),
        ("light", "OPENAI_LIGHT_MODEL"),
    ):
        config["models"][profile] = value(variable) or config["models"][profile]
    config["reasoning_effort"] = value("OPENAI_REASONING_EFFORT") or config["reasoning_effort"]
    config["api_key"] = value("OPENAI_API_KEY")
    return Settings.model_validate(config)


class ModelUnavailableError(RuntimeError):
    """The requested model ID could not be accessed."""


class OpenAIClient:
    def __init__(
        self, settings: Settings, log_path: Path = PROJECT_ROOT / "logs/openai_usage.jsonl",
        *, client: OpenAI | None = None,
    ):
        if client is None:
            if settings.api_key is None:
                raise ValueError("OPENAI_API_KEY is missing.")
            client = OpenAI(api_key=settings.api_key.get_secret_value())
        self.client = client.with_options(max_retries=0)
        self.settings = settings
        self.log_path = log_path

    def _record(
        self, endpoint: str, model: str, started: float, status: str, *,
        agent: str | None = None, effort: Effort | None = None, response: Response | None = None,
        preflight: dict | None = None,
    ) -> None:
        usage = response.usage if response else None
        actual_model = response.model if response else None
        service_tier = response.service_tier if response else None
        price = self.settings.prices.get(actual_model) or self.settings.prices.get(model)
        record = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "endpoint": endpoint,
            "request_count": 1,
            "agent": agent,
            "model": model,
            "response_model": actual_model,
            "service_tier": service_tier,
            "reasoning_effort": effort,
            "status": status,
            "elapsed_seconds": round(perf_counter() - started, 6),
            "input_tokens": usage.input_tokens if usage else None,
            "output_tokens": usage.output_tokens if usage else None,
            "cached_input_tokens": usage.input_tokens_details.cached_tokens if usage else None,
            "reasoning_tokens": usage.output_tokens_details.reasoning_tokens if usage else None,
            "retry_count": 0,
            "estimated_cost_usd": (
                price.estimate(usage) if price and usage and service_tier in (None, "default") else None
            ),
            **(preflight or {}),
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")

    def generate(
        self, agent: str, prompt: str, *, image_urls: tuple[str, ...] = (),
        schema: type[Output] | None = None, max_output_tokens: int = 1024,
        image_detail: Literal["auto", "high", "low", "original"] = "auto",
        budget: GenerationBudget | None = None,
        reserve_generation: Callable[[float], None] | None = None,
    ) -> str | Output:
        model, effort = self.settings.resolve(agent)
        content: list[ResponseInputContent] = [{"type": "input_text", "text": prompt}]
        content.extend({"type": "input_image", "image_url": url, "detail": image_detail} for url in image_urls)
        if max_output_tokens < 16:
            raise ValueError("max_output_tokens must be at least 16.")
        request = {
            "model": model,
            "reasoning": {"effort": effort},
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": max_output_tokens,
            "service_tier": "default",
            "store": False,
        }
        if budget is not None:
            if schema is not None:
                request["text"] = {"format": {
                    "type": "json_schema", "name": schema.__name__,
                    "schema": to_strict_json_schema(schema), "strict": True,
                }}
            self._check_budget(agent, model, effort, request, budget, reserve_generation)
            request["prompt_cache_options"] = {"ttl": "30m"}
        started = perf_counter()
        status = "error"
        response = None
        try:
            if schema is None or budget is not None:
                response = self.client.responses.create(**request)
            else:
                response = self.client.responses.parse(**request, text_format=schema)
            status = response.status or "unknown"
            if status != "completed":
                raise RuntimeError(f"Responses API finished with status {status}.")
            if any(
                part.type == "refusal"
                for item in response.output if item.type == "message"
                for part in item.content
            ):
                status = "refused"
                raise RuntimeError("Responses API refused the request.")
            if schema is None:
                return response.output_text
            if budget is not None:
                return schema.model_validate_json(response.output_text)
            if response.output_parsed is None:
                status = "missing_structured_output"
                raise RuntimeError("Responses API returned no parsed output.")
            return response.output_parsed
        except APIStatusError as exc:
            status = f"http_{exc.status_code}"
            if exc.code == "model_not_found" or exc.status_code == 404:
                raise ModelUnavailableError(f"Cannot access requested model {model}.") from None
            raise
        finally:
            self._record("responses", model, started, status, agent=agent, effort=effort, response=response)

    def _check_budget(self, agent: str, model: str, effort: Effort, request: dict, budget: GenerationBudget,
                      reserve_generation: Callable[[float], None] | None = None) -> None:
        price = self.settings.prices.get(model)
        if price is None or not 0 < budget.max_input_tokens <= 272_000 or not budget.max_cost_usd > 0:
            raise ValueError("A known price and a positive short-context budget are required.")
        output_limit = request["max_output_tokens"]
        if reserve_generation is None and budget.estimate(price, budget.max_input_tokens, output_limit) > budget.max_cost_usd:
            raise ValueError("Configured token limits exceed the cost budget.")
        params = {key: request[key] for key in ("model", "reasoning", "input", "text", "tools") if key in request}
        started = perf_counter()
        status = "error"
        metrics = {"max_input_tokens": budget.max_input_tokens, "max_output_tokens": output_limit,
                   "max_cost_usd": budget.max_cost_usd}
        try:
            count = self.client.responses.input_tokens.count(**params).input_tokens
            estimate = budget.estimate(price, count, output_limit)
            allowed = count <= budget.max_input_tokens and estimate <= budget.max_cost_usd
            status = "allowed" if allowed else "budget_exceeded"
            metrics.update(input_tokens=count, estimated_run_upper_usd=estimate)
        except APIStatusError as exc:
            status = f"http_{exc.status_code}"
            raise
        finally:
            self._record("responses.input_tokens.count", model, started, status,
                         agent=agent, effort=effort, preflight=metrics)
        if not allowed:
            raise ValueError("Counted input would exceed the generation budget.")
        if reserve_generation is not None:
            reserve_generation(estimate)

    def tool_turn(self, agent: str, prompt: str, tools: list[dict], budget: GenerationBudget,
                  *, image_urls: tuple[str, ...] = (), max_output_tokens: int = 1200) -> list[dict]:
        model, effort = self.settings.resolve(agent)
        content = [{"type": "input_text", "text": prompt}, *(
            {"type": "input_image", "image_url": url, "detail": "high"} for url in image_urls
        )]
        request = {"model": model, "reasoning": {"effort": effort}, "tools": tools,
                   "input": [{"role": "user", "content": content}] if image_urls else prompt,
                   "max_output_tokens": max_output_tokens, "service_tier": "default", "store": False}
        self._check_budget(agent, model, effort, request, budget)
        request["prompt_cache_options"] = {"ttl": "30m"}
        started, status, response = perf_counter(), "error", None
        try:
            response = self.client.responses.create(**request)
            status = response.status or "unknown"
            if status != "completed":
                raise RuntimeError(f"Tool turn ended with status {status}.")
            return [{"name": item.name, "arguments": json.loads(item.arguments)}
                    for item in response.output if item.type == "function_call"]
        except APIStatusError as exc:
            status = f"http_{exc.status_code}"
            raise RuntimeError(f"Tool turn received HTTP {exc.status_code}.") from None
        finally:
            self._record("responses", model, started, status, agent=agent, effort=effort, response=response)

    def check_models(self) -> dict[str, str]:
        model_ids = list(self.settings.models.model_dump().values())
        model_ids.extend(self.settings.resolve(agent)[0] for agent in self.settings.agents)
        results = {}
        for model in dict.fromkeys(model_ids):
            started = perf_counter()
            status = "error"
            try:
                self.client.models.retrieve(model)
                status = "available"
            except APIStatusError as exc:
                status = f"http_{exc.status_code}"
                if exc.status_code == 401:
                    raise RuntimeError("Model access check failed authentication (HTTP 401).") from None
                if exc.status_code == 404 or exc.code == "model_not_found":
                    status = "unavailable"
            except APIError as exc:
                status = type(exc).__name__
            finally:
                self._record("models.retrieve", model, started, status)
            results[model] = status
        return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Check model access using the Models metadata endpoint.")
    parser.add_argument("command", choices=["check-models"])
    parser.parse_args()
    try:
        settings = load_settings()
        results = OpenAIClient(settings).check_models()
    except ValidationError:
        parser.exit(2, "Invalid OpenAI configuration. Check configs/openai.yml and .env.\n")
    except (ValueError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")
    for model, status in results.items():
        print(f"{model}: {status}")
    return int(any(status != "available" for status in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
