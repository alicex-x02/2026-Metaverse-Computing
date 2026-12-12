"""Persistent request reservations for approved live experiment campaigns."""

import math
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from src.experiments.artifacts import load_json, write_json

V2_LIMITS = {"v2_debug": .15, "v2_geometry": .35, "v2_comparison": .75,
             "v2_sam_preparation": .30, "v2_sam": .45, "v2_verification": .25}
V3_LIMITS = {"v3_development": .10, "v3_comparison": .15, "v3_terra": .30,
             "v3_correction": .15, "v3_contingency": .05}
M13_PHASES = {"m13_luna": .30, "m13_models": .70, "m13_functional": .30,
              "m13_debug": .15, "m13_contingency": .05}
V4_PHASES = {"v4_perception": .10, "v4_localization": .20, "v4_editing": .20,
             "v4_terra": .25, "v4_verification": .15, "v4_contingency": .10}
V5_PHASES = {"v5_debug": .10, "v5_pair": .25, "v5_extension": .15,
             "v5_terra": .20, "v5_contingency": .05}
M16_PHASES = {"m16_perception": .25, "m16_boxes": .55, "m16_sam": .55, "m16_contingency": .15}
M17_PHASE = "m17_materials"
M18_PHASE = "m18_roof_materials"
M19_PHASE = "m19_palette_retrieval"
M21_PHASE = "m21_resolution_boxes"
M22_PHASE = "m22_generalization"
M22_RECOVERY = "m22_1_recovery"
ASTRA = "gpt-6.2-astra"
LIMITS = {"debug": .40, "comparison": 1.20, "sam": .80, "verification": .40, "reserve": .20,
          **V2_LIMITS, **V3_LIMITS, **M13_PHASES, **V4_PHASES, **V5_PHASES, **M16_PHASES,
          M17_PHASE: .25, M18_PHASE: .10, M19_PHASE: .05, M21_PHASE: .20, M22_PHASE: 1.00, M22_RECOVERY: .05}
PILOT_CAMPAIGN = "kirke-live-pilot-v1"
TOTAL = 2.80
BASE_AUTHORIZED = 3.00
M13_AUTHORIZATION = "m13-additional-3-usd"
MODELS = {"gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", ASTRA}


class BudgetLedger:
    def __init__(self, folder: Path):
        self.folder = folder
        self.path = folder / "budget_ledger.json"

    def _change(self, change):
        from fcntl import LOCK_EX, flock

        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / "ledger.lock").open("ab") as lock:
            flock(lock.fileno(), LOCK_EX)
            data = load_json(self.path) if self.path.is_file() else {
                "target_ceiling_usd": TOTAL, "authorized_ceiling_usd": 3.0, "phase_caps_usd": LIMITS, "requests": [],
            }
            data["phase_caps_usd"] = LIMITS
            result = change(data)
            write_json(self.path, data)
            write_json(self.folder / "usage_summary.json", self.summary(data))
            return result

    @staticmethod
    def summary(data: dict) -> dict:
        rows = data["requests"]
        total = sum(row["accounted_usd"] for row in rows)
        authorized = data.get("authorized_ceiling_usd", BASE_AUTHORIZED)
        working = data.get("target_ceiling_usd", TOTAL)
        return {"accounted_usd": round(total, 10), "authorized_ceiling_usd": authorized,
                "working_ceiling_usd": working, "authorized_remaining_usd": round(authorized - total, 10),
                "working_remaining_usd": round(working - total, 10),
                "known_generation_estimate_usd": round(sum(row.get("generation_estimate_usd") or 0 for row in rows), 10),
                "by_phase": {phase: round(sum(row["accounted_usd"] for row in rows if row["phase"] == phase), 10)
                             for phase in LIMITS},
                "unknown_or_in_progress_pairs": sum(row["status"] != "settled" for row in rows)}

    def apply_m13_authorization(self) -> dict:
        """Record the approved increase once on the original campaign."""
        def commit(data):
            if self.folder.name != PILOT_CAMPAIGN or not any(r["phase"] in V3_LIMITS for r in data["requests"]):
                raise ValueError("M-13 requires the original ledger and its V3 history.")
            history = data.setdefault("authorization_changes", [])
            if not any(item["id"] == M13_AUTHORIZATION for item in history):
                if (data["authorized_ceiling_usd"], data["target_ceiling_usd"]) != (3.0, 2.8):
                    raise ValueError("Unexpected previous authorization limits.")
                history.append({"id": M13_AUTHORIZATION, "utc": datetime.now(UTC).isoformat(),
                                "previous_authorized_usd": 3.0, "additional_authorized_usd": 3.0,
                                "new_authorized_usd": 6.0, "previous_working_usd": 2.8, "new_working_usd": 5.8,
                                "accounted_at_update_usd": self.summary(data)["accounted_usd"]})
                data.update(authorized_ceiling_usd=6.0, target_ceiling_usd=5.8)
            return self.summary(data)

        return self._change(commit)

    def reserve(self, *, amount: float, phase: str, operation: str, model: str, run: str) -> str:
        if phase not in LIMITS or model not in MODELS or not math.isfinite(amount) or amount <= 0:
            raise ValueError("Invalid campaign phase, model or reservation.")
        if (model == ASTRA) != (phase in M16_PHASES):
            raise ValueError("M-16 budget phases are exclusive to Astra.")
        token = uuid4().hex

        def commit(data):
            summary = self.summary(data)
            if phase in V2_LIMITS and (
                self.folder.name != PILOT_CAMPAIGN or not any(row["phase"] == "debug" for row in data["requests"])
            ):
                raise ValueError("V2 requires the original persistent V1 campaign ledger.")
            if phase in V2_LIMITS and amount + sum(summary["by_phase"][key] for key in V2_LIMITS) > 2.25:
                raise ValueError("Incremental V2 ceiling would be exceeded.")
            if phase in V3_LIMITS:
                if self.folder.name != PILOT_CAMPAIGN or not any(row["phase"] in V2_LIMITS for row in data["requests"]):
                    raise ValueError("V3 requires the original cumulative ledger with V2 history.")
                if model not in {"gpt-6-luna", "gpt-6.1-terra"} or (model == "gpt-6.1-terra" and phase != "v3_terra"):
                    raise ValueError("Model is unavailable in this V3 budget phase.")
                if amount + sum(summary["by_phase"][key] for key in V3_LIMITS) > .75:
                    raise ValueError("Incremental V3 ceiling would be exceeded.")
            if phase in M13_PHASES:
                if self.folder.name != PILOT_CAMPAIGN or not any(
                    item["id"] == M13_AUTHORIZATION for item in data.get("authorization_changes", [])
                ):
                    raise ValueError("M-13 requires the updated original cumulative ledger.")
                allowed = MODELS - {"gpt-6-luna"} if phase == "m13_models" else {"gpt-6-luna"}
                if model not in allowed:
                    raise ValueError("Model is unavailable in this M-13 phase.")
                if amount + sum(summary["by_phase"][key] for key in M13_PHASES) > 1.50:
                    raise ValueError("Incremental M-13 ceiling would be exceeded.")
            if phase in V4_PHASES:
                if (self.folder.name != PILOT_CAMPAIGN or not any(
                    row["id"] == M13_AUTHORIZATION for row in data.get("authorization_changes", [])
                ) or summary["authorized_ceiling_usd"] != 6.0):
                    raise ValueError("V4 requires the authorized historical cumulative ledger.")
                if model != ("gpt-6.1-terra" if phase == "v4_terra" else "gpt-6-luna"):
                    raise ValueError("Model is unavailable in this V4 budget phase.")
                if amount + sum(summary["by_phase"][key] for key in V4_PHASES) > 1:
                    raise ValueError("Incremental V4 ceiling would be exceeded.")
            if phase in V5_PHASES:
                if (self.folder.name != PILOT_CAMPAIGN or summary["authorized_ceiling_usd"] != 6
                        or not any(item["id"] == M13_AUTHORIZATION for item in data.get("authorization_changes", []))
                        or not any(row["phase"] in V4_PHASES for row in data["requests"])):
                    raise ValueError("V5 requires the authorized cumulative ledger with V4 history.")
                if model != ("gpt-6.1-terra" if phase == "v5_terra" else "gpt-6-luna"):
                    raise ValueError("Model is unavailable in this V5 budget phase.")
                if amount + sum(summary["by_phase"][key] for key in V5_PHASES) > .75:
                    raise ValueError("Incremental V5 ceiling would be exceeded.")
            if phase in M16_PHASES:
                if (self.folder.name != PILOT_CAMPAIGN or summary["authorized_ceiling_usd"] != 6
                        or summary["working_ceiling_usd"] != 5.8
                        or not any(row["phase"] == "v5_pair" for row in data["requests"])):
                    raise ValueError("M-16 requires the original cumulative budget with the Luna V5 history.")
                if amount + sum(summary["by_phase"][key] for key in M16_PHASES) > 1.50:
                    raise ValueError("Incremental M-16 budget ceiling would be exceeded.")
            if phase == M17_PHASE and (model != "gpt-6-luna" or self.folder.name != PILOT_CAMPAIGN
                    or (summary["authorized_ceiling_usd"], summary["working_ceiling_usd"]) != (6, 5.8)
                    or not any(row["phase"] in M16_PHASES and row["status"] == "settled" for row in data["requests"])):
                raise ValueError("M-17 requires Luna and the original cumulative ledger with settled Astra history.")
            if phase == M18_PHASE and (model != "gpt-6-luna" or self.folder.name != PILOT_CAMPAIGN
                    or (summary["authorized_ceiling_usd"], summary["working_ceiling_usd"]) != (6, 5.8)
                    or not any(row["phase"] == M17_PHASE and row["status"] == "settled" for row in data["requests"])):
                raise ValueError("M-18 requires Luna and the original cumulative ledger with settled V6 history.")
            if phase == M19_PHASE and (model != "gpt-6-luna" or self.folder.name != PILOT_CAMPAIGN
                    or (summary["authorized_ceiling_usd"], summary["working_ceiling_usd"]) != (6, 5.8)
                    or not any(row["phase"] == M18_PHASE and row["status"] == "settled" for row in data["requests"])):
                raise ValueError("M-19 requires Luna and the original cumulative ledger with settled V6.1 history.")
            if phase == M21_PHASE and (model != "gpt-6-luna" or self.folder.name != PILOT_CAMPAIGN
                    or (summary["authorized_ceiling_usd"], summary["working_ceiling_usd"]) != (6, 5.8)
                    or summary["unknown_or_in_progress_pairs"]
                    or not any(row["phase"] == M19_PHASE and row["status"] == "settled" for row in data["requests"])):
                raise ValueError("M-21 requires Luna and the original settled cumulative ledger.")
            if phase in {M22_PHASE, M22_RECOVERY} and (model != "gpt-6-luna" or self.folder.name != PILOT_CAMPAIGN
                    or (summary["authorized_ceiling_usd"], summary["working_ceiling_usd"]) != (6, 5.8)
                    or summary["unknown_or_in_progress_pairs"]
                    or not any(row["phase"] == M21_PHASE and row["status"] == "settled" for row in data["requests"])):
                raise ValueError("M-22 requires Luna and the settled original cumulative ledger.")
            if phase == M22_RECOVERY:
                if not any(row["phase"] == M22_PHASE and row["status"] == "settled" for row in data["requests"]):
                    raise ValueError("Recovery requires the settled M-22 benchmark ledger.")
                if operation in {"perception", "palette_selection"} and any(
                        row["phase"] == phase and row["operation"] == operation for row in data["requests"]):
                    raise ValueError("The bounded M-22.1 attempt for this operation has already been recorded.")
            if (amount + summary["accounted_usd"] > summary["working_ceiling_usd"]
                    or amount + summary["by_phase"][phase] > LIMITS[phase]):
                raise ValueError(f"Campaign budget blocked {phase}/{operation} before any HTTP request.")
            data["requests"].append({"id": token, "utc": datetime.now(UTC).isoformat(), "phase": phase,
                                     "operation": operation, "model": model, "run": run,
                                     "reserved_usd": amount, "accounted_usd": amount, "status": "reserved"})
            return token

        return self._change(commit)

    def resize_m16(self, token: str, amount: float) -> None:
        """Replace the count-only bound with a measured count plus generation bound."""
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError("Invalid M-16 budget bound.")

        def commit(data):
            row = next(item for item in data["requests"] if item["id"] == token)
            phase = row["phase"]
            if phase not in M16_PHASES or row["status"] != "reserved":
                raise ValueError("M-16 budget can only resize an open M-16 reservation.")
            summary = self.summary(data)
            extra = amount - row["accounted_usd"]
            if (summary["accounted_usd"] + extra > summary["working_ceiling_usd"]
                    or summary["by_phase"][phase] + extra > LIMITS[phase]
                    or sum(summary["by_phase"][key] for key in M16_PHASES) + extra > 1.50):
                raise ValueError(f"M-16 budget blocked {phase}/{row['operation']} before generation.")
            row.update(count_reserved_usd=row["reserved_usd"], reserved_usd=amount, accounted_usd=amount)

        self._change(commit)

    def settle(self, token: str, *, amount: float | None, generation: float | None, rows: list[dict]) -> None:
        def commit(data):
            row = next(item for item in data["requests"] if item["id"] == token)
            row.update(status="settled" if amount is not None else "unknown_cost_reserved",
                       generation_estimate_usd=generation, actual_http_rows=rows)
            if amount is not None:
                row["accounted_usd"] = amount

        self._change(commit)
