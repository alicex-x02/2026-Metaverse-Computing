"""SAM grounding extension point."""

from src.agents.grounding.base import GroundedRegion, GroundingInput, GroundingProvider


class SamAdapter(GroundingProvider):
    def ground(self, context: GroundingInput) -> list[GroundedRegion]:
        raise NotImplementedError("SAM grounding has no selected implementation.")
