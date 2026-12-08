"""Express legacy voxel thresholds at a target grid pitch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SpatialScale:
    ratio: float = 1.0

    def distance(self, value):
        return max(1, round(value * self.ratio))

    def area(self, value):
        return max(1, round(value * self.ratio**2))

    def kernel(self, width):
        return 2*self.distance(width//2)+1


NATIVE_SCALE = SpatialScale()
