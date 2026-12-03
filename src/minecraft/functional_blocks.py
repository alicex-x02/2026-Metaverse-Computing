"""Java 1.19 state resolution and offline checks for supported building blocks."""

import json
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path

from src.minecraft.block_data import AIR, split_block_state
from src.minecraft.mock_world import Position

BlockMap = dict[Position, str]
DIRECTIONS = {"north": (0, 0, -1), "east": (1, 0, 0), "south": (0, 0, 1), "west": (-1, 0, 0)}
SIDES = tuple(DIRECTIONS)
EMPTY = "minecraft:air"
SPECIAL = ("_door", "_pane", "_stairs", "_slab", "_fence", "_wall")


@lru_cache(maxsize=1)
def registry() -> dict:
    path = Path(__file__).resolve().parents[2] / "configs/agents/java_1_19_states.json"
    return json.loads(path.read_text(encoding="utf-8"))


def shift(p: Position, delta: Position) -> Position:
    x, y, z = p
    dx, dy, dz = delta
    return x + dx, y + dy, z + dz


def kind(state: str) -> str:
    return state.partition("[")[0]


def full_support(state: str) -> bool:
    block, properties = split_block_state(state)
    return block in registry() and (not block.endswith(SPECIAL) or properties.get("type") == "double")


def resolve(block: str, **properties: str) -> str:
    rules = registry().get(block)
    if rules is None or any(name not in rules or value not in rules[name]["choices"] for name, value in properties.items()):
        raise ValueError(f"Invalid Java 1.19 state for {block}.")
    values = {name: properties.get(name, rule["default"]) for name, rule in rules.items()}
    suffix = ",".join(f"{name}={value}" for name, value in sorted(values.items()))
    return f"{block}[{suffix}]" if suffix else block


def valid_state(state: str) -> bool:
    try:
        block, properties = split_block_state(state)
        return len(properties) == state.count("=") and kind(resolve(block, **properties)) == block
    except ValueError:
        return False


def opposite(direction: str) -> str:
    return SIDES[(SIDES.index(direction) + 2) % 4]


def clockwise(direction: str) -> str:
    return SIDES[(SIDES.index(direction) + 1) % 4]


def _at(blocks: BlockMap, p: Position, direction: str) -> str:
    return blocks.get(shift(p, DIRECTIONS[direction]), EMPTY)


def stair_shape(blocks: BlockMap, p: Position, facing: str, half: str) -> str:
    for neighbor, shape in ((facing, "outer"), (opposite(facing), "inner")):
        block, props = split_block_state(_at(blocks, p, neighbor))
        other_facing = props.get("facing")
        if (not block.endswith("_stairs") or props.get("half") != half or other_facing not in DIRECTIONS
                or other_facing in {facing, opposite(facing)}):
            continue
        check = opposite(other_facing) if shape == "outer" else other_facing
        side, side_props = split_block_state(_at(blocks, p, check))
        if side.endswith("_stairs") and side_props.get("facing") == facing and side_props.get("half") == half:
            continue
        return f"{shape}_{'right' if other_facing == clockwise(facing) else 'left'}"
    return "straight"


def connected_state(blocks: BlockMap, p: Position) -> str:
    block, props = split_block_state(blocks[p])
    if block.endswith("_stairs"):
        props["shape"] = stair_shape(blocks, p, props.get("facing", "north"), props.get("half", "bottom"))
    elif block.endswith(("_pane", "_fence", "_wall")):
        suffix = next(s for s in ("_pane", "_fence", "_wall") if block.endswith(s))
        connected = {side: (kind(_at(blocks, p, side)).endswith(suffix) or full_support(_at(blocks, p, side)))
                     for side in SIDES}
        if suffix == "_wall":
            above = full_support(blocks.get(shift(p, (0, 1, 0)), EMPTY))
            props.update({side: ("tall" if above else "low") if on else "none" for side, on in connected.items()})
            straight = (connected["north"] == connected["south"] and connected["east"] == connected["west"]
                        and sum(connected.values()) == 2)
            props["up"] = str(above or not straight).lower()
        else:
            props.update({side: str(on).lower() for side, on in connected.items()})
    return resolve(block, **props)


def door_pair(blocks: BlockMap, p: Position, block: str, facing: str, hinge: str | None = None) -> BlockMap:
    if not block.endswith("_door") or facing not in DIRECTIONS:
        raise ValueError("Door requires a supported door ID and cardinal facing.")
    if not full_support(blocks.get(shift(p, (0, -1, 0)), EMPTY)):
        raise ValueError("Door has no full supporting block below.")
    upper = shift(p, (0, 1, 0))
    if any(kind(_at(blocks, q, side)) not in AIR for q in (p, upper) for side in (facing, opposite(facing))):
        raise ValueError("Door needs two-block approach clearance on both faces.")
    if hinge is None:
        right = clockwise(facing)
        right_frame = sum(full_support(_at(blocks, q, right)) for q in (p, upper))
        left_frame = sum(full_support(_at(blocks, q, opposite(right))) for q in (p, upper))
        hinge = "right" if right_frame > left_frame else "left"
    return {p: resolve(block, half="lower", facing=facing, hinge=hinge),
            upper: resolve(block, half="upper", facing=facing, hinge=hinge)}


def validate_door(blocks: BlockMap, p: Position) -> list[str]:
    block, props = split_block_state(blocks.get(p, EMPTY))
    if not block.endswith("_door") or props.get("half") not in {"lower", "upper"} or not valid_state(blocks[p]):
        return ["invalid door state"]
    lower = shift(p, (0, -1, 0)) if props["half"] == "upper" else p
    upper = shift(lower, (0, 1, 0))
    common = {key: value for key, value in props.items() if key != "half"}
    if any(blocks.get(q) != resolve(block, half=half, **common)
           for q, half in ((lower, "lower"), (upper, "upper"))):
        return ["inconsistent door halves"]
    try:
        door_pair(blocks, lower, block, props.get("facing", "north"), props.get("hinge"))
    except ValueError as error:
        return [str(error)]
    return []


def functional_report(blocks: BlockMap) -> dict:
    counts: Counter = Counter()
    invalid = []
    panes = {p for p, state in blocks.items() if kind(state).endswith("_pane")}
    remaining = panes.copy()
    window_count = valid_windows = 0
    while remaining:
        seed = remaining.pop()
        queue = deque([seed])
        anchored = False
        region = [seed]
        while queue:
            p = queue.popleft()
            for delta in (*DIRECTIONS.values(), (0, -1, 0), (0, 1, 0)):
                q = shift(p, delta)
                anchored |= full_support(blocks.get(q, EMPTY))
                if q in remaining:
                    remaining.remove(q)
                    region.append(q)
                    queue.append(q)
        supported = anchored and all(valid_state(blocks[p]) and connected_state(blocks, p) == blocks[p] for p in region)
        window_count += 1
        valid_windows += int(supported)
        if not supported:
            invalid.append({"position": min(region), "issue": "unanchored window or inconsistent pane connections"})
    door_positions = set()
    valid_doors = set()
    for p, state in blocks.items():
        block, props = split_block_state(state)
        if not valid_state(state):
            counts["invalid_states"] += 1
            invalid.append({"position": p, "issue": "invalid Java 1.19 state"})
            continue
        if block.endswith("_door"):
            lower = shift(p, (0, -1, 0)) if props.get("half") == "upper" else p
            door_positions.add(lower)
            issues = validate_door(blocks, p)
            if issues:
                invalid.append({"position": p, "issue": issues[0]})
            else:
                valid_doors.add(lower)
        elif block.endswith(("_stairs", "_slab", "_fence", "_wall")):
            supported = full_support(blocks.get(shift(p, (0, -1, 0)), EMPTY))
            # Existing solid side framing can support roof and wall trim.
            framed = any(full_support(_at(blocks, p, side)) for side in DIRECTIONS)
            supported |= any(kind(blocks.get(shift(p, (0, -1, 0)), EMPTY)).endswith(s)
                             for s in ("_stairs", "_slab"))
            if not (supported or framed) or connected_state(blocks, p) != state:
                invalid.append({"position": p, "issue": "missing support or inconsistent functional connections"})
            else:
                counts[block.rsplit("_", 1)[-1]] += 1
    return {"valid": not invalid, "door_count": len(door_positions), "valid_door_count": len(valid_doors),
            "window_region_count": window_count, "valid_window_region_count": valid_windows,
            "functional_stairs_count": counts["stairs"], "valid_slab_count": counts["slab"],
            "valid_railing_count": counts["fence"] + counts["wall"], "invalid_state_count": counts["invalid_states"],
            "invalid_support_or_connectivity_count": len(invalid) - counts["invalid_states"], "issues": invalid[:100]}
