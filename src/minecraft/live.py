"""Bounded GDMC calls for the local Minecraft exhibition."""

import gzip
import io
import ipaddress
import json
import os
import re
import subprocess
from dataclasses import dataclass
from urllib.parse import urlsplit

import nbtlib
import requests
from gdpc import Block, interface
from gdpc.exceptions import InterfaceConnectionError

from src.minecraft.block_data import AIR, split_block_state

STATE = re.compile(r"minecraft:[a-z0-9_]+(?:\[[a-z0-9_]+=[a-z0-9_]+(?:,[a-z0-9_]+=[a-z0-9_]+)*\])?")
DIMENSION = "overworld"


def block_state(text):
    if not STATE.fullmatch(text):
        raise ValueError(f"Unsupported block ID or state syntax: {text}")
    block_id, states = split_block_state(text)
    if len(states) != (text.count(",") + 1 if "[" in text else 0):
        raise ValueError(f"Duplicate state property: {text}")
    return block_id, states


def state_matches(expected, actual):
    name, properties = block_state(expected)
    actual_name, actual_properties = actual
    return name == actual_name and all(actual_properties.get(key) == val for key, val in properties.items())


def candidates(port):
    if host := os.getenv("GDMC_HOST"):
        return [host]
    hosts = [f"http://127.0.0.1:{port}"]
    try:
        route = subprocess.run(["ip", "-4", "route", "show", "default"], capture_output=True,
                               text=True, timeout=2, check=True).stdout.split()
        if "via" in route:
            gateway = ipaddress.IPv4Address(route[route.index("via") + 1])
            if gateway.is_private:
                hosts.append(f"http://{gateway}:{port}")
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return hosts


@dataclass
class Minecraft:
    host: str
    version: dict
    timeout: float

    @property
    def options(self):
        return {"host": self.host, "timeout": self.timeout, "dimension": DIMENSION, "retries": 0}

    @classmethod
    def connect(cls, host=None, port=9000, timeout=15):
        errors = []
        for url in [host] if host else candidates(port):
            parsed = urlsplit(url)
            address = parsed.hostname or ""
            try:
                local = address == "localhost" or ipaddress.ip_address(address).is_private
            except ValueError:
                local = False
            if (parsed.scheme != "http" or not local or parsed.username or parsed.password or parsed.query
                    or parsed.fragment or parsed.path not in ("", "/")):
                raise ValueError("GDMC_HOST must be an HTTP URL for a local/private host.")
            url = url.rstrip("/")
            try:
                with requests.Session() as session:
                    session.trust_env = False
                    response = session.options(url + "/", timeout=min(4, timeout), allow_redirects=False)
                    response.raise_for_status()
                    versions = response.json()
                observed = interface.getVersion(host=url, timeout=min(4, timeout))
                if observed != versions.get("minecraftVersion"):
                    raise ValueError("GDMC version endpoints disagreed.")
                if observed not in {"1.19.2", "1.21.4"} or not versions.get("interfaceVersion", "").startswith("1.6."):
                    raise ValueError(f"Unsupported live environment: {versions}")
                return cls(url, versions, timeout)
            except (requests.RequestException, InterfaceConnectionError, RuntimeError, ValueError, OSError) as error:
                errors.append(f"{url}: {error}")
        raise ConnectionError("Cannot connect to local GDMC: " + " | ".join(errors))

    def read(self, pos, *, data=False):
        _, block = interface.getBlocks(pos, includeData=data, **self.options)[0]
        return (block.id, block.states), block.data

    def height(self, x, z, width, length):
        return interface.getHeightmap((x, 0, z), (width, 0, length), heightmapType="WORLD_SURFACE", **self.options)

    def validate_palette(self, blocks, pos):
        states = sorted(set(blocks))
        for state in states:
            block_state(state)
        point = " ".join(map(str, pos))
        for state, (ok, msg) in zip(
            states, interface.runCommand("\n".join(f"execute if block {point} {state}" for state in states),
                                         **self.options), strict=True
        ):
            if not ok and msg != "Test failed":
                raise ValueError(f"Minecraft rejected {state}: {msg}")

    def write(self, pending):
        return interface.placeBlocks(
            ((pos, Block(*block_state(state))) for pos, state in pending),
            doBlockUpdates=False, spawnDrops=False, **self.options
        )

    def snapshot(self, origin, size):
        """Read all non-air blocks within the box through Minecraft's NBT snapshot."""
        raw = interface.getStructure(origin, size, includeEntities=False, **self.options)
        if raw.startswith(b"\x1f\x8b"):
            raw = gzip.decompress(raw)
        structure = nbtlib.File.parse(io.BytesIO(raw))
        if tuple(map(int, structure["size"])) != tuple(size):
            raise ValueError(f"Incomplete structure response at {origin}.")
        result = {}
        seen = set()
        for row in structure["blocks"]:
            local = tuple(map(int, row["pos"]))
            if local in seen or not all(0 <= coordinate < span for coordinate, span in zip(local, size, strict=True)):
                raise ValueError("Invalid coordinates in structure response.")
            seen.add(local)
            entry = structure["palette"][int(row["state"])]
            name = str(entry["Name"])
            if name not in AIR:
                point = tuple(a + b for a, b in zip(origin, local, strict=True))
                result[point] = name, {str(k): str(v) for k, v in entry.get("Properties", {}).items()}
        if len(seen) != size[0] * size[1] * size[2]:
            raise ValueError(f"Missing cells in structure response at {origin}.")
        return result

    def command(self, command):
        result = interface.runCommand(command, **self.options)
        if len(result) != 1 or not result[0][0]:
            raise RuntimeError(f"Minecraft command failed: {result}")
        return result[0][1]

    def sign_text(self, pos):
        block, raw = self.read(pos, data=True)
        if block[0] in AIR:
            return None
        if block[0] != "minecraft:oak_sign":
            raise ValueError(f"Sign location {pos} is occupied by {block[0]}.")
        sign = nbtlib.parse_nbt(raw or "{}")
        if self.version["minecraftVersion"] == "1.19.2":
            messages = [sign.get(f"Text{index}", '""') for index in range(1, 5)]
        else:
            messages = sign.get("front_text", {}).get("messages", ['""'] * 4)
        decoded = [json.loads(str(message)) for message in messages]
        return [message.get("text", "") if isinstance(message, dict) else message for message in decoded]

    def write_sign(self, pos, lines):
        if len(lines) != 4:
            raise ValueError("A sign requires four lines.")
        if self.sign_text(pos) is None and not self.write([(pos, "minecraft:oak_sign[rotation=8,waterlogged=false]")])[0][0]:
            raise RuntimeError(f"Could not place the sign at {pos}.")
        messages = [nbtlib.String(json.dumps({"text": line}, ensure_ascii=True)) for line in lines]
        if self.version["minecraftVersion"] == "1.19.2":
            payload = nbtlib.Compound({f"Text{i}": msg for i, msg in enumerate(messages, 1)})
        else:
            payload = nbtlib.Compound({"front_text": nbtlib.Compound({"messages": nbtlib.List[nbtlib.String](messages)})})
        if self.sign_text(pos) != lines:
            self.command(f"data merge block {' '.join(map(str, pos))} {payload.snbt()}")
        if self.sign_text(pos) != lines:
            raise RuntimeError(f"Sign text did not match at {pos}.")


def smoke_test(world, x, z):
    heights = world.height(x, z, 4, 4)
    if heights.shape != (4, 4) or len(set(heights.flat)) != 1:
        raise ValueError("Smoke-test footprint must be flat.")
    y = int(heights[0, 0])
    one = {(x, y, z): "minecraft:gold_block"}
    group = {(x + 1, y, z): "minecraft:red_concrete", (x, y + 1, z): "minecraft:oak_log[axis=x]",
             (x, y, z + 1): "minecraft:blue_concrete", (x + 1, y, z + 1): "minecraft:glass"}
    blocks = {**one, **group}
    bounds = (x, y, z), (4, 3, 4)
    if world.snapshot(*bounds):
        raise ValueError("Smoke-test volume is occupied.")
    before, _ = world.read((x, y - 1, z))
    world.validate_palette(blocks.values(), (x, y, z))
    results = []
    attempted = {}
    try:
        for label, stage in (("single", one), ("batch", group)):
            attempted.update(stage)
            response = world.write(stage.items())
            observed = world.snapshot(*bounds)
            if (len(response) != len(stage) or not all(ok for ok, _ in response)
                    or observed.keys() != attempted.keys()
                    or not all(state_matches(state, observed[pos]) for pos, state in attempted.items())):
                raise RuntimeError(f"{label} block-write smoke test did not match the live world.")
            results.append({"stage": label, "blocks": [{"xyz": list(pos), "id": observed[pos][0],
                                                        "state": observed[pos][1]} for pos in stage]})
    finally:
        occupied = world.snapshot(*bounds)
        own = [(pos, "minecraft:air") for pos, state in attempted.items()
               if pos in occupied and state_matches(state, occupied[pos])]
        if own:
            world.write(own)
    if world.snapshot(*bounds) or world.read((x, y - 1, z))[0] != before:
        raise RuntimeError("Smoke-test cleanup could not be verified.")
    return {"version": world.version, "origin": list(bounds[0]), "surface": before, "stages": results,
            "temporary_blocks_removed": True}
