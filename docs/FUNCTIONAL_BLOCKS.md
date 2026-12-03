# Functional Minecraft blocks

The functional Agent has an independent allowlist. Baseline RGB mapping, its palette and conversion fingerprints are preserved. The resolver reads a subset of Java 1.19 block/default/property data from [java_1_19_states.json](../configs/agents/java_1_19_states.json), extracted from the pinned PrismarineJS registry. States are serialized canonically, then exported with the existing DataVersion 3105 Sponge writer and reloaded. [Registry source](https://github.com/PrismarineJS/minecraft-data/blob/9aba670f998f4d7b6f9ddccaff7832376a21ada5/data/pc/1.19/blocks.json)

| Block family | State and validation |
| --- | --- |
| Door | A grounded anchor plus the cell above. Verify full support, two-block clearance on both faces, matched `facing`, `hinge`, `open` and `powered`, and complementary `half`. Hinge favors the supported jamb for a single door. Double doors use complementary hinges in an authorized neighboring pair. Removal removes both halves. Wooden doors are usable in the open-door proxy. New iron doors require an actuator and are rejected by the placement policy. |
| Pane | Preserve the grounded mask. Derive `north/south/east/west` from matching panes and known full-block faces. Compute `waterlogged=false` in a dry world. Check anchoring per connected window region and consistency of individual pane states. |
| Stairs | Use `facing`, `half`, `shape` and `waterlogged`. Resolve straight/inner/outer connections from cardinal neighboring stairs and half. Roof/staircase refinement requires a local rise in the requested direction. Verify support and update adjacent states. |
| Slab | Validate `type=bottom/top/double`, dry state and support. Existing full blocks are replaced only through a grounded and permitted patch. |
| Fence and wall | Update horizontal connections, support and wall `up`/height states with the offline neighbor resolver. Fences and walls can retain a vertical collision extension in the navigation proxy. |

The resolver intentionally supports a curated building subset. It uses known full-block faces and conservative assumptions for unusual neighbors. It does not model waterlogged builds, redstone, vanilla update scheduling or exact in-game shapes.

Each transaction checks its grounded mask and derives neighboring connection changes before validation. If any door pair, support or connectivity check fails, the existing world is retained. Rollback restores the complete previous state and marks the corresponding action rolled back. The functional preview uses cubic geometry. `functional_block_states.json` records semantic state strings and door directions for the detail views.
