# Semantic-first Agent V4

V4 starts from a publisher image, assesses a fixed ontology and generates instance search tasks before assembling geometry candidates. The registered voxel cameras answer the coordinate question. MobileSAM uses the LLM's point and box prompts on those cameras. The planner proposes operations against exact validated cells, and deterministic transactions enforce occupancy, functional states, protected regions and edit bounds. The critic sees renders of the committed edits and may propose up to two bounded refinements.

The common experiment runner exports BlockData and schematic and checks their round-trip equivalence. Existing V3 surface assembly, renderer, block state resolver, virtual envelope, navigation and persistent usage accounting are reused. V4 avoids keyword-based material authorization and applies its own masks and transaction policy. Historical conditions retain their original execution paths.

```bash
python -m scripts.prepare_agent_v4
python -m scripts.run_experiment --scene demo-building --method llm --agent-version v4 --live --run-name m14-luna-boxes
python -m scripts.run_experiment --scene demo-building --method llm_sam --agent-version v4 --live --run-name m14-luna-sam
python -m scripts.render_agent_v4 --geom <boxes-run> --sam <sam-run>
```

Use `--dry-run` to check configuration without API requests. The paired conditions reuse initial perception and localization for the same initial hash, reference hash, prompt/schema fingerprints and model. Planning and critic calls remain condition-specific.

To reproduce a bounded re-observation, pass the same completed primary SAM run path as `--focus-run` to both commands. V4 reuses the previous perception and localization transcript, selects unresolved observed material surfaces and requests complementary registered views once. In this experiment the associated run prefixes were `m14-luna-focus-boxes` and `m14-luna-focus-sam`. The primary outputs are retained separately.
