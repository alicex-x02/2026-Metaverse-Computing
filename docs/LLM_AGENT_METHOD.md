# Method 02 · Semantic and Functional Editing

Method 02 shares the immutable Gaussian conversion cache with Baseline. The existing experiment runner supplies a private BlockData copy, voxel transform, model profile, references and camera metadata. The previous semantic editor is still available through its original script and the framework's legacy mock and observation paths. The functional editor uses the same BlockData, Sponge schematic writer, geometry candidates, offline renderer and Responses client.

## Pipeline

1. Build a six-view voxel observation, section views, height map, region overlays and geometry/material summaries. Source images retain their type. Seem Kirke has one publisher-rendered reference, which is accepted without requiring a six-photo dataset. Camera registration is recorded as unverified.
2. A single selected model emits the existing structured architecture summary. Image citations must refer to supplied source IDs. Geometry-based proposals include shell surfaces, isolated blocks, small holes, potential framed windows and grounded door openings. They remain hypotheses until linked to cited components.
3. Save a semantic scene graph and exact block masks. A candidate ID, compatible semantic label, valid image evidence and minimum confidence are required before edits. No pixel-to-world conversion is performed from an unregistered photograph.
4. The planner returns schema-constrained tool commands grouped into appearance, structure, functional and interior stages. Python resolves exact block states and commits a candidate world only after coordinate, support, connectivity, budget and preservation checks. The tool registry governs which stage may call each mutation.
5. Updated previews and executed tool outcomes go back to the same model for critique. The decision is accept, stop, refine or rollback. Refinement defaults to at most two rounds. Every attempted action, rejected action and rollback is recorded separately. Final edits and counts come from actual block differences.

Sparse region queries expose Gaussian color, opacity, scale and spatial summaries. Where cached correspondence is present and matches the transform it is used. Otherwise the query maps raw centers into the voxel frame as an approximation. Approximate queries include centers geometrically inside the requested cells, including centers outside the original opacity-filtered selection. Large arrays stay local. Density and scale are descriptive statistics.

## Tool interface and outputs

- Observation tools include building/region inspection, previews and sections, Gaussian queries, material counts, interior and entrance inspection.
- Mutation tools include material replacement, surface repair, isolated-block removal, scoped fill/carve, placement of doors, panes, stairs, slabs and railings, and protected interior clearing. Exact door, stair and window checks share the Java 1.19 resolver. The complete whitelist is in [tool_registry.yml](../configs/agents/tool_registry.yml).
- Validation tools expose the occupancy and silhouette proxies, block and functional checks, offline navigation, change reports and rollback. Visual scene diagrams are cubic projections of blocks. The region details also store exact states and direction in JSON.
- Outputs include input and initial-cache manifests, environment observation, perception and grounding, semantic scene graph, stage NPZ/schematic and projections, final schematic/NPZ, functional/interior/navigation reports and edit/critic/rollback traces. Artifacts are stored under the existing run directory. The functional editor never writes the shared initial cache.

## Model selection and budget

The OpenAI model metadata endpoint returned `gpt-6-luna`, `gpt-6.1-terra` and `gpt-6.2-sol` for this account on 2026-12-03. `gpt_a`, `gpt_b`, `gpt_c` map to those IDs respectively. Sol is the development default. Astra is excluded from this candidate set. Access metadata and published capabilities were checked. The end-to-end priced generation path remains untested. Best GPT remains pending. [OpenAI model catalog](https://developers.openai.com/api/docs/models) · [Pricing](https://developers.openai.com/api/docs/pricing)

Each phase reserves conservative input and output costs before the token count/generation pair. Runtime guards require a known price, an explicit request ceiling, an output cap and remaining budget. The Responses SDK retries are disabled. Usage reports include distinct generation and total HTTP request counts, cached and reasoning tokens when provided, phase runtime, and published-rate estimates. Estimates are distinct from billed amounts. Keys and request bodies are not written to metering logs.

## Running

```bash
conda activate reality2craft
python -m scripts.run_experiment --scene demo-building --method llm --model gpt_c \
  --resolution 64 --backend cpu --config configs/experiments/llm_mock.yml
python -m scripts.run_experiment --scene demo-building --method llm --model gpt_c \
  --resolution 64 --backend cpu --live --dry-run
```

For a future paid run, inspect the resolved configuration and budget, then remove `--dry-run` while retaining `--live`. A live configuration without opt-in is blocked. Matrix planning remains offline. The same Method can use a future approved SAM-derived grounding source, but `llm_sam` still stops at its unsupported skeleton.

[Functional block handling](FUNCTIONAL_BLOCKS.md) · [Interior and navigation](INTERIOR_HOLLOWING.md) · [Test report](LLM_AGENT_TEST_REPORT.md)
