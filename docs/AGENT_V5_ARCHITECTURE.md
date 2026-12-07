# Agent V5 persistent refinement

Each Seem Kirke trajectory starts with the archived immutable 64-block Baseline and the shared V4 publisher perception. A scheduler retrieves a small set of unresolved component instances, provides camera inventory to Luna, and requests registered crop localization. Optional MobileSAM uses precisely the same crop and visible ID map. The planner receives only supported regions with separately typed reference and grounding IDs. Deterministic edits are evaluated against the current accepted state. The next iteration consumes the accepted checkpoint, including when that checkpoint retains the parent after a rejected candidate.

The runner exports the highest-scoring validated checkpoint with original geometry provenance and schematic round-trip verification. Baseline and historical Agent implementations keep their own method paths. V5 can also validate saved checkpoint chains, or continue them using the same scenario, model, policies and code hashes.

```bash
python -m scripts.prepare_agent_v5
python -m scripts.run_experiment --scene demo-building --method llm --agent-version v5 --max-iterations 5 --dry-run --live
python -m scripts.run_experiment --scene demo-building --method llm --agent-version v5 --max-iterations 5 --live --run-name m15-luna-boxes
python -m scripts.run_experiment --scene demo-building --method llm_sam --agent-version v5 --max-iterations 5 --live --run-name m15-luna-sam
```

Use the same project on WSL. A new export can continue an existing trajectory by passing the checkpoint directory to `--resume-checkpoint`. The ten-iteration ceiling requires a resume and the explicit `v5_extension` phase. A completed objective or exhausted evidence can stop a run before its ceiling.
