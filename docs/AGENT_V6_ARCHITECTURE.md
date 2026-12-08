# Agent V6 material-only refinement

V6 uses archived V5 Luna scene perception and registered component masks, a new shared Luna material decision, a fixed exterior segmentation domain, and iterative material replacement. The normal entry point is `scripts.run_agent_v6`. The existing V1–V5 entry points and conversion algorithms remain independently usable. V6 reuses the V5 registered camera and crop transforms, checkpoint and rollback artifact format, prior-state chain verification, task memory and the two-round patience rule.

Each refinement starts from the previous accepted BlockData. Iteration 0 saves the immutable original. Iteration 1 applies the selected material inside the common seeds. Later iterations schedule roles by their remaining candidate coverage, select registered cameras based on visibility of unresolved cells and angular diversity, and use deterministic constrained completion. Geometry and CPU MobileSAM lift through the same exact pixel maps. Each model response, NPZ, schematic, and checkpoint scope has a saved provenance identity. Edit scope, exact coordinates and offset are checked before publication, and rollback retains the prior state. Best selection uses the number of correctly canonicalized cells in validated roles. Ties keep the earliest validated checkpoint.

The only paid work is shared material planning. Individual Seed-only, Boxes and MobileSAM runs are offline and reference that plan's API usage instead of duplicating it. The same resolution, original data, material decisions and rules apply to both completed-mask arms. Seed-only terminates immediately after the ablation's seed transaction.

```bash
python -m scripts.run_agent_v6 audit
python -m scripts.run_agent_v6 materials --live
python -m scripts.run_agent_v6 run --variant seed-only
python -m scripts.run_agent_v6 run --variant boxes
python -m scripts.run_agent_v6 run --variant mobilesam
python -m scripts.render_agent_v6 --seed <seed-run> --boxes <boxes-run> --sam <sam-run>
```

The material preparation command validates an existing frozen registry without an API call. A completed shared response can be finalized from exactly matching settled ledger rows and local logs. A new trajectory can use `--resume-checkpoint` with a sealed checkpoint for the same variant, Baseline, registry and implementation. Results have independently versioned directories indexed under `outputs/reports/agent-v6/`; the deployment catalog uses the same `run_config.json`, `metrics.json` and pinned artifact digest contract as historical versions.
