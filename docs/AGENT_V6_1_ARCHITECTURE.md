# Agent V6.1 architecture

V6.1 is a separately versioned CPU Boxes method. It reuses the immutable V6 input verifier, archived Luna perception, V6 exact material transactions and rollback, and the V5 registered projection and sealed checkpoint chain. The policy lives under `configs/agents/v6_1/`. The original V6 implementation and run indices remain reproducible at their original revision.

The three ablations use the same Baseline. Their first transaction starts from archived V6 ownership and applies either the original or new material decisions. In the two geometry conditions later rounds add registered directional evidence, lift visible pixels into the immutable occupied frame, and refine only the supported tower roof or wall claims. Stored geometry evidence is reusable across material-only state changes. Every round consumes the previously accepted BlockData and stores its own mask scope hash, edits, memory, occupied geometry validation and schematic. A verified resume uses the same variant, masks, policies and material registry. The latest reached round can differ from the selected checkpoint.

Only the shared roof-material selection can generate an API request. The experiment commands and renderer execute locally. The deployment catalog reads the saved root schematic and NPZ. [Experiment results](AGENT_V6_1_EXPERIMENT.md)

```bash
python -m scripts.run_agent_v61 audit
python -m scripts.run_agent_v61 materials --live
python -m scripts.run_agent_v61 run --variant geometry-only
python -m scripts.run_agent_v61 run --variant material-only
python -m scripts.run_agent_v61 run --variant full
python -m scripts.render_agent_v61
```
