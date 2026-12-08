# Agent V6.2 material retrieval

V6.2 reads the sealed V6.1 Full export and copies its exact labels, protection masks, unresolved arrays, hierarchy and boundary artifacts. The write set is the union of its accepted component masks minus all unresolved or protected coordinates. The wall and tower share one material, the roof and spire share another, and the foundation has its own material. The only difference between the three new conditions is the material registry.

The CPU pipeline extracts the verified client texture palette, measures reviewed reference patches, ranks eligible blocks, and applies one deterministic material transaction. The optional live stage requests one Structured Outputs selection for all three groups and pins it to the evidence and shortlists. Cached decisions are revalidated. The V6.2 writer uses the existing Sponge v2 serializer at Java data version 3120 and checks the exact reload. Previous renderer, editing and segmentation code paths retain their original permissions.

```bash
python -m scripts.run_agent_v62 prepare --client-jar /path/to/minecraft-1.19.2-client.jar
python -m scripts.run_agent_v62 offline
python -m scripts.run_agent_v62 full --live
python -m scripts.render_agent_v62
```

The prepare command expects the offline Mojang reports and supplementary behavior table documented in [palette construction](MINECRAFT_1_19_2_MATERIAL_PALETTE.md). Generated artifacts are local under `outputs/reports/agent-v6-2/`.
