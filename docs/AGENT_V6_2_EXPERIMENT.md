# M-19 Seem Kirke material ablations

All conditions used the selected V6.1 Full geometry, 7,972 occupied coordinates and the same 5,940 editable coordinates. The frozen BlockData SHA-256 was `5bc7250d224105563e67a8afd5a4d5a869452abaa79aea86be7ddc2db115a7bc`. Of the 5,958 cells with accepted labels, 18 retained their V6.1 material because they also belong to the archived unresolved steep-roof array. The archived labels, full masks, protected regions, unresolved arrays, hierarchy and opening hypotheses were byte-identical.

| Condition | Wall | Shared roof | Foundation | Equal-component ΔE00 | Shared roof ΔE00 | Worst component | Changed vs V6.1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| V6.1 Full | bricks | white_concrete | smooth_stone | 12.17 | 15.34 | 17.91 | 0 |
| V6.2 Color-only | waxed_exposed_copper | clay | white_terracotta | 8.18 | 9.86 | 12.44 | 5,940 |
| V6.2 Semantic Retrieval | bricks | clay | smooth_stone | 9.98 | 9.86 | 12.44 | 1,789 |
| V6.2 Full | bricks | clay | smooth_stone | 9.98 | 9.86 | 12.44 | 1,789 |

V6.2 Full and deterministic Semantic Retrieval produced identical NPZ bytes. Luna judged the original wall texture a stronger fit to the masonry courses, kept smooth stone given the narrow foundation evidence, and selected clay for both roofs. The roof fitting error fell to 12.44 from 12.78 for the nave and to 7.27 from 17.91 for the spire. That is a 35.8% reduction in the equal-weight roof objective, driven mostly by the spire. The voxel-weighted five-component score changed from 11.00 to 10.07. The color-only changes look warmer on the walls and foundation and replace visible brick courses with metallic texture. This distinguishes perceptual color fit from surface identity.

All three exports had zero blocks added or removed and zero unauthorized writes. Occupancy IoU was 1.0 with exact equality of coordinate arrays. Every eligible cell had its selected material. The selected state IDs were verified with the official 1.19.2 registry and the schematics reloaded with their original offset and dimensions. No game world was edited or opened for gameplay testing. Historical comparisons all use common offline cameras. There is a separate orthographic north-face vanilla texture preview alongside the average-color pans.

The palette contained 933 registered IDs, 930 resolved texture records and 102 eligible architectural materials. Initial palette construction took 4.06 s, including 3.03 s of texture extraction. The verified cache load took 0.64 s, reference analysis took 1.12 s and candidate ranking took 0.63 s. Full's deterministic replacement took 0.010 s, with export and validation bringing the run to 1.01 s excluding the shared preparation and model request. The shared Luna token count and generation took 9.07 s and were conservatively accounted at $0.0018531425. Cached verification required no additional call.

The result uses one unregistered reference and the same samples for retrieval and evaluation. The measured improvement is in appearance fitting. It does not establish material reflectance, independent reconstruction accuracy or in-game quality. [Limitations](AGENT_V6_2_FAILURE_ANALYSIS.md) · [Budget](API_BUDGET_REPORT.md)

The full pytest suite passed 133 tests and Ruff passed. The archived masks and all three exports were independently reloaded, and the deployment catalog resolved their pinned hashes. The ten required PNGs and one optional texture preview are under `outputs/reports/agent-v6-2/`. The deployment index resolves these final schematic paths under its `runs/` folder.

- `m19-v62-color-only-261208T010641Z-2a28601c/building.schem`
- `m19-v62-semantic-retrieval-261208T010642Z-ea34db98/building.schem`
- `m19-v62-full-261208T010759Z-8e40520e/building.schem`

## GitHub image archive

![final comparison](results/media/agent-v6-2/demo-building/v6-2/unrecorded/64/comparison/3930d8760fd0/final_comparison.png)

[All archived images for this experiment](results/galleries/agent-v6-2/README.md) · [Source credits](results/CREDITS.md)
