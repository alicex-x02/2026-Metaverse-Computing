# GPT comparison for Agent V2

We used the [predefined V2 rubric](AGENT_V2_RUBRIC.md), one successful paid run per model, and identical geometry-only conditions. Luna's successful first development run had the exact frozen comparison settings and was reused. All runs used medium reasoning, the same initial NPZ and publisher reference, the same geometry generation, and ceilings of 14,000 input and 2,800 output tokens per request. The captured run metadata verifies identical Agent source, prompt, policy, tool and reference hashes.

| Model | Detected components | Accepted alignment | Applied patch | Final changed states | Runtime | Estimated generation |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| gpt-6-luna | 11 | C003 / R015, confidence 0.55 | Elevated tower-side masonry to brick | 47 | 45.75 s | $0.005678025 |
| gpt-6.1-terra | 11 | C003 / R008, confidence 0.62 | Upper tower gable to brick | 17 | 62.80 s | $0.049085250 |
| gpt-6.2-sol | 8 | C001 / R008, confidence 0.66 | Upper tower gable to brick | 17 | 89.64 s | $0.097400500 |

All three used exactly one material transaction and no rollback. Occupancy, silhouette and all block states outside the edited masks were preserved. None established a valid door, pane, floor, supported hollowing or navigable path. Those open questions are independent of the appearance edits.

Terra and Sol returned byte-identical final BlockData with the same 17 changed blocks. Their locally coherent vertical tower-gable patch matches the brick seen in the publisher reference. Luna warmed a wider, mixed-material geometry candidate at a less certain tower-side transition. That remains plausible, with less certain spatial correspondence. Terra and Sol both made the smaller, more tightly localized correction. Terra's result matched Sol's while using fewer dollars and less time. Terra was selected as the provisional V2 model and V1's Luna record is retained. Independent calibrated reference-to-voxel correspondence and material accuracy are unmeasured. No general model ranking can be drawn from one scene. [Selection record](../configs/models/best_model.yml)
