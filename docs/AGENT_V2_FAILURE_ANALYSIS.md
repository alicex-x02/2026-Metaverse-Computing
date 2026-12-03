# V1 failure analysis and regression replay

The saved Luna V1 plan described "main nave roof" and proposed R004 at 0.72. The prior validator compares the literal component string to the canonical roof key, so the association was unresolved. Sol and Terra had similar free-text associations. The saved V1 SAM plan used "nave roof" for SAM_roof, and accepted a wall association at 0.59 that fell below the common 0.75 threshold. Initial Sol debug also exposed the older shared evidence citation issue. All V1 exports contained identical blocks.

The V2 offline replay uses the exact Luna V1 plan from the historical run. It shows that the original descriptive label is rejected under V1 and the same type/region pairing is accepted with an explicit stable C ID, reference plus voxel evidence, and identical 0.72 confidence. This replay isolates identity and is not a historical spatial relabeling. It is available locally at outputs/reports/agent-v2/v1_identity_replay.json. No live requests were used to rediscover these failures.

Synthetic tests verify multiple identities of the same type, unknown identifiers, type mismatch, missing evidence, low confidence, committed brick recoloring, rejection of an unsupported concrete target, rollback, functional pane and door states, and occupancy preservation. The Seem Kirke result is evaluated separately.
