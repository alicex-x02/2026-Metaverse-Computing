# M-20 Minecraft live deployment

The Seem Kirke exhibition contains ten archived resolution-64 conditions in Minecraft Java 1.19.2. Each occupies 7,972 blocks within a 64 × 58 × 26 box. The main gallery has three rows of two buildings. Four additional conditions are in the annex.

## Connection and world

Prism Launcher runs the existing Fabric 1.19.2 instance with GDMC HTTP Interface 1.6.0-1.19.2. Windows connects to loopback on port 9000. From WSL, the existing client tries loopback and the current private default gateway, which was `172.28.80.1` during deployment. Minecraft returned data version 3120 from the interface discovery endpoint. The deployment also checked the Windows save session lock and `level.dat`, and used an in-world sign as a marker for subsequent writes. [GDMC endpoint documentation](https://github.com/Niels-NTG/gdmc_http_interface/blob/v1.6.0/docs/Endpoints.md)

The user approved the active world named `Reality2Craft Experimen`. Its settings were Creative, Peaceful, cheats enabled, Classic Flat, and generated structures disabled. The session ran at noon in clear weather with daylight, weather cycling, and mob spawning disabled. The detected grass surface was Y −61, so the building origins are at Y −60. All archived structures retain their original orientation and local coordinates.

## Installed buildings and verification

| Section | Condition | Origin (X, Y, Z) | Expected | Verified |
| --- | --- | --- | ---: | ---: |
| Main | Baseline | `0 -60 0` | 7,972 | 7,972 |
| Main | V3 Geometry | `110 -60 0` | 7,972 | 7,972 |
| Main | V5 Luna Boxes | `0 -60 90` | 7,972 | 7,972 |
| Main | V6 Boxes | `110 -60 90` | 7,972 | 7,972 |
| Main | V6.1 Full | `0 -60 180` | 7,972 | 7,972 |
| Main | V6.2 Full | `110 -60 180` | 7,972 | 7,972 |
| Annex | V5 Astra Boxes | `0 -60 315` | 7,972 | 7,972 |
| Annex | V6 MobileSAM | `110 -60 315` | 7,972 | 7,972 |
| Annex | V6.2 Color-only | `0 -60 405` | 7,972 | 7,972 |
| Annex | V6.2 Semantic Retrieval | `110 -60 405` | 7,972 | 7,972 |

The existing catalog supplied NPZ and `.schem` paths. The deployment checked source hashes, verified that each schematic agreed with its NPZ in dimensions, occupied coordinates and block states, and placed the archived states in bounded GDMC batches. The V6.2 Full run was `m19-v62-full-261208T010759Z-8e40520e`. Its NPZ and Semantic Retrieval's NPZ have identical SHA-256 `8c0b6d48127e0651ead7e93bd38a881bd5f2bfc80d02d707af445f35c959666b`. Both in-game labels indicate the match. The Astra and MobileSAM annex entries use their archived variants. Their block payloads also match V5 Luna Boxes and V6 Boxes respectively.

The clearance between boxes is 46 blocks across columns and 64 blocks between rows in either gallery. Paths, signs, and the ground observation area sit outside the building boxes. The saved-world pass checked every cell in all ten boxes against the archived data, including the air surrounding occupied coordinates. Across 79,720 expected occupied cells, there were zero missing blocks, extra blocks, wrong IDs or mismatches in explicit source states. The V6.2 Full save includes 4,028 `minecraft:bricks`, 1,789 `minecraft:clay` and 686 `minecraft:smooth_stone`, matching the source.

GDMC independently confirmed the same 79,720 blocks after the presentation work. The first placement ran for approximately 75 seconds from world setup to the last presentation sign in the game log. The final live pass took 51.13 seconds. Cumulative per-building processing across placement and subsequent checks was 113.15 seconds. The 150 building write batches reported zero HTTP write failures. The live pass also verified 3,179 path blocks outside the experimental bounds.

## Viewing and screenshots

In Creative mode, enable flight and paste a command from the local `outputs/reports/minecraft-live-deployment/teleport_commands.txt` into chat. The file covers the main gallery, annex, each building, the V6.2 roof, tower and brick wall, and a comparison view. Wait for the terrain to load. F1 toggles the HUD and F2 takes a native Minecraft screenshot. Prism's instance folder contains those originals under `minecraft/screenshots/`. The deployment report stores copies of automated captures and an index of the camera and file hashes when available.

The native screenshots are in `outputs/reports/minecraft-live-deployment/screenshots/`. Start with `overview.png`, `annex-overview.png`, or `v62-roof.png` for the gray clay roof and spire. `baseline-v62-side-by-side.png` places two native screenshots with matching camera offsets next to each other. The current client's 12-chunk view distance limits what fits in a single aerial view, so the main gallery and annex have separate overview shots.

## Reproducing the deployment

From the repository root in the `reality2craft` environment, run `python -m scripts.deploy_m20` to check local archives and layout. With the dedicated Prism save open, pass `--live --saves <Prism-minecraft-saves-path> --world-name 'Reality2Craft Experimen'`. Resume only with the matching deployment manifest and world marker. The script stores the manifest, layout, origins, per-condition results, block verification, cameras, runtime and summary under `outputs/reports/minecraft-live-deployment/`.

The integrated server does not expose `save-all flush`. Pausing the game triggered normal Minecraft saving, which was confirmed in the game log. `python -m scripts.verify_m20_saved` independently opens the written Overworld Anvil region files and verifies each archived cell. When revisiting the exhibition, an unloaded far-edge chunk initially blocked a GDMC palette preflight. The deployer now moves the local player to safe ground near each building and waits for the chunk before its server-command checks.

Additional paid API spending was **USD 0.00**. The existing USD 6.00 cumulative authorization remains in effect. This run reused archived results including the MobileSAM condition.

## GitHub image archive

![baseline v62 side by side](results/media/minecraft-live-deployment/demo-building/baseline/none/64/minecraft/66051fb91fd3/baseline-v62-side-by-side.png)

[All archived images for this experiment](results/galleries/minecraft-live-deployment/README.md) · [Source credits](results/CREDITS.md)
