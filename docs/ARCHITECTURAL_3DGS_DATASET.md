# M-13 architectural 3DGS inputs

Seem Kirke remains the historical development scene. M-13 uses exactly the four additional buildings below and does not rerun the Seem Kirke experiments. Earlier FUNES cultural-heritage files that had already arrived are preserved in their original local funes-* directories and in outputs/reports/funes-m13/. The acquisition was cancelled by the updated scope. Those files were not used for Baseline or Agent conditions in this study. McLaren Vale Cube was excluded.

| Building | Publisher account | Downloaded source bytes | Decoded PLY bytes | Gaussians | Source |
| --- | --- | ---: | ---: | ---: | --- |
| Seem Kirke | roedsgaard | Historical | Historical | 960,991 | [Publisher](https://superspl.at/scene/e832997f) |
| Spandet Kirke, Danmark. | roedsgaard | 16,334,332 | 331,361,290 | 1,404,067 | [Publisher](https://superspl.at/scene/0b889e24) |
| House (low density) | deybacsi | 36,095,152 | 420,129,150 | 1,780,202 | [Publisher](https://superspl.at/scene/db2c9baa) |
| Museum school house | scbenoit | 20,090,257 | 243,034,278 | 1,029,800 | [Publisher](https://superspl.at/scene/86b6032e) |
| Exterior Capture 001 House | gabobrac | 55,223,126 | 857,855,106 | 3,634,973 | [Publisher](https://superspl.at/scene/40e6e2ba) |

Each selected publisher page had a download control and declared [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The lines above attribute the source. The project transformed the sources by CPU decode, a documented Spandet compatibility sanitation, a scene-level crop and voxel conversion. The byte sizes are for the fetched source files, excluding the poster. They can differ from rounded display figures or aggregate multi-LOD download sizes.

## Real published assets

- Spandet uses unbundled v1 delivery of SOG v2. The author reports DJI capture, RealityScan alignment and LichtFeld Studio training. [Actual asset](https://d28zzqy0iyovbz.cloudfront.net/0b889e24/v1/meta.json)
- House Low Density uses the level-0 tiles from the specified low-density scene. The author reports drone footage, 156 inputs, 40,000 iterations, IGS+, and LichtFeld Studio and RealityScan. [Actual asset](https://d28zzqy0iyovbz.cloudfront.net/db2c9baa/v1/lod-meta.json)
- Museum School House uses level-0 tiles. The author reports 2023 exterior photography, Metashape, Brush training at 5,000 iterations and SuperSplat cleanup. [Actual asset](https://d28zzqy0iyovbz.cloudfront.net/86b6032e/v1/lod-meta.json)
- Exterior Capture House uses the level-0 tiles of the published scene. The page credits LichtFeld Studio. [Actual asset](https://d28zzqy0iyovbz.cloudfront.net/40e6e2ba/v1/lod-meta.json)

The downloader reads the public viewer config for the exact asset URL. It saves the original metadata and WebPs with per-file sizes and SHA-256 digests. For streamed sources, a local derived index selects level 0 of the chosen published model. It preserves the original offsets and child bounds, and it leaves the downloaded index unchanged. This avoids downloading duplicate lower-resolution tiles or the separately published high-density house. Hashes are locally computed rather than publisher-declared digests.

Pinned SplatTransform 3.13.1 ran on CPU. Its raw decoder output is retained. PLY validation checks floating XYZ, SH coefficients, positive finite decoded scales, nonzero finite WXYZ quaternions, opacity logits and the SOG count. Spandet had 16,194 positive infinity logits. The loader-compatible copy changed only those values to 1000 and verified identical float64 sigmoid alpha and other attributes. The other three outputs required no sanitation. Each incoming folder contains the original source manifest, publisher poster, decoder output, loader PLY, and preprocessing and orientation reports.

Public camera position, target and FOV values are retained as viewer presets. The sources did not provide original capture images or calibrated reconstruction cameras in these assets, and the poster pose is unregistered. All four outputs are labeled pretrained_public_3dgs. A later direct FastGS reconstruction can be registered as self_reconstructed_fastgs with the same downstream interface.

| Building | Loader PLY SHA-256 | Initial 64 BlockData SHA-256 |
| --- | --- | --- |
| Spandet Kirke | `9afa09819f6ea0c9c72906c976e3d82ffececc193172190fde9172c4c6e58f5f` | `6af341abc357f4462d35d5c019fe7e26f00ec8aa142935f25de16712657bcd2c` |
| House Low Density | `5022d74ebe2b5c3d835bc965f819af096c958fd523276a65e32e7a4c9df35e66` | `5d466abcd016f7a9ddd412d5118e39c051dfac25084dd1720b453cb26bf53167` |
| Museum School House | `2f45433e17b59109dc7265082b45b9a0a7d86d14daee157843edda2c0be83889` | `68b757e9a098406b20427185a74183e17c176d52406fe3465ae5b6e380c1a396` |
| Exterior Capture House | `beb2e029ca0b6a1e677c1181ff75c19bd89b2cbf6b203c78f3da0880cd28bc4a` | `7c6df7f47a4794d3b6685e0a0ffb8e1a0f7a7397e651f61234222ef0db748edb` |

Spandet's unmodified decoder output has SHA-256 `407c7c1ba3c2a34ad98ede4925d4b4ebb5eac4a8c95454fc3a2b91ed949c8857`. The raw and loader hashes match for the other three scenes.
