# Reality2Craft repository instructions

## Experiment reporting

Every completed experiment must publish its result images, diagnostic views, quantitative figures, failure cases, and native Minecraft screenshots when available. Include results from unsuccessful conditions and distinguish game captures from offline previews. Archive originals or supported archival copies under `docs/results/` and index them with scene, version, model, resolution, category, and the corresponding experiment report.

Record provenance and redistribution terms for reference images. Preserve local originals. Use SHA-256 to link exact duplicates to one published copy. Retain diagnostic and mask pixels losslessly. Record every omitted experimental image's relative source path and specific reason. Keep credentials, private captures, restricted game assets, raw reconstruction data, and world saves out of Git.

Commit and push the archive and index alongside the experiment's code, metrics, and documentation. Verify that GitHub `main` contains the committed image files, that report links resolve, and that direct image URLs load. An experiment is fully documented once its visual results can be inspected on GitHub. [Experiment protocol](docs/EXPERIMENT_PROTOCOL.md) · [Image archive](docs/results/README.md)
