# LLM-guided MobileSAM localization

Language-driven localization consumes the actual publisher image and registered voxel views in two bounded batches. Main surfaces and raised components are grouped in one batch. Openings and details are grouped in the other. Box and point coordinates use fractions of the full image, measured from the upper left. A positive point must lie inside its box both before and after conversion to pixels. Invalid points, low-confidence localizations and hidden features remain in the run's diagnostics.

MobileSAM ViT-T runs on CPU in its existing separate WSL environment. The adapter stores the raw masks and alternative outputs with model weights hash, registered image/camera/pixel-map hashes and semantic prompt provenance. It checks leakage outside the box, point agreement, connected footprint and visible surface size before retaining a mask. SAM's predicted IoU is diagnostic. Opening masks require separate facade checks before they carry usable air coordinates.

`R2C_SAM_PYTHON` and `R2C_SAM_SOURCE` override the local MobileSAM paths. The companion offline preflight uses a previously archived geometry prompt to test CPU execution independently of the paid semantic pilot.
