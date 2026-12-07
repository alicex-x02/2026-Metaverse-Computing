# Persistent agent memory

Checkpoints archive immutable semantic instances from the shared publisher assessment, per-instance task attempts and view history, spatial evidence with source state hashes, transactions and actual deltas, failures, and evaluations. Requested targets retrieve at most three recent actions or failure entries and two spatial evidence summaries per instance. Exact voxel lists and the full transcript remain on disk.

The scheduler avoids completed targets and previously tried camera directions. Shared component scopes retain separate semantic IDs and record their common owner when a supported edit completes their objective. A change in occupancy invalidates previous geometric evidence. A change in the complete BlockData hash invalidates previous appearance-sensitive SAM evidence. Distinct views can corroborate equivalent unchanged-state observations across iterations.
