# Checkpoints and rollback

Each reached iteration is assembled in a staging directory and published under an immutable numbered name after schematic round-trip verification. The checkpoint seals the exact parent checkpoint JSON hash, input and output NPZ, schematic and structured memory. The initial checkpoint copies the original NPZ bytes. A resume validates individual hashes, schematic equivalence and the chain back to the initial checkpoint.

Atomic transactions validate allowed coordinates and block states before mutation. Iteration validation detects score regression, unauthorized mutations and repeated accepted state fingerprints. A rejected candidate is retained alongside its diagnostics. The resulting rollback checkpoint carries the exact accepted-parent NPZ bytes and updated failure memory. The metrics retain the latest checkpoint and the best checkpoint separately.

If a Windows file lock interrupts publication after a checkpoint has been sealed, run `python -m scripts.recover_v5_checkpoint --stage <staged-directory>`. It verifies the recorded parent, memory, NPZ and schematic before publishing the checkpoint. Then pass the printed path to `--resume-checkpoint`. The original request ledger and interrupted run are retained. Recovery sends no API calls.
