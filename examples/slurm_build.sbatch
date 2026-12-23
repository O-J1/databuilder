#!/bin/bash
#SBATCH --job-name=databuilder
#SBATCH --nodes=8                 # world size = number of nodes
#SBATCH --ntasks-per-node=1       # REQUIRED: one databuilder process per node
#SBATCH --gpus-per-node=8         # embed stage uses every GPU on the node
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=databuilder_%j_%t.log

# Usage: sbatch examples/slurm_build.sbatch build.toml
#
# Requirements:
#   - Config, work_dir, data_dir, and any SQLite whitelist MUST be readable
#     from every node on a shared filesystem. Copy a finalized whitelist first.
#   - Rank/world size are auto-detected from SLURM_PROCID / SLURM_NTASKS;
#     no --rank/--world-size flags needed.
#   - Rank 0 acquires source files in stage 1 and preserves them in staging.
#     Stage 2 prepares canonical shards with runtime.num_workers whitelist
#     processes before all ranks begin header scanning. Other ranks wait at
#     the download and preparation barriers. Shard writing has one owner.
#   - download.max_workers controls concurrent file transfers independently.
#     Staging must fit all acquired sources until stage-2 preparation succeeds.
#   - Rank 0 also runs global stages (dedup, cluster, manifest). Re-submitting
#     resumes the same pinned selection.
#   - A changed whitelist needs fresh dataset output and a fresh work_dir.

set -euo pipefail
CONFIG="${1:?usage: sbatch slurm_build.sbatch <build.toml>}"

# activate your environment here, e.g.:
# source /shared/venvs/databuilder/bin/activate

srun --kill-on-bad-exit=1 databuilder run --config "$CONFIG"

# Afterwards, inspect clusters from your laptop (viewer binds 127.0.0.1 only):
#   databuilder viz-prepare --config build.toml --sample 200000   # on one node
#   databuilder viz --config build.toml --port 8765
#   ssh -J user@login-node -L 8765:127.0.0.1:8765 user@compute-node
