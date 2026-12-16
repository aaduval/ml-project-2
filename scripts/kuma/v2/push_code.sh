#!/bin/bash
# Copies the committed code to Kuma, in a folder named after the commit, so that a waiting job never runs newer code.
# Run from the repo root; prints the folder. Then, on Kuma:
#   cd <folder> && sbatch scripts/kuma/v2/cnn.sbatch x
set -euo pipefail
commit=$(git rev-parse --short HEAD)
[ -z "$(git status --porcelain -- src scripts/kuma/v2)" ] || { echo "uncommitted changes in src or scripts/kuma/v2" >&2; exit 1; }
dir=/scratch/bolze/ml-acras/code-$commit
git -c core.autocrlf=false archive HEAD | ssh -o BatchMode=yes kuma "rm -rf $dir.new && mkdir -p $dir.new && tar -x -C $dir.new && echo $commit > $dir.new/COMMIT && rm -rf $dir && mv $dir.new $dir" 2>/dev/null
echo "$dir"
