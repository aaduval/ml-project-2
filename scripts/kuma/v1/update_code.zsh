#!/bin/zsh
# Bring Kuma's repo (~/acras/repo, a clean git clone at e922293, editable install) to origin/development
# with a git bundle (Kuma has no GitHub credentials). Run only when no Kuma job is running: the
# editable install would change code under a running pipeline. Dependencies (pyproject.toml, uv.lock)
# did not change between e922293 and 40503be, so the .venv stays valid.
set -euo pipefail
TARGET=${1:-40503be}
REPO=/Users/anthonin/Developer/ml-project-2
B=$(mktemp -d)/dev.bundle
git -C $REPO bundle create $B e922293..development
scp -q $B kuma:acras/dev.bundle
ssh -o BatchMode=yes kuma "squeue -u \$USER -h | grep -q . && { echo 'a job is running: refusing to update'; exit 3; }; \
  cd ~/acras/repo && test -z \"\$(git status --porcelain --untracked-files=no)\" && \
  git fetch -q ~/acras/dev.bundle development && git merge -q --ff-only FETCH_HEAD && \
  git rev-parse --short HEAD && git diff --quiet e922293 HEAD -- pyproject.toml uv.lock && echo deps-unchanged && \
  .venv/bin/python -c 'import acras_v1.models.hardneg, acras_v1.research.airport; print(\"import ok\")'" 2>&1 | grep -v -E "SCITAS EPFL|Authorized use|scitas-doc"
