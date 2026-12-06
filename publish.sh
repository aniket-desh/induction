#!/usr/bin/env bash
# Export code, figures and write-ups of induction/ to the public repo github.com/aniket-desh/induction.
#
#   bash induction/publish.sh            # from /workspace/persistence; commits, and pushes if push access works
#
# The export is taken from the committed HEAD of the persistence repo (git archive), so half-written files in the
# working tree never leave. It mirrors: *.py, *.sh, *.md, *.png, *.pdf, requirements.txt and *.json under 1 MB.
# It leaves out, because the target is world-readable: coordination/, status/ and HANDOFF.md (session handoffs,
# spend notes), refs/ (a paper PDF), motivation/ (a chat screenshot), BRIEF.md (names collaborators and their
# unpublished observation), zulip_reply.md, logs, *.txt, and arrays (*.npz, *.npy, *.jsonl, *.tsv, runs/), except the
# two prompt manifests (results/pythia/manifest/, experiments/llama-demos/manifest/; about 20 MB), which the runners read.
set -euo pipefail
SRC=/workspace/persistence
DST=/workspace/induction-public
REMOTE=https://github.com/aniket-desh/induction.git

mkdir -p "$DST"
if [ ! -d "$DST/.git" ]; then
  git -C "$DST" init -q -b main; git -C "$DST" remote add origin "$REMOTE"
  # GitHub's no-reply address: commits are attributed to the account without publishing a personal email
  git -C "$DST" config user.name aniket-desh; git -C "$DST" config user.email aniket-desh@users.noreply.github.com
fi
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
mkdir "$TMP/src" "$TMP/out"
git -C "$SRC" archive HEAD induction | tar -x -C "$TMP/src"
EX=(--exclude='/coordination/' --exclude='/status/' --exclude='/refs/' --exclude='/motivation/' --exclude='/runs/'
    --exclude='/HANDOFF.md' --exclude='/BRIEF.md' --exclude='/zulip_reply.md' --exclude='__pycache__/')
# text: code, write-ups, small JSON (1 MB limit); figures: no size limit
rsync -a --prune-empty-dirs --max-size=1m "${EX[@]}" --include='*/' --include='*.py' --include='*.sh' --include='*.md' \
  --include='requirements.txt' --include='*.json' --exclude='*' "$TMP/src/induction/" "$TMP/out/"
rsync -a --prune-empty-dirs "${EX[@]}" --include='*/' --include='*.png' --include='*.pdf' --exclude='*' \
  "$TMP/src/induction/" "$TMP/out/"
# prompt manifests (token pools and prompt families the runners read), so the code runs from a clone
rsync -a --prune-empty-dirs --include='*/' --include='/results/pythia/manifest/*' \
  --include='/experiments/llama-demos/manifest/*' --exclude='*' "$TMP/src/induction/" "$TMP/out/"
rsync -a --delete --exclude='/.git/' "$TMP/out/" "$DST/"

cd "$DST"
git add -A
if git diff --cached --quiet; then echo "publish: nothing new"; else
  git commit -q -m "Sync from persistence@$(git -C "$SRC" rev-parse --short HEAD): $(git -C "$SRC" log -1 --format=%s)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>"
  echo "publish: committed $(git rev-parse --short HEAD), $(git ls-files | wc -l) files"
fi
if GIT_TERMINAL_PROMPT=0 git push -q -u origin main 2>/dev/null; then echo "publish: pushed"; else
  echo "publish: NOT pushed (no push access from this machine); the commit is ready in $DST"; fi
