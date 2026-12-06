#!/usr/bin/env bash
# Export code, figures and write-ups of induction/ to the public repo github.com/aniket-desh/induction.
#
#   bash induction/publish.sh            # from /workspace/persistence; commits, and pushes if push access works
#
# The export is taken from the committed HEAD of the persistence repo (git archive), so half-written files in the
# working tree never leave. It mirrors: *.py, *.sh, *.md, *.png, *.pdf, requirements.txt and *.json under 1 MB.
# It leaves out, because the target is world-readable: coordination/, status/ and HANDOFF.md (session handoffs,
# spend notes), refs/ (a paper PDF), motivation/ (a chat screenshot), BRIEF.md (names collaborators and their
# unpublished observation), zulip_reply.md, logs, *.txt, and all arrays (*.npz, *.npy, *.jsonl, *.tsv, runs/).
set -euo pipefail
SRC=/workspace/persistence
DST=/workspace/induction-public
REMOTE=https://github.com/aniket-desh/induction.git

mkdir -p "$DST"
[ -d "$DST/.git" ] || { git -C "$DST" init -q -b main; git -C "$DST" remote add origin "$REMOTE"; }
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
git -C "$SRC" archive HEAD induction | tar -x -C "$TMP"

rsync -a --delete --prune-empty-dirs --max-size=1m --exclude='.git/' \
  --exclude='/coordination/' --exclude='/status/' --exclude='/refs/' --exclude='/motivation/' --exclude='/runs/' \
  --exclude='/HANDOFF.md' --exclude='/BRIEF.md' --exclude='/zulip_reply.md' --exclude='__pycache__/' \
  --include='*/' --include='*.py' --include='*.sh' --include='*.md' --include='requirements.txt' --include='*.json' \
  --exclude='*' "$TMP/induction/" "$DST/"
# figures have no size limit
rsync -a --delete --prune-empty-dirs --exclude='.git/' --exclude='/refs/' --exclude='/motivation/' \
  --include='*/' --include='*.png' --include='*.pdf' --exclude='*' "$TMP/induction/" "$DST/"

cd "$DST"
git add -A
if git diff --cached --quiet; then echo "publish: nothing new"; else
  git commit -q -m "Sync from persistence@$(git -C "$SRC" rev-parse --short HEAD): $(git -C "$SRC" log -1 --format=%s)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>"
  echo "publish: committed $(git rev-parse --short HEAD), $(git ls-files | wc -l) files"
fi
if GIT_TERMINAL_PROMPT=0 git push -q -u origin main 2>/dev/null; then echo "publish: pushed"; else
  echo "publish: NOT pushed (no push access from this machine); the commit is ready in $DST"; fi
