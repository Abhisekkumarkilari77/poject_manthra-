#!/bin/sh
# Commit this folder, and nothing else, on top of origin/2000-label and push it. The checked-out branch is not touched.
# usage: bash 2000_label/publish.sh "commit message"
set -e
[ -n "$1" ] || { echo 'usage: publish.sh "commit message"'; exit 1; }
cd "$(git rev-parse --show-toplevel)"
git fetch -q origin 2000-label
parent=$(git rev-parse origin/2000-label)
GIT_INDEX_FILE="$(git rev-parse --absolute-git-dir)/index-2000-label"
export GIT_INDEX_FILE
trap 'rm -f "$GIT_INDEX_FILE"' EXIT
git read-tree "$parent"
git add -f -A -- 2000_label ':(exclude)2000_label/data' ':(exclude,glob)2000_label/**/__pycache__/**' ':(exclude,glob)2000_label/**/.pytest_cache/**'
tree=$(git write-tree)
[ "$tree" != "$(git rev-parse "$parent^{tree}")" ] || { echo "nothing to publish"; exit 0; }
commit=$(printf '%s\n\nCo-Authored-By: Claude Sonnet 5.6 <noreply@anthropic.com>\n' "$1" | git commit-tree "$tree" -p "$parent")
git push -q origin "$commit:refs/heads/2000-label"
git update-ref refs/heads/2000-label "$commit"
echo "pushed $commit to 2000-label"
