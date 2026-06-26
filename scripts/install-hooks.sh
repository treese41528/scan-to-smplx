#!/usr/bin/env bash
#
# Install the repo's git hooks into .git/hooks. Run once after cloning:
#   bash scripts/install-hooks.sh
#
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
src="$repo_root/scripts/pre-commit"
dst="$repo_root/.git/hooks/pre-commit"

if [ ! -f "$src" ]; then
    echo "Error: $src not found." >&2
    exit 1
fi

cp "$src" "$dst"
chmod +x "$dst"
echo "Installed pre-commit hook -> $dst"
echo "It blocks staged files >5 MB and known binary/asset extensions."
