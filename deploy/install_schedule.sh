#!/bin/bash
# Install the nightly launchd job for THIS checkout.
#
# The plist is generated rather than committed: it needs absolute paths, which
# differ per machine and would otherwise leak whoever's home directory into the
# repo. Run this once; re-run it if you move the project.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LABEL="local.$(whoami).personalprofilepodcast"
DEST="$HOME/Library/LaunchAgents/$LABEL.plist"

sed -e "s|__PROJECT_ROOT__|$ROOT|g" -e "s|__LABEL__|$LABEL|g" \
    "$ROOT/deploy/launchd.plist.template" > "$DEST"
plutil -lint "$DEST" >/dev/null

launchctl unload "$DEST" 2>/dev/null || true
launchctl load "$DEST"
echo "installed: $DEST"
echo "runs nightly at 21:00; guards decide whether it proceeds"
echo "remove with: launchctl unload '$DEST' && rm '$DEST'"
