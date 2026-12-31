#!/usr/bin/env bash
set -euo pipefail
cd /opt/recipe
# A hard power loss can leave rank PIDs from the old, private PID namespace.
# Retire those records only if no launcher holds the volume's exclusive lock.
if [[ -s .runtime/ranks ]]; then
  (
    flock -n 9 || { echo 'Another launcher owns the runtime volume.' >&2; exit 1; }
    for proc in /proc/[0-9]*/exe; do
      exe=$(readlink "$proc" || :)
      case "$exe" in
        */tensorfold-dsv41|*/tf-dsv41) echo 'A rank is still running.' >&2; exit 1 ;;
      esac
    done
    mv .runtime/ranks .runtime/ranks.previous
  ) 9>>.runtime/server.lock
fi
exec ./start.sh foreground
