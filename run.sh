#!/usr/bin/env bash
set -e
if [ -z "${NODE_BIN:-}" ]; then
  if [ -x "$HOME/.local/node-v22/bin/node" ]; then
    NODE_BIN="$HOME/.local/node-v22/bin/node"
  else
    NODE_BIN="node"
  fi
fi
exec "$NODE_BIN" "$(cd "$(dirname "$0")" && pwd)/index.mjs" "$@"
