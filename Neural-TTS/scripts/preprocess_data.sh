#!/usr/bin/env bash
set -e

if [ -z "$1" ]; then
  echo "Usage: $0 <target_dir>"
  exit 1
fi

TARGET_DIR="$1"
mkdir -p "$TARGET_DIR"
