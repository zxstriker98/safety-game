#!/usr/bin/env bash
# Build the UI, then compile the game to C with Nuitka as a native macOS app.
# Output: build/CovertChannel.app (compiled C plus the static UI in safety_game/web).
# The bundle is named after the entry script, CovertChannel.py.
# pywebview is bundled by Nuitka's pywebview plugin; forcing --include-package=webview
# conflicts with the plugin dropping webview.platforms.android.
set -euo pipefail
cd "$(dirname "$0")/.."
(cd ui && npm run build)
rm -rf build/CovertChannel.app build/CovertChannel.dist
uv run python -m nuitka \
  --mode=app \
  --include-package=safety_game \
  --include-package=langfuse \
  --include-package=pydantic \
  --include-data-dir=safety_game/web=safety_game/web \
  --macos-app-name="Covert Channel" \
  --output-filename=CovertChannel \
  --output-dir=build \
  --assume-yes-for-downloads \
  --user-package-configuration-file=scripts/nuitka-package.config.yml \
  --lto=no \
  CovertChannel.py
