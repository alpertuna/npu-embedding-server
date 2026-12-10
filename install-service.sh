#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

SERVICE="npu-embed.service"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
UNIT="$UNIT_DIR/$SERVICE"
TEMPLATE="deploy/npu-embed.service.in"

if [[ "${1:-}" == "--uninstall" ]]; then
  systemctl --user stop "$SERVICE" 2>/dev/null || true
  systemctl --user disable "$SERVICE" 2>/dev/null || true
  rm -f "$UNIT"
  systemctl --user daemon-reload 2>/dev/null || true
  echo "Removed $SERVICE"
  exit 0
fi

if [[ ! -x .venv/bin/python ]]; then
  echo "Missing .venv. Run ./setup.sh first." >&2
  exit 1
fi
if [[ ! -f "$TEMPLATE" ]]; then
  echo "Missing $TEMPLATE" >&2
  exit 1
fi

mkdir -p "$UNIT_DIR"
sed "s#__PROJECT_DIR__#$PWD#g" "$TEMPLATE" > "$UNIT"
chmod +x run.sh
systemctl --user daemon-reload
systemctl --user enable "$SERVICE"
systemctl --user restart "$SERVICE"

echo "Installed $UNIT"
echo
systemctl --user --no-pager status "$SERVICE" | head -12
