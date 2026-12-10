#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if ! python3 -c "import openvino" >/dev/null 2>&1; then
  cat >&2 <<'EOF'
OpenVINO Python bindings are missing.

Arch:
  sudo pacman -S openvino python-openvino openvino-intel-npu-plugin \
                 intel-npu-driver intel-npu-compiler python-numpy
  sudo reboot   # first-time NPU driver/firmware install

Then verify:
  python3 -c "import openvino as ov; print(ov.Core().available_devices)"
EOF
  exit 1
fi

echo "OpenVINO devices:"
python3 -c "import openvino as ov; print(' ', ov.Core().available_devices)"

python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --upgrade pip >/dev/null
.venv/bin/pip install -r requirements.txt

if ! .venv/bin/python -c "import openvino, numpy" >/dev/null 2>&1; then
  echo "The venv cannot see OpenVINO/numpy. Ensure --system-site-packages is used." >&2
  exit 1
fi

chmod +x run.sh install-service.sh 2>/dev/null || true

cat <<'EOF'

Setup complete. Next steps:

  ./.venv/bin/python fetch_model.py    # download ONNX + tokenizer (default: nomic)
  ./.venv/bin/python convert.py        # ONNX -> OpenVINO IR (512)
  ./.venv/bin/python make_buckets.py   # 128/256/512/1024
  ./run.sh                             # start on 127.0.0.1:8765
  ./install-service.sh                 # optional: systemd user service

If you already have an ONNX model:
  ./.venv/bin/python convert.py --onnx /path/to/model.onnx
EOF
