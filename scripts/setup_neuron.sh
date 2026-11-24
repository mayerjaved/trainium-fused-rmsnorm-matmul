#!/usr/bin/env bash
# Install the Neuron SDK Python packages into ./.venv.
#
# Works on any Linux x86_64 box: WSL2 Ubuntu on Windows, GitHub Codespaces, a
# plain EC2 instance (simulator only), or a Trainium instance without the DLAMI.
# On a Neuron DLAMI, prefer the PyTorch venv it ships under /opt instead.
#
#   bash scripts/setup_neuron.sh
set -euo pipefail

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
  echo "The Neuron wheels are Linux x86_64 only (this is $(uname -s) $(uname -m))." >&2
  echo "Use WSL2 on a Windows PC, a Codespace, or an x86 EC2 instance. See docs/dev-environments.md." >&2
  exit 1
fi

PY="${PYTHON:-$(command -v python3.12 || command -v python3.11 || true)}"
if [[ -z "$PY" ]]; then
  echo "Need Python 3.11 or 3.12. On Ubuntu: sudo apt install python3.12-venv" >&2
  exit 1
fi

cd "$(dirname "$0")/.."
"$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-neuron.txt -r requirements-dev.txt
python -m pip install -e .

python -c "import nki; print('nki import OK')"
mkdir -p env
pip freeze > "env/pip-freeze-$(hostname)-$(date +%Y%m%d).txt"
echo "Done. Next: source .venv/bin/activate && python scripts/smoke_simulator.py"
