#!/bin/bash -l
# One-time setup on an SCC login node, run from the repo root:  bash scc/setup.sh
# Creates the virtual environment on project space and installs everything.
set -e
source scc/config.sh
if [ ! -d "$(dirname "$PROJ")" ]; then
  echo "$(dirname "$PROJ") does not exist. Check PROJ in scc/config.sh." >&2; exit 1
fi
mkdir -p "$PROJ"
touch "$PROJ/.write_test" && rm "$PROJ/.write_test"     # fails here if you cannot write to project space
module load "$PYTHON_MODULE"
[ -d "$PROJ/venv" ] || python -m venv "$PROJ/venv"
source "$PROJ/venv/bin/activate"
pip install --upgrade pip
# CUDA 12.6 build: the default wheel (CUDA 13) has no kernels for the V100 GPUs SCC often assigns
pip install torch --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
pip install -r requirements.txt
pip install -e .
source scc/env.sh
python -c "import torch, chess; print('torch', torch.__version__, '| python-chess', chess.__version__)"
pytest -q
echo "Setup complete. Environment: $PROJ/venv"
echo "GPU check (on a GPU node): qrsh -P <project> -l gpus=1 then: python -c 'import torch; print(torch.cuda.is_available())'"
