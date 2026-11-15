# Source this at the top of every job:  source scc/env.sh
# First time only, on an SCC login node, from the repo root:  bash scc/setup.sh
export PROJ=${PROJ:-/projectnb/ds340/chess-lstm}   # project space (not your home directory)
PYTHON_MODULE=${PYTHON_MODULE:-python3/3.10.12}    # see `module avail python3`

if [ ! -d "$(dirname "$PROJ")" ]; then
  echo "env.sh: $(dirname "$PROJ") does not exist. Check the project name in scc/env.sh." >&2; return 1 2>/dev/null || exit 1
fi
module load "$PYTHON_MODULE" || { echo "env.sh: could not load $PYTHON_MODULE" >&2; return 1 2>/dev/null || exit 1; }
if [ ! -f "$PROJ/venv/bin/activate" ]; then
  echo "env.sh: no virtual environment at $PROJ/venv. Run: bash scc/setup.sh" >&2; return 1 2>/dev/null || exit 1
fi
source "$PROJ/venv/bin/activate"
mkdir -p "$PROJ/data" "$PROJ/runs" "$PROJ/figures" logs
# Keep data, runs and figures on project space, linked into the repo.
for d in data runs figures; do
  [ -e "$d" ] || ln -s "$PROJ/$d" "$d"
done
