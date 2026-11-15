# Settings shared by scc/env.sh and scc/setup.sh. Override by exporting before running.
# Each teammate gets their own copy of the data and runs under their student folder.
export PROJ=${PROJ:-/projectnb/ds340/students/$USER/chess-lstm}
export PYTHON_MODULE=${PYTHON_MODULE:-python3/3.10.12}    # see `module avail python3`
