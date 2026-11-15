#!/bin/bash
# Submit groups of experiments from the plan.  Usage:  bash scc/submit.sh <project> <stage>
#   checkpoint  board CNN + LSTM on the 1200 band (Nov 17 results)
#   exp1        remaining Experiment 1 models (MLP, GRU, hybrid) on 1200, plus the main models on 2200
#   context     context-length sweep (hybrid k = 0..32, LSTM k = 8..32)
#   sizes       model-size and training-data-size sweeps
#   exp2        best architecture on both bands with the same number of games (set BEST and GAMES)
#   transformer optional Transformer run
# Each line is one GPU job. Resubmitting a stage resumes unfinished runs.
set -e
P=${1:?project name, e.g. ds340}; STAGE=${2:?stage}
BEST=${BEST:-hybrid}          # architecture used for Experiment 2
GAMES=${GAMES:-}              # training games per band for Experiment 2 (the 2200 band's train size)
q() { echo "qsub $*"; qsub -P "$P" scc/train.qsub "$@"; }
case $STAGE in
  checkpoint)
    q configs/board_cnn.yaml; q configs/lstm.yaml ;;
  exp1)
    q configs/board_mlp.yaml; q configs/gru.yaml; q configs/hybrid.yaml
    for m in board_cnn lstm hybrid; do q configs/$m.yaml --set data.band=2200 --set name=${m}_2200; done ;;
  context)
    for k in 0 1 2 4 8 16 32; do q configs/hybrid.yaml --set batch.context_k=$k --set batch.size=1024 --set name=hybrid_k$k; done
    for k in 8 16 32; do q configs/lstm.yaml --set batch.context_k=$k --set batch.size=1024 --set name=lstm_k$k; done ;;
  sizes)
    for h in 256 512 1024; do for l in 1 2 3; do
      q configs/lstm.yaml --set model.hidden=$h --set model.layers=$l --set data.max_train_games=50000 --set name=lstm_h${h}_l$l
    done; done
    for n in 10000 30000 100000; do for m in lstm hybrid board_cnn; do
      q configs/$m.yaml --set data.max_train_games=$n --set name=${m}_n$n
    done; done ;;
  exp2)
    [ -n "$GAMES" ] || { echo "Set GAMES to the 2200 band's training-set size, e.g. GAMES=250000 bash scc/submit.sh $P exp2"; exit 1; }
    for b in 1200 2200; do q configs/$BEST.yaml --set data.band=$b --set data.max_train_games=$GAMES --set name=exp2_${BEST}_$b; done ;;
  transformer)
    q configs/transformer.yaml ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
