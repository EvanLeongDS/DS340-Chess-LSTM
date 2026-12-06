#!/bin/bash
# Submit groups of experiments from the plan.  Usage:  bash scc/submit.sh <project> <stage>
#   checkpoint  board CNN + LSTM on the 1200 band (Nov 17 results)
#   exp1        remaining Experiment 1 models (MLP, GRU, hybrid) on 1200, plus the main models on 2200
#   context     context-length sweep (hybrid k = 0..32, LSTM k = 8..32)
#   sizes       model-size, embedding-size and training-data-size sweeps
#   transformer Transformer run (third sequence architecture)
#   shuffle     shuffle ablation on the whole-game history models; waits for training jobs to end
#   final       every table and figure into results/final/; waits for all other jobs to end
#   rest        sizes + transformer + shuffle + final: everything still open after the context sweep
#   exp2        optional: best architecture retrained on both bands with a set number of games
#               (set BEST and GAMES). Experiment 2 normally uses the existing runs: scc/exp2.qsub
# Each training line is one GPU job. Resubmitting a stage resumes unfinished runs.
set -e
P=${1:?project name, e.g. ds340}; STAGE=${2:?stage}
BEST=${BEST:-hybrid}          # architecture used for the optional exp2 stage
GAMES=${GAMES:-}              # training games per band for the optional exp2 stage
HOLD=${HOLD:-}                # job names the training jobs wait for, e.g. HOLD=chess_parse
q() { echo "qsub $*"; qsub -P "$P" ${HOLD:+-hold_jid "$HOLD"} scc/train.qsub "$@"; }
stage() {
  case $1 in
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
      for e in 64 128 512; do   # embedding 256 is lstm_h512_l2
        q configs/lstm.yaml --set model.emb=$e --set data.max_train_games=50000 --set name=lstm_e$e
      done
      for n in 10000 30000 100000; do for m in lstm hybrid board_cnn; do
        q configs/$m.yaml --set data.max_train_games=$n --set name=${m}_n$n
      done; done ;;
    transformer)
      q configs/transformer.yaml ;;
    shuffle)   # starts once no training job is queued or running
      echo "qsub scc/shuffle.qsub (held until training jobs end)"
      qsub -P "$P" -hold_jid chess_train scc/shuffle.qsub ;;
    final)     # starts once every other job of this project has ended
      echo "qsub scc/final.qsub (held until all other jobs end)"
      qsub -P "$P" -hold_jid chess_train,chess_shuffle,chess_exp2,chess_report scc/final.qsub --project "$P" ;;
    rest)
      stage sizes; stage transformer; stage shuffle; stage final ;;
    exp2)
      [ -n "$GAMES" ] || { echo "Set GAMES to the 2200 band's training-set size, e.g. GAMES=250000 bash scc/submit.sh $P exp2"; exit 1; }
      for b in 1200 2200; do q configs/$BEST.yaml --set data.band=$b --set data.max_train_games=$GAMES --set name=exp2_${BEST}_$b; done ;;
    *) echo "unknown stage $1"; exit 1 ;;
  esac
}
stage "$STAGE"
