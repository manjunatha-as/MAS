#!/usr/bin/env bash
# Runs every remaining experiment in the right order. Put WSN-DS.csv in this folder first.
# Finished models in results/E1_models are skipped automatically, so you can stop and restart.
set -e
DATA=WSN-DS.csv
OUT=results
python wsn_experiments.py --data $DATA --out $OUT --exp E2 --tune-models MLP --tune-rows 100000 --trials 24   # tune the MLP only (keeps the other tuned settings)
python wsn_experiments.py --data $DATA --out $OUT --exp E2b      # choose HCSE configuration (tuning split only)
python wsn_experiments.py --data $DATA --out $OUT --exp E1       # main benchmark, 21 models x 5 folds (resumable)
python wsn_experiments.py --data $DATA --out $OUT --exp E1R,E1b,E9
python wsn_experiments.py --data $DATA --out $OUT --exp E3,E4,E5
python wsn_experiments.py --data $DATA --out $OUT --exp E6,E7,E8
echo "Done. Results are in the results folder."
