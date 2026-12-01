@echo off
REM Runs every remaining experiment in the right order. Put WSN-DS.csv in this folder first.
REM Finished models in results/E1_models are skipped automatically, so you can stop and restart.

set DATA=WSN-DS.csv
set OUT=results
python wsn_experiments.py --data %DATA% --out %OUT% --exp E2 --tune-models MLP --tune-rows 100000 --trials 24
python wsn_experiments.py --data %DATA% --out %OUT% --exp E2b
python wsn_experiments.py --data %DATA% --out %OUT% --exp E1 
python wsn_experiments.py --data %DATA% --out %OUT% --exp E1R,E1b,E9
python wsn_experiments.py --data %DATA% --out %OUT% --exp E3,E4,E5
python wsn_experiments.py --data %DATA% --out %OUT% --exp E6,E7,E8
echo "Done. Send me the whole results folder (zip it)."
