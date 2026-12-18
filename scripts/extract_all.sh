#!/bin/bash
# Run every feature extraction one after another (one GPU job at a time, max 3 CPU workers).
# Waits for each dataset's download to finish (its selected_*.csv appears when done).
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
wait_for() { while [ ! -f "$1" ]; do sleep 30; done; }
run() { $PY -u -m voiceguard.extract "$@" 2>&1 | grep --line-buffered -vE "Warning|warn|symlink|UNEXPECTED|Loading weights|^Key|^---|^Notes|can be ignored|project_|quantizer|^$|LOAD REPORT"; }
R=data/raw
wait_for $R/in_the_wild/selected.csv
run itw clean
for c in clean landline mobile mobile_noisy; do run itw $c --subset; done
wait_for $R/asvspoof2019/selected_train.csv
run asv19_train clean
run asv19_train aug
wait_for $R/asvspoof2019/selected_dev.csv
run asv19_dev clean
run asv19_dev aug
wait_for $R/asvspoof2019/selected_eval.csv
run asv19_eval clean
for c in clean landline mobile mobile_noisy; do run asv19_eval $c --subset; done
# the silence-shortcut experiment: same data without trimming silence
run asv19_train clean --notrim
run asv19_dev clean --notrim
run asv19_eval clean --notrim
run itw clean --notrim
echo ALL DONE
