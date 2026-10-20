#!/bin/bash
cd /home/claude/research
python3 run_experiments.py > results/main.log 2>&1
python3 run_sweeps.py sweep > results/sweep.log 2>&1
python3 run_sweeps.py scaling > results/scaling.log 2>&1
echo ALLDONE >> results/main.log
