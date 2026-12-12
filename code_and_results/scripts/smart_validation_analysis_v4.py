#!/usr/bin/env python3

import argparse
import os
import sys
from pathlib import Path

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ecg_smart_analysis_v4.pipeline import freeze, run, inspect_inputs, OUT, read

p=argparse.ArgumentParser()
p.add_argument('command',choices=['intake','freeze','run','status'])
a=p.parse_args()
if a.command=='freeze':freeze()
elif a.command=='run':run()
elif a.command=='intake':print(inspect_inputs())
else:
    for name in ('completion.json','progress.json','ANALYSIS_FREEZE.json'):
        if (OUT/name).exists():
            print(read(OUT/name));break
