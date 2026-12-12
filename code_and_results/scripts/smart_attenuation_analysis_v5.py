#!/usr/bin/env python3

import argparse
from ecg_smart_attenuation_analysis_v5.pipeline import freeze,run
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['freeze','run']);a=p.parse_args()
    {'freeze':freeze,'run':run}[a.command]()
