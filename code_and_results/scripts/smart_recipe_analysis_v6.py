#!/usr/bin/env python3

import argparse

from ecg_smart_recipe_analysis_v6.pipeline import freeze, run

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['freeze', 'run'])
    args = parser.parse_args()
    {'freeze': freeze, 'run': run}[args.command]()
