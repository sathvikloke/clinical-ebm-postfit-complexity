#!/usr/bin/env python3

import argparse

from ecg_smart_nested_analysis_v7.pipeline import CONFIG, freeze, run

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['freeze', 'run'])
    parser.add_argument('--config', default=str(CONFIG))
    args = parser.parse_args()
    {'freeze': freeze, 'run': run}[args.command](args.config)
