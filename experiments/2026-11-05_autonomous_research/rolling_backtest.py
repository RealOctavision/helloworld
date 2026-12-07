"""E7 fixed rolling-origin support replay: prepare before any model readout."""
from pathlib import Path
import argparse,importlib.util
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','run']);args=parser.parse_args()
    path=Path(__file__).resolve().parent/'rolling_backtest'/f'{args.stage}.py'
    spec=importlib.util.spec_from_file_location('e7_'+args.stage,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.main()
