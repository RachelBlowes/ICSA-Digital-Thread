"""Run cutting stock and visualization; defaults to the bundled R11 example."""
import argparse
from pathlib import Path

from cuttingstock_column import run
from visualize import render

ROOT = Path(__file__).resolve().parent


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example', choices=['R11-20ftAB', 'R38-20ftAB'], default='R11-20ftAB')
    parser.add_argument('--frame', type=Path)
    parser.add_argument('--tree', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--time-limit', type=float, default=300,
                        help='Seconds per integer master; LP/pricing are outside this limit')
    args = parser.parse_args()
    example = ROOT/'examples'/args.example
    args.frame = args.frame or example/'analyzed_frame.json'
    args.tree = args.tree or example/'milled_tree.json'
    args.out = args.out or example/'outputs'
    run(args.frame, args.tree, args.out, args.time_limit)
    render(args.frame, args.tree, args.out/'solutions_column_max_frames.json', args.out)
