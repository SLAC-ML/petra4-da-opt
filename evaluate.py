"""Standalone metric evaluation for a completed run.

Usage: python evaluate.py [checkpoint_dir]

Loads the trained surrogates from a completed run, finds the best feasible
solution, and evaluates it with the real physics oracle to compute DA area.
"""

import sys
from prepare import compute_metric

DEFAULT_CHECKPOINT_DIR = 'checkpoint'
DEFAULT_BOUNDS = [(-2.0, -1.4), (20, 50)]
DEFAULT_NPOINTS = [15, 15]
DEFAULT_AMPLITUDES = [1e-1, 1e-1]
DEFAULT_NTURNS = 500


def main():
    checkpoint_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CHECKPOINT_DIR

    metric = compute_metric(
        checkpoint_dir=checkpoint_dir,
        bounds=DEFAULT_BOUNDS,
        npoints=DEFAULT_NPOINTS,
        amplitudes=DEFAULT_AMPLITUDES,
        nturns=DEFAULT_NTURNS,
    )

    print(f"METRIC: {metric:.4f}")


if __name__ == '__main__':
    main()
