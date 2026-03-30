"""PETRA-4 Booster DA Optimization -- Trainable File.

This is the ONLY file that agents should modify. It defines hyperparameters,
the optimization algorithm, and the run configuration.

Usage: python train.py
"""

import numpy as np
from scipy.optimize import minimize
from typing import List, Callable

from mpbax.core.engine import Engine
from mpbax.core.algorithm import BaseAlgorithm

from prepare import (
    make_fn_chrom, make_fn_DA,
    make_generator_chrom, make_generator_DA,
    build_radial_xy_grid, broadcast_concat,
    get_boundary, boundary_area,
    compute_metric,
)

# ============================================================================
# HYPERPARAMETERS (modify these)
# ============================================================================

NTURNS = 500                   # Tracking turns for DA evaluation
GRID_NPOINTS = [15, 15]        # DA grid resolution for Algorithm.propose
GRID_AMPLITUDES = [1e-1, 1e-1] # DA grid amplitude range (m)
N_INITIAL_CHROM = 200          # Initial chromaticity samples
N_INITIAL_DA = 200             # Initial DA samples
N_NEUR = 400                   # Neural network hidden layer size
EPOCHS = 80                    # Initial training epochs
EPOCHS_ITER = 8                # Per-loop finetuning epochs
DROPOUT = 0.0                  # Neural network dropout
LR = 1e-4                      # Learning rate
COBYLA_MAX_ITER = 200          # COBYLA optimizer iterations
N_PROPOSE_CHROM = 15           # Chromaticity candidates per loop
N_PROPOSE_DA = 30              # DA candidates per loop
MAX_LOOPS = 30                 # Total optimization loops
THRESHOLD = 0.95               # Survival threshold for DA boundary
SELECT_RANGE = [0.1, 0.95]     # DA prediction range for candidate selection
BOUNDS = [(-2.0, -1.4), (20, 50)]  # Sextupole parameter bounds [DBA_k2, SF_h]
SEED = 42                      # Random seed
MAX_WORKERS = None             # Max parallel workers (None = all cores)
WEIGHT_NEW_DATA = 10.0         # Weight multiplier for new loop data
EARLY_STOP_PATIENCE = 10       # Early stopping patience


# ============================================================================
# Algorithm
# ============================================================================

class Algorithm(BaseAlgorithm):
    """PETRA-4 booster ring DA optimization algorithm.

    Uses COBYLA on trained surrogates to propose candidates that maximize
    DA area subject to chromaticity feasibility constraints (Qx >= 0, Qy >= 0).
    """

    def __init__(self, n_propose: List[int], threshold: float = 0.95,
                 select_range: List[float] = [0.1, 0.95],
                 bounds=[(-5, 0), (0, 180)],
                 max_iter: int = 200, seed: int = 42,
                 grid_npoints=[15, 15], grid_amplitudes=[1e-1, 1e-1]):

        self.n_propose = n_propose
        self.threshold = threshold
        self.select_range = select_range
        self.bounds = bounds
        self.max_iter = max_iter
        self.seed = seed
        self.grid_npoints = grid_npoints
        self.grid_amplitudes = grid_amplitudes

    def propose(self, fn_pred_list: List[Callable[[np.ndarray], np.ndarray]]) -> List[np.ndarray]:
        """Propose candidates for chrom and DA oracles."""
        assert len(fn_pred_list) == 2

        fn_obj1 = fn_pred_list[0]  # chrom predictor
        _fn_DA = fn_pred_list[1]   # DA predictor

        config_xy, grid_xy = build_radial_xy_grid(
            npoints=self.grid_npoints,
            amplitudes=self.grid_amplitudes,
            shift_zero=1.0e-6,
        )

        def fn_obj2(X):
            """Compute DA area (mm^2) from surrogate predictions."""
            n = X.shape[0]
            m = grid_xy.grid.shape[1]

            _X = broadcast_concat(X, grid_xy.grid.T)
            _Y = _fn_DA(_X)

            Y = []
            for i in range(n):
                _b = get_boundary(_Y[i * m:(i + 1) * m], grid_xy, config_xy, self.threshold)
                area = boundary_area(_b.T) * 1e6
                Y.append(area)
            Y = np.array(Y).reshape(-1, 1)
            return Y

        # Evaluation caches
        history = {"x": [], "obj": [], "constr": []}
        eval_cache_obj1 = {}
        eval_cache_obj2 = {}

        def cached_fn_obj1(x):
            key = tuple(x)
            if key not in eval_cache_obj1:
                eval_cache_obj1[key] = fn_obj1(x.reshape(1, -1))[0]
            return eval_cache_obj1[key]

        def cached_fn_obj2(x):
            key = tuple(x)
            if key not in eval_cache_obj2:
                eval_cache_obj2[key] = fn_obj2(x.reshape(1, -1))[0, 0]
            return eval_cache_obj2[key]

        def record(x):
            obj_val = cached_fn_obj2(x)
            constr_vals = cached_fn_obj1(x)
            history["x"].append(x.copy())
            history["obj"].append(obj_val)
            history["constr"].append(constr_vals.copy())

        def obj_scalar(x):
            record(x)
            return -cached_fn_obj2(x)

        def constr_0(x):
            return cached_fn_obj1(x)[0]

        def constr_1(x):
            return cached_fn_obj1(x)[1]

        constraints = [
            {"type": "ineq", "fun": constr_0},
            {"type": "ineq", "fun": constr_1},
        ]

        bounds = self.bounds
        x0 = np.array([-1.7, 35.0])

        res = minimize(
            obj_scalar, x0, method="COBYLA",
            constraints=constraints,
            options={"maxiter": self.max_iter, "rhobeg": 1.0, "tol": 1e-4},
        )

        # Extract top feasible solutions
        def get_top_fraction(history, frac=0.10):
            X = np.array(history["x"])
            Y = np.array(history["obj"])
            C = np.array(history["constr"])

            feasible = np.all(C >= 0, axis=1)
            X_f = X[feasible]
            Y_f = Y[feasible]

            if len(Y_f) == 0:
                print("No feasible samples found.")
                return None

            order = np.argsort(-Y_f)
            k = max(1, int(len(Y_f) * frac))
            return X_f[order[:k]], Y_f[order[:k]]

        n_tot = len(history["x"])
        frac = self.n_propose[0] / n_tot if n_tot > 0 else 1.0
        if frac > 1:
            print(f"Number of evaluated configs ({n_tot}) < {self.n_propose[0]}, taking all for chrom")
        frac = min(frac, 1.0)

        result = get_top_fraction(history, frac=frac)
        if result is None:
            # Fallback: return random samples
            rng = np.random.default_rng(self.seed)
            X_chrom = rng.uniform(
                [bounds[0][0], bounds[1][0]],
                [bounds[0][1], bounds[1][1]],
                size=(self.n_propose[0], 2),
            )
            X_DA = np.hstack([
                X_chrom[:self.n_propose[1] if self.n_propose[1] <= self.n_propose[0] else self.n_propose[0]],
                grid_xy.grid.T[:self.n_propose[1] if self.n_propose[1] <= grid_xy.grid.shape[1] else grid_xy.grid.shape[1]],
            ])
            return [X_chrom, X_DA]

        top_X, _ = result
        X_chrom = top_X

        X_DA = broadcast_concat(top_X, grid_xy.grid.T)
        Y_DA = _fn_DA(X_DA).flatten()
        select_indices = (Y_DA >= self.select_range[0]) & (Y_DA <= self.select_range[1])
        ratio = select_indices.sum() / len(select_indices)
        print(f"Selection ratio: {ratio:.4f}")
        X_DA = X_DA[select_indices]
        n_sel = self.n_propose[1]
        if X_DA.shape[0] < n_sel:
            print(f"Number of valid points ({X_DA.shape[0]}) < {self.n_propose[1]}, taking all for DA")
            n_sel = X_DA.shape[0]

        rng = np.random.default_rng(self.seed)
        indices = rng.choice(X_DA.shape[0], size=n_sel, replace=False)
        X_DA = X_DA[indices]

        return [X_chrom, X_DA]


# ============================================================================
# Config Builder
# ============================================================================

def build_config(checkpoint_dir='checkpoint'):
    """Build mpBAX config dict from hyperparameters."""
    fn_chrom = make_fn_chrom(max_workers=MAX_WORKERS)
    fn_DA = make_fn_DA(nturns=NTURNS, max_workers=MAX_WORKERS)
    gen_chrom = make_generator_chrom()
    gen_DA = make_generator_DA(npoints=GRID_NPOINTS, amplitudes=GRID_AMPLITUDES)

    config = {
        'seed': SEED,
        'max_loops': MAX_LOOPS,
        'checkpoint': {
            'dir': checkpoint_dir,
            'freq': 1,
        },
        'training': {
            'mode': 'finetune',
            'checkpoint_mode': 'both',
        },
        'oracles': [{
            'name': 'chrom',
            'function': {'class': fn_chrom},
            'generate': {
                'class': gen_chrom,
                'params': {
                    'n': N_INITIAL_CHROM,
                    'bounds': BOUNDS,
                },
            },
            'model': {
                'class': 'DANetModel',
                'params': {
                    'input_dim': 2,
                    'epochs': EPOCHS,
                    'epochs_iter': EPOCHS_ITER,
                    'n_neur': N_NEUR,
                    'dropout': DROPOUT,
                    'lr': LR,
                    'early_stop_patience': EARLY_STOP_PATIENCE,
                    'weight_new_data': WEIGHT_NEW_DATA,
                },
            },
        }, {
            'name': 'DA',
            'function': {'class': fn_DA},
            'generate': {
                'class': gen_DA,
                'params': {
                    'n': N_INITIAL_DA,
                    'bounds': BOUNDS,
                },
            },
            'model': {
                'class': 'DANetModel',
                'params': {
                    'input_dim': 4,
                    'epochs': EPOCHS,
                    'epochs_iter': EPOCHS_ITER,
                    'n_neur': N_NEUR,
                    'dropout': DROPOUT,
                    'sigmoid_dims': True,
                    'lr': LR,
                    'early_stop_patience': EARLY_STOP_PATIENCE,
                    'weight_new_data': WEIGHT_NEW_DATA,
                },
            },
        }],
        'algorithm': {
            'class': Algorithm,
            'params': {
                'n_propose': [N_PROPOSE_CHROM, N_PROPOSE_DA],
                'threshold': THRESHOLD,
                'select_range': SELECT_RANGE,
                'bounds': BOUNDS,
                'max_iter': COBYLA_MAX_ITER,
                'seed': SEED,
                'grid_npoints': GRID_NPOINTS,
                'grid_amplitudes': GRID_AMPLITUDES,
            },
        },
    }
    return config


# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    import time
    import argparse

    parser = argparse.ArgumentParser(description='PETRA-4 booster DA optimization')
    parser.add_argument('--max-loops', type=int, default=None,
                        help=f'Override MAX_LOOPS (default: {MAX_LOOPS})')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoint',
                        help='Checkpoint directory (default: checkpoint)')
    args = parser.parse_args()

    if args.max_loops is not None:
        MAX_LOOPS = args.max_loops

    start = time.time()

    config = build_config(checkpoint_dir=args.checkpoint_dir)
    engine = Engine(config)
    engine.run()

    elapsed_run = time.time() - start
    print(f"\nOptimization completed in {elapsed_run:.1f}s")

    # Compute metric: DA area of best feasible solution
    metric = compute_metric(
        checkpoint_dir=args.checkpoint_dir,
        bounds=BOUNDS,
        npoints=GRID_NPOINTS,
        amplitudes=GRID_AMPLITUDES,
        nturns=NTURNS,
        max_workers=MAX_WORKERS,
        cobyla_max_iter=COBYLA_MAX_ITER,
    )

    elapsed_total = time.time() - start
    print(f"Total time: {elapsed_total:.1f}s")
    print(f"METRIC: {metric:.4f}")
