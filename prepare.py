"""Fixed infrastructure for PETRA-4 booster DA optimization.

Contains the lattice definition, oracle functions, utility functions,
generators, and metric computation. This file is NOT modified by agents.
"""

import numpy as np
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import pi

import at
from at.acceptance.boundary import (
    GridMode,
    grid_configuration,
    get_parts,
    get_grid_boundary,
)

from pyDOE import lhs

from mpbax.utils import load_models_for_analysis


# ============================================================================
# Lattice Definition
# ============================================================================

def make_ring():

    brho = 6.0/0.299792458

    bd_angle = 9.0*pi/180.
    bh_angle = 4.5*pi/180.

    DBA = at.Dipole("DBA", length=2.70, bending_angle=bd_angle, k=-0.2086528633,e1=bd_angle/2, e2=bd_angle/2, MaxOrder=2)

    DBB = at.Dipole("DBB",length=1.350, bending_angle=bh_angle)


    DQA = at.Quadrupole("DQA", length=0.416)
    DQB = at.Quadrupole("DQB", length=0.323)

    DSA = at.Sextupole("DSA",length=0.090)

    RFC =  at.RFCavity("RFC",length=1.800, voltage=1.0, frequency = 500.e6, harmonic_number=528, energy=6.0)
    RFC_spare = at.RFCavity("RFC_Spare",length=1.800, voltage=1.0, frequency = 500.e6, harmonic_number=528, energy=6.0)

    RFCH = at.RFCavity("RFCH",length=RFC.Length/2, voltage=1.0, frequency = 500.e6, harmonic_number=528, energy=6.0)
    RF_Dummy = at.Drift("RF_Dummy",length=RFC.Length,  voltage=1.0, frequency = 500.e6, harmonic_number=528, energy=6.0)


    BD = DBA
    BH = DBB


    QF =  at.Quadrupole("QF",length=0.416, k= 1.836013915)
    QF1H = at.Quadrupole("QF1H",length=0.416/2., k= 1.836013915)

    QD0 = at.Quadrupole("QD0",length=0.323, k =-0.6221322381 )

    Q1 = at.Quadrupole("Q1",length=0.323, k =-1.660479926 )
    Q2 =  at.Quadrupole("Q2",length=0.416, k= 1.763459954)
    Q3 = at.Quadrupole("Q3",length=0.323, k =-0.5309979643 )

    SF = at.Sextupole("SF",length=0.090, h=65.95488558)
    SD = at.Sextupole("SD",length=0.090, h=0)

    BPM = at.Monitor("BPM",length=0.000)

    CXY = at.Drift("CXY",length=0.100)


    D_01=at.Drift("D_01",length= 0.406766777982241 + 0.033 + 0.0385)
    D_01b=at.Drift("D_01b",length= 0.100 + 0.033 + 0.05)
    D_01c=at.Drift("D_01c",length= D_01.Length - D_01b.Length - CXY.Length)
    D_02=at.Drift("D_02",length= 2.153219936441299 + 0.0385 + 0.094)
    D_02a=at.Drift("D_01",length= 0.500 + 0.0385 + 0.027)
    D_02c=at.Drift("D_01",length= 0.2265 + 0.094)
    D_02b=at.Drift("D_01",length= D_02.Length - D_02a.Length - SF.Length - BPM.Length - D_02c.Length)
    D_02d=at.Drift("D_01",length= D_02.Length - D_02a.Length - SF.Length - D_02c.Length)


    D_03=at.Drift("D_03",length = 0.336509890008395 + 0.094 + 0.0385)
    D_04=at.Drift("D_04",length = 0.301774021312025 + 0.0385 + 0.033)
    D_04a=at.Drift("D_04a",length = 0.05088701064 + 0.0385 + 0.05)
    D_04b=at.Drift("D_04b",length = 0.05088701064 + 0.033 + 0.05)
    D_05=at.Drift("D_05",length = 0.229461955273681 + 0.033 + 0.0385)
    D_RF=at.Drift("D_RF",length = 2.961267420026036 + 0.0385)

    D_RF3=at.Drift("D_RF3",length = 0.100 + 0.05 + 0.0385)

    RFC01 = at.RFCavity("RFC01",length=1.800,voltage=1.0e6, frequency = 500.e6, harmonic_number=528, energy=6.0)
    RFC02 = at.RFCavity("RFC02",length=1.800,voltage=1.0e6, frequency = 500.e6, harmonic_number=528, energy=6.0)
    RFC03 = at.RFCavity("RFC03",length=1.800, voltage=1.0e6, frequency = 500.e6, harmonic_number=528, energy=6.0)
    RFC04 = at.RFCavity("RFC04",length=1.800, voltage=1.0e6, frequency = 500.e6, harmonic_number=528, energy=6.0)
    RFC05 = at.RFCavity("RFC05",length=1.800, voltage=1.0e6, frequency = 500.e6, harmonic_number=528, energy=6.0)
    RFC06 = at.RFCavity("RFC06",length=1.800, voltage=1.0e6, frequency = 500.e6, harmonic_number=528, energy=6.0)
    RFC07 = at.RFCavity("RFC07",length=1.800, voltage=1.0e6, frequency = 500.e6, harmonic_number=528, energy=6.0)
    RFC08 = at.RFCavity("RFC08",length=1.800, voltage=1.0e6, frequency = 500.e6, harmonic_number=528, energy=6.0)
    RFC09 = at.RFCavity("RFC09",length=1.800, voltage=1.0e6, frequency = 500.e6, harmonic_number=528, energy=6.0)


    KICKI=at.Drift("KICKI",length=0.500)
    SEPTI=at.Drift("SEPTI",length=0.600)

    KICKE=at.Drift("KICKE",length=1.000)
    SEPTE=at.Drift("SEPTE",length=1.744)
    BUMP1=at.Drift("BUMP1",length=0.500)
    BUMP2=at.Drift("BUMP2",length=0.500)

    TLS = at.Marker("TLS")

    DU_1=at.Drift("DU_1",length = 0.133)
    DU_2=at.Drift("DU_2",length = 0.609)
    DU_3=at.Drift("DU_3",length = 0.288)
    DU_4=at.Drift("DU_4",length = 0.154)
    DU_5=at.Drift("DU_5",length = 0.110)

    UCELL = [QF1H, DU_1, BPM, DU_2, BD, DU_3, CXY, DU_4, SF, DU_5, QF1H]


    D_94=at.Drift("D_94",length = 0.094)
    D_100=at.Drift("D_100",length = 0.100)
    D_150=at.Drift("D_150",length = 0.150)
    D_300=at.Drift("D_300",length = 0.300)
    D_878=at.Drift("D_878",length = 0.8782)


    D_RF2=at.Drift("",length = 0.100 + 0.0385 + 0.05)
    D_RF0=at.Drift("D_RF0",length = D_RF.Length - BPM.Length - D_RF2.Length)
    D_RF1=at.Drift("D_RF1",length = D_RF.Length - BPM.Length - D_RF2.Length - RFC.Length - D_150.Length)

    D_RF_SEPTI=at.Drift("D_RF_SEPTI",length = D_RF.Length - BPM.Length - SEPTI.Length - D_RF2.Length - D_150.Length)
    D_KICKI=at.Drift("D_KICKI",length = D_02.Length - D_878.Length  - D_94.Length - KICKI.Length)
    D_RF_SEPTE=at.Drift("D_RF_SEPTE",length = D_RF.Length- BPM.Length - SEPTE.Length - D_RF2.Length - D_150.Length)
    D_BUMP2=at.Drift("D_BUMP2",length = D_02.Length - D_878.Length  - D_94.Length - BUMP1.Length)
    D_BUMP1_KICKE=at.Drift("D_BUMP1_KICKE",length = D_02.Length - 2*D_300.Length - BUMP1.Length - KICKE.Length - D_94.Length)



    def Str_L(x):
        return [QF1H,  D_01,
                QD0,   D_02a,
                SD,    D_02b, BPM, D_02c,
                BH,    D_03,
                Q1,    D_04a, CXY, D_04b,
                Q2,    D_05,
                Q3,    D_RF3, BPM, D_RF1, x, D_150]


    def Str_R(x):
        return [QF1H,  D_01b, CXY, D_01c,
                QD0,   D_02a,
                SD,    D_02b, BPM, D_02c,
                BH,    D_03,
                Q1,    D_04a, CXY, D_04b,
                Q2,    D_05,
                Q3,    D_RF3, BPM, D_RF1, x, D_150]

    def StrE_L():
        return [QF1H, TLS, D_01,
                QD0,  D_BUMP1_KICKE, KICKE, D_300, BUMP1, D_300, D_94,
                BH,   D_03,
                Q1,   D_04a, CXY, D_04b,
                Q2,   D_05,
                Q3,   D_RF3, BPM, D_150, SEPTE, D_RF_SEPTE]

    def StrE_R():
        return [QF1H, D_01b, CXY, D_01c,
                QD0,  D_BUMP2, BUMP2, D_878, D_94,
                BH,   D_03,
                Q1,   D_04a, CXY, D_04b,
                Q2,   D_05,
                Q3,   D_RF3, BPM, D_RF0]

    def StrI_L():
        return [QF1H, D_01,
                QD0,  D_02a,
                SD,   D_02b, BPM, D_02c,
                BH,   D_03,
                Q1,   D_04a, CXY, D_04b,
                Q2,   D_05,
                Q3,   D_RF3, BPM, D_RF0]


    def StrI_R():
        return [QF1H, D_01b, CXY, D_01c,
                QD0,  D_KICKI, KICKI, D_878, D_94,
                BH,   D_03,
                Q1,   D_04a, CXY, D_04b,
                Q2,   D_05,
                Q3,   D_RF3, BPM, D_150, SEPTI, D_RF_SEPTI]


    RFC0 = at.RFCavity("RFC0",length=0.0,voltage=10.0e6, frequency = 499654096.64013165, harmonic_number=508, TimeLag=0.0, energy=6.e9)

    sec1 =  StrE_R()[::-1] +  4*UCELL +  StrE_L()


    ring = at.Lattice(8*sec1+ [RFC0], energy=6e9)

    return ring, [DBA, SF, Q1, Q2, Q3, QD0, QF]


# ============================================================================
# Utility Functions
# ============================================================================

def broadcast_concat(B, A):
    """Given A: (n, 2), B: (m, 2), returns C: (m*n, 4) where each row is (b, a)."""
    A = np.asarray(A)
    B = np.asarray(B)

    B_expanded = B[:, None, :]
    A_expanded = A[None, :, :]

    combined = np.concatenate([B_expanded.repeat(A.shape[0], axis=1),
                               A_expanded.repeat(B.shape[0], axis=0)], axis=-1)

    return combined.reshape(-1, 4)


def build_radial_xy_grid(npoints, amplitudes, shift_zero=1.0e-6, bounds=None):
    """Build the (x,y) grid + config for RADIAL mode, planes=['x','y']."""
    planes = ['x', 'y']
    config = grid_configuration(
        planes=planes,
        npoints=npoints,
        amplitudes=amplitudes,
        grid_mode=GridMode.RADIAL,
        bounds=bounds,
        shift_zero=shift_zero,
    )

    dummy_orbit = np.zeros(6)
    _, grid = get_parts(config, dummy_orbit)

    return config, grid


def get_boundary(Y, grid_xy, config_xy, threshold=1):

    is_lost = np.array(Y.flatten() < threshold, dtype=bool)
    survived_mask = ~is_lost

    survived = grid_xy.grid[:, survived_mask]
    boundary = get_grid_boundary(survived_mask, grid_xy, config_xy)

    return boundary


def boundary_area(points):
    """Compute the area enclosed by a 2D boundary curve. points: (n, 2)."""
    pts = np.asarray(points)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must be of shape (n, 2)")

    x = pts[:, 0]
    y = pts[:, 1]

    area = 0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))

    return abs(area)


def survive_turns_xy(ring, x_da, y_da, nturns=2500, dp=None, orbit=None, shift_zero=1.0e-6):
    """Single (x_da, y_da) DA-plane point, get survived turns & loss flag."""
    if orbit is None:
        orbit = ring.find_orbit(dp=dp)[0]

    rin = np.zeros(6, dtype=float)
    rin[0] = x_da
    rin[2] = y_da

    offset = orbit + shift_zero
    rin = rin + offset

    rin = rin.reshape(6, 1)

    rout, trackparam, trackdata = ring.track(
        rin,
        nturns=nturns,
        losses=True,
        refpts=None,
    )

    loss_map = trackdata["loss_map"]
    is_lost = bool(loss_map.islost[0])

    if not is_lost:
        survived_turns = nturns
    else:
        survived_turns = int(loss_map.turn[0])

    return survived_turns, is_lost


# ============================================================================
# Oracle Functions (single-point evaluators)
# ============================================================================

def eval_chrom(x):
    """Evaluate chromaticity for a single (DBA_k2, SF_h) point."""
    ring, knobs = make_ring()
    DBA, SF, Q1, Q2, Q3, QD0, QF = knobs
    ring.enable_6d()

    DBA.PolynomB[2] = x[0]
    SF.PolynomB[2] = x[1]

    chrom = ring.get_chrom()[:2]

    return chrom


def eval_DA(x, nturns=500):
    """Evaluate DA survival for a single (DBA_k2, SF_h, x_da, y_da) point."""
    ring, knobs = make_ring()
    DBA, SF, Q1, Q2, Q3, QD0, QF = knobs
    ring.enable_6d()

    DBA.PolynomB[2] = x[0]
    SF.PolynomB[2] = x[1]

    survived_turns, is_lost = survive_turns_xy(ring, x[2], x[3], nturns=nturns)

    return survived_turns / nturns


# ============================================================================
# Oracle Factory Functions (parallel wrappers)
# ============================================================================

def make_fn_chrom(max_workers=None):
    """Return parallel chromaticity oracle: X:(n,2) -> Y:(n,2)."""
    def fn_chrom(X):
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(eval_chrom, X))
        Y = np.array(results)
        return Y
    return fn_chrom


def make_fn_DA(nturns=500, max_workers=None):
    """Return parallel DA oracle: X:(n,4) -> Y:(n,1)."""
    _eval = partial(eval_DA, nturns=nturns)
    def fn_DA(X):
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(_eval, X))
        Y = np.array(results).reshape(-1, 1)
        return Y
    return fn_DA


# ============================================================================
# Generator Factory Functions
# ============================================================================

def make_generator_chrom():
    """Return LHS generator for chromaticity samples."""
    def generator_chrom(n, bounds=[(-5, 0), (0, 180)]):
        X = lhs(2, samples=n)
        X[:, 0] = bounds[0][0] + X[:, 0] * (bounds[0][1] - bounds[0][0])
        X[:, 1] = bounds[1][0] + X[:, 1] * (bounds[1][1] - bounds[1][0])
        return X
    return generator_chrom


def make_generator_DA(npoints, amplitudes):
    """Return LHS generator for DA samples, parameterized by grid size."""
    def generator_DA(n, bounds=[(-5, 0), (0, 180)], seed=42):
        X = lhs(2, samples=n)
        X[:, 0] = bounds[0][0] + X[:, 0] * (bounds[0][1] - bounds[0][0])
        X[:, 1] = bounds[1][0] + X[:, 1] * (bounds[1][1] - bounds[1][0])

        config_xy, grid_xy = build_radial_xy_grid(
            npoints=npoints,
            amplitudes=amplitudes,
            shift_zero=1.0e-6,
        )

        rng = np.random.default_rng(seed)
        selected_indices = rng.choice(grid_xy.grid.shape[1], n, replace=True)
        X = np.hstack([X, grid_xy.grid.T[selected_indices]])

        return X
    return generator_DA


# ============================================================================
# Analysis Utilities
# ============================================================================

def make_fn_objs(fn_list, npoints, amplitudes, threshold=1.0):
    """Convert [fn_chrom, fn_DA] into (fn_chrom, fn_DA_area).

    fn_DA_area(X, threshold) computes DA area (mm^2) for each row of X:(n,2).
    Used for analysis/verification.
    """
    fn_obj1 = fn_list[0]
    _fn_DA = fn_list[1]

    config_xy, grid_xy = build_radial_xy_grid(
        npoints=npoints,
        amplitudes=amplitudes,
        shift_zero=1.0e-6,
    )

    def fn_obj2(X, threshold=threshold):
        n = X.shape[0]
        m = grid_xy.grid.shape[1]

        _X = broadcast_concat(X, grid_xy.grid.T)
        _Y = _fn_DA(_X)

        Y = []
        for i in range(n):
            _b = get_boundary(_Y[i * m:(i + 1) * m], grid_xy, config_xy, threshold)
            area = boundary_area(_b.T) * 1e6
            Y.append(area)
        Y = np.array(Y).reshape(-1, 1)

        return Y

    return fn_obj1, fn_obj2


# ============================================================================
# Metric Computation
# ============================================================================

def compute_metric(checkpoint_dir, bounds, npoints, amplitudes, nturns,
                   max_workers=None, cobyla_max_iter=200):
    """Evaluate the best feasible solution with ground-truth oracles.

    Returns DA area (mm^2) of the best feasible solution found by the
    trained surrogates, validated with real physics.
    """
    # Load trained models from the latest checkpoint
    result = load_models_for_analysis(checkpoint_dir, loop='latest')
    fn_pred_list = result['fn_pred_list']

    fn_chrom_pred = fn_pred_list[0]
    fn_DA_pred = fn_pred_list[1]

    # Build DA grid for area computation
    config_xy, grid_xy = build_radial_xy_grid(
        npoints=npoints,
        amplitudes=amplitudes,
        shift_zero=1.0e-6,
    )

    # DA area function using surrogate model
    def fn_obj2_pred(X):
        n = X.shape[0]
        m = grid_xy.grid.shape[1]

        _X = broadcast_concat(X, grid_xy.grid.T)
        _Y = fn_DA_pred(_X)

        Y = []
        for i in range(n):
            _b = get_boundary(_Y[i * m:(i + 1) * m], grid_xy, config_xy, 0.95)
            area = boundary_area(_b.T) * 1e6
            Y.append(area)
        return np.array(Y).reshape(-1, 1)

    # Caches for COBYLA
    cache_chrom = {}
    cache_da = {}

    def cached_chrom(x):
        key = tuple(x)
        if key not in cache_chrom:
            cache_chrom[key] = fn_chrom_pred(x.reshape(1, -1))[0]
        return cache_chrom[key]

    def cached_da(x):
        key = tuple(x)
        if key not in cache_da:
            cache_da[key] = fn_obj2_pred(x.reshape(1, -1))[0, 0]
        return cache_da[key]

    history_x = []
    history_obj = []
    history_constr = []

    def record(x):
        obj_val = cached_da(x)
        constr_vals = cached_chrom(x)
        history_x.append(x.copy())
        history_obj.append(obj_val)
        history_constr.append(constr_vals.copy())

    def obj_scalar(x):
        record(x)
        return -cached_da(x)

    constraints = [
        {"type": "ineq", "fun": lambda x: cached_chrom(x)[0]},
        {"type": "ineq", "fun": lambda x: cached_chrom(x)[1]},
    ]

    x0 = np.array([-1.7, 35.0])
    res = minimize(
        obj_scalar, x0, method="COBYLA",
        constraints=constraints,
        options={"maxiter": cobyla_max_iter, "rhobeg": 1.0, "tol": 1e-4},
    )

    # Find the best feasible solution from the history
    X_hist = np.array(history_x)
    Y_hist = np.array(history_obj)
    C_hist = np.array(history_constr)

    feasible = np.all(C_hist >= 0, axis=1)
    if not feasible.any():
        print("WARNING: No feasible solution found by surrogates.")
        return 0.0

    Y_feas = Y_hist[feasible]
    X_feas = X_hist[feasible]
    best_idx = np.argmax(Y_feas)
    x_best = X_feas[best_idx]

    print(f"Best predicted solution: DBA_k2={x_best[0]:.4f}, SF_h={x_best[1]:.4f}")
    print(f"Predicted DA area: {Y_feas[best_idx]:.4f} mm^2")

    # Validate with real oracle
    real_chrom = eval_chrom(x_best)
    print(f"Real chromaticity: Qx={real_chrom[0]:.4f}, Qy={real_chrom[1]:.4f}")

    if real_chrom[0] < 0 or real_chrom[1] < 0:
        print("WARNING: Real chromaticity is infeasible.")
        return 0.0

    # Compute real DA area
    fn_DA_real = make_fn_DA(nturns=nturns, max_workers=max_workers)
    X_da = broadcast_concat(x_best.reshape(1, -1), grid_xy.grid.T)
    Y_da = fn_DA_real(X_da)
    b = get_boundary(Y_da, grid_xy, config_xy, threshold=1)
    area = boundary_area(b.T) * 1e6

    print(f"Real DA area: {area:.4f} mm^2")

    return area
