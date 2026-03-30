# PETRA-4 Booster DA Optimization

## Quick Start
```
python train.py
```
Runs the optimization and prints `METRIC: <value>` at the end.

## Rules
- ONLY modify `train.py`
- Runtime must be under 10 minutes
- The metric (DA area in mm^2) must be printed as `METRIC: <value>`
- Do not modify `prepare.py`, `evaluate.py`, or any other file
- Do not modify the mpBAX package

## Environment
- Python 3.10, PyTorch 2.5.1+cu121, 112 CPU cores
- mpBAX 0.8.0 installed (do not modify)
- PyAT 0.7.1 (accelerator-toolbox) installed

## How It Works
1. `train.py` defines hyperparameters and the Algorithm class
2. mpBAX Engine runs the optimization loop:
   - Generate initial samples -> evaluate with real physics simulations
   - Per loop: propose candidates -> evaluate -> train surrogate neural networks
3. After all loops: find best feasible solution using surrogates, validate with real physics
4. Report DA area as metric (higher = better)

## Key Files
- `prepare.py`: Lattice definition, oracle functions, utilities (DO NOT MODIFY)
- `train.py`: Hyperparameters + Algorithm class (MODIFY THIS)
- `evaluate.py`: Standalone metric computation (DO NOT MODIFY)
- `program.md`: Research agenda and directions

## Architecture Overview
- Two oracles: `chrom` (chromaticity, 2D input -> 2D output) and `DA` (dynamic aperture, 4D input -> 1D output)
- Each oracle gets a DANetModel surrogate (PyTorch neural network)
- Algorithm.propose() uses COBYLA on surrogates to find optimal sextupole settings
- Feasibility constraint: both chromaticities (Qx, Qy) must be >= 0
