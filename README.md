# Deep Learning for the Biharmonic Equation: PINN vs Deep Ritz

Solving a **fourth-order PDE**, the biharmonic equation with Cahn–Hilliard-type boundary conditions, with two neural approaches: a strong-form **Physics-Informed Neural Network (PINN)** and the variational **Deep Ritz Method (DRM)**. Built in PyTorch.

Group project (Team 4, Deep Learning for Differential Equations), December 2025. Full write-up: [`Group4_P4_FinalReport.pdf`](Group4_P4_FinalReport.pdf).

![PINN on the oscillatory example: loss history, exact vs predicted solution, error map and 3-D surfaces](assets/pinn_oscillatory_results.png)

## Problem

On the unit square Ω = (0, 1)², solve

```
Δ²u = f                in Ω
∂u/∂n = g₁,  ∂(Δu)/∂n = g₂   on ∂Ω     (Cahn–Hilliard-type boundary conditions)
```

`f`, `g₁` and `g₂` come from a known manufactured solution, so errors can be measured exactly. Two test cases:

- **Oscillatory**: a trigonometric (sine/cosine) solution, which is hard because fourth derivatives amplify small phase errors.
- **Bilinear**: `u(x, y) = (2x − 1)(2y − 1)`.

## Methods

| | PINN (strong form) | Deep Ritz (variational form) |
|---|---|---|
| Loss | PDE residual of Δ²u plus boundary terms, with derivatives up to 4th order via autograd | Energy functional plus boundary penalties |
| Network | SIREN (sine activations) for the oscillatory case; tanh MLP for the bilinear case | SIREN DeepRitzNet (3 × 64) for the oscillatory case; tanh MLP for the bilinear case |
| Sampling | Quasi-Monte Carlo (Sobol) points for the oscillatory case; uniform random for the bilinear case | Monte Carlo collocation points |
| Optimisation | Adam, then L-BFGS refinement; cosine warm restarts and a boundary-weight curriculum for the oscillatory case | Adam with cosine warm restarts (oscillatory); Adam for 20k steps, then L-BFGS (bilinear) |

## Results

Relative errors on a dense 100 × 100 evaluation grid, as reported in the [project report](Group4_P4_FinalReport.pdf):

| Method | Test case | Rel. L² | Rel. H¹ | Rel. H² |
|---|---|:---:|:---:|:---:|
| PINN | Oscillatory | 1.48e-2 | 3.60e-3 | 6.18e-3 |
| PINN | Bilinear | **3.44e-3** | **9.47e-4** | **1.79e-3** |
| Deep Ritz | Oscillatory | 3.87e-2 | 1.55e-2 | 8.80e-3 |
| Deep Ritz | Bilinear | 5.31e-3 | 1.41e-3 | 2.55e-3 |

What we found:

- Both methods recover the smooth bilinear solution to about 10⁻³ relative error. The oscillatory solution is harder for both, and harder still for Deep Ritz.
- **Adam followed by L-BFGS** gave markedly lower final errors than Adam alone. Switching to L-BFGS produced a sharp drop in loss.
- SIREN networks capture the shape and frequency of oscillatory solutions, but higher-order (H²) error stays larger because fourth-order operators amplify small phase shifts.

![Deep Ritz on the bilinear example: exact solution, network solution and pointwise error](assets/drm_bilinear_3d.png)

## Repository layout

```
PINN/PINN Example 1.ipynb    PINN, oscillatory case (SIREN)
PINN/PINN Example 2.ipynb    PINN, bilinear case
DRM/DRM Example 1.ipynb      Deep Ritz, oscillatory case (SIREN)
DRM/DRM Example 2.ipynb      Deep Ritz, bilinear case
Group4_P4_FinalReport.pdf    Combined report (methods, figures, analysis)
assets/                      Figures used in this README
```

## Running

```bash
pip install torch numpy matplotlib
jupyter notebook
```

Each notebook trains, evaluates and plots one method on one test case. A GPU speeds up training but is not required.
