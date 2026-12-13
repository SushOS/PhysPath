# PhysPath

**Learning-Based Predictive Control Across Robotic Embodiments**

A reproducible research prototype examining whether learned corrections to approximate motion dynamics improve closed-loop tracking on two distinct simulated platforms: a planar command-response robot and a six-degree-of-freedom quadrotor.

[Ground playback](docs/ground.html) · [3D flight playback](docs/quadrotor.html) · [Project website](docs/index.html)

> Scope: both platforms are simulated. The ground robot is a kinematic command-response surrogate; the quadrotor is a custom NumPy rigid-body simulator with four lagged motors and attitude feedback. No physical robot, external simulator, collision avoidance, certified safety or publication-level novelty is claimed. The models are trained separately, so the experiment demonstrates reuse of a methodology, not zero-shot model transfer. Initial implementation was AI-assisted; independently reproduce and extend the work before describing personal research contributions.

## Research question

Can a robot learn the difference between its nominal and actual motion response and use that information to improve predictive control? Does recent command history improve prediction? Can online estimation of persistent model error help flight under wind and payload changes?

```mermaid
flowchart LR
  R[Reference path or trajectory] --> C[Bounded shooting MPC]
  S[Observed motion state and command history] --> C
  M[Nominal dynamics + learned residual] --> C
  B[Online prediction bias: flight ablation] --> C
  C --> P[Platform-specific low-level motion]
  P --> S
  P --> E[Tracking evaluation]
```

Both platforms share the residual-learning principle and receding-horizon optimization, with platform-specific state, command, model features and reference costs. Flight adds an identical online bias estimator to both nominal and learned MPC to isolate the added value of learning.

## Results: quadrotor (v0.2)

216 fixed-duration trials: 3 trajectories × 4 motion conditions × 3 paired seeds × 6 controllers. Training: 15,360 simulated random-command transitions; one-step diagnostic: 4,000 separate transitions. All results include failed trials.

| Controller | Mean RMS tracking error ↓ | Mean final error ↓ | Goal success |
|---|---:|---:|---:|
| PD + feedforward | 88.00 cm | 81.56 cm | 9/36 |
| Nominal MPC | 69.24 cm | 68.23 cm | 9/36 |
| Residual MPC (no history) | 60.09 cm | 58.61 cm | 9/36 |
| Residual MPC (history) | 53.75 cm | 51.03 cm | 9/36 |
| Adaptive nominal MPC | 26.70 cm | 16.95 cm | 18/36 |
| Adaptive learned MPC | **21.29 cm** | **10.79 cm** | **22/36** |

The history-conditioned model reduced prediction RMSE by **28.4%** and improved non-adaptive nominal MPC tracking error by **22.4%**. With identical online bias adaptation, learning reduced tracking error by **20.3%** versus adaptive nominal MPC, improving 30/36 paired cases. The learned adaptive method had no sampled altitude/tilt envelope violations but did not meet the endpoint criterion in 14/36 cases. In calm flight, nominal MPC was slightly more accurate. These comparisons are descriptive; the initial development benchmark informed a correction to vertical command authority.

![Flight metrics](results/quadrotor/metrics.png)

![Recorded 3D trajectories](results/quadrotor/trajectories.png)

![Condition breakdown](results/quadrotor/conditions.png)

## Results: ground robot (v0.1, preserved)

144 simulated episodes: 4 path geometries × 3 motion conditions × 3 paired seeds × 4 controllers; 15,000 random-command training transitions.

| Controller | RMS cross-track error ↓ | Final goal error ↓ | Mean duration ↓ | Success |
|---|---:|---:|---:|---:|
| Curvature-regulated pursuit | **2.59 cm** | **2.66 cm** | 17.42 s | 36/36 |
| Nominal MPC | 4.23 cm | 5.38 cm | 14.74 s | 36/36 |
| Residual MPC (no history) | 3.62 cm | 4.72 cm | 12.66 s | 36/36 |
| Residual MPC (history) | 3.40 cm | 4.58 cm | **12.39 s** | 36/36 |

Residual history MPC reduced mean RMS cross-track error by **19.6%** and duration by **16.0%** compared with nominal MPC. Slower classical pursuit was more accurate overall; a speed-matched comparison remains future work.

![Ground trajectories](results/trajectories.png)

The ground metric is geometric cross-track error, whereas flight uses time-aligned position error. Their absolute magnitudes are not directly comparable.

## Reproduce

Python 3.10+ (NumPy and Matplotlib only at runtime), no GPU or ROS required. Tested here with Python 3.13.5, NumPy 2.3.5. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
# Fast checks (separate output directories)
python -m physpath --quick --output quick_results
python -m physpath.quadrotor --quick --output quick_flight
# Full experiments
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m physpath --output results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m physpath.quadrotor --output results/quadrotor
# Rebuild recorded browser demos after full experiments
python scripts/build_demo.py --results results --output docs/ground.html
python scripts/build_quad_demo.py --results results/quadrotor --output docs/quadrotor.html
# macOS
open docs/index.html
```

On Windows activate `.venv\Scripts\activate` and omit the environment-variable prefixes. Both benchmarks accept `--seeds`, `--samples`, `--horizon`, and `--output`. `--quick` uses a reduced experiment. Full results include raw CSV, JSON summaries, NPZ weights/traces, and PNG plots. Runtimes and tiny floating-point differences can vary by machine. GitHub Pages: Settings → Pages → Deploy from a branch → main → /docs. The demos replay actual recorded data; no backend needed.

## Repository

```
physpath/                  original planar simulator, models and benchmark
physpath/quadrotor/        6-DoF plant, residual models, flight MPC and benchmark
scripts/                  offline dashboard generators
results/                  original ground benchmark
results/quadrotor/        flight results and trained coefficients
docs/                     website, playback, equations and limitations
tests/                    ground and flight tests
.github/workflows/        automated tests and smoke benchmarks
```

## Methodology and limitations

- [Planar method and experimental protocol](docs/METHOD.md)
- [Quadrotor method, parameters, ablations and limitations](docs/QUADROTOR.md)
- [Physical hardware transfer considerations](docs/HARDWARE.md)

The full flight dynamics include position, orientation, translational and rotational velocities, motor lag, thrust, gravity, drag and external force. The high-level predictor is deliberately reduced-order, and uses perfect simulated observations. No sensor estimator, contact model or real flight controller is validated. Cross-platform generality here refers to the reusable methodology, not shared weights or universal performance. The next steps are speed-matched ground comparison, stronger flight controllers, additional held-out dynamics and trajectories, external simulator validation, realistic state estimation and supervised hardware experiments. The original ground results are preserved as recorded; the new flight experiments were executed separately.

## Related work

- Roth et al., *Learned Perceptive Forward Dynamics Model for Safe and Platform-aware Robotic Navigation*, RSS 2025. [Paper](https://arxiv.org/abs/2504.19322).
- Macenski et al., *Regulated Pure Pursuit for Robot Path Tracking*, 2023. [Paper](https://arxiv.org/abs/2305.20026). The ground pursuit implementation is simplified, not the full Nav2 implementation.
- Williams et al., *Model Predictive Path Integral Control: From Theory to Parallel Computation*. [Paper](https://doi.org/10.2514/1.G001921). PhysPath uses minimum-cost random shooting, not MPPI.

No claim is made to reproduce those papers. Select a software license before public redistribution if appropriate; none has been assigned by this update.
