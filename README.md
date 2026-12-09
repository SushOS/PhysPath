# PhysPath

**Learning command-response dynamics for predictive robot path following**

A compact, reproducible research prototype that asks whether learning a robot's imperfect response to motion commands improves closed-loop tracking. It separates high-level path execution from the low-level locomotion policy and compares a conventional model with data-driven residual dynamics under identical predictive-control settings.

> **Scope:** all included measurements come from a synthetic planar command-response simulator, not a Unitree G1, rigid-body simulation or physical robot. No hardware deployment, collision avoidance, learned safety guarantees or publication-level novelty is claimed.

![Recorded trajectories across four test paths](results/trajectories.png)

## Results at a glance

144 simulated episodes: four path geometries × three motion conditions × three paired seeds × four controllers. The learned model was fit on 15,000 random-command transitions, independent of the test paths.

| Controller | Mean RMS tracking error (cm) ↓ | Mean final goal error (cm) ↓ | Mean duration (s) ↓ | Success |
|---|---:|---:|---:|---:|
| Curvature-regulated pursuit | **2.59** | **2.66** | 17.42 | 36/36 |
| Nominal MPC | 4.23 | 5.38 | 14.74 | 36/36 |
| Residual MPC, no command history | 3.62 | 4.72 | 12.66 | 36/36 |
| Residual MPC, previous command | 3.40 | 4.58 | **12.39** | 36/36 |

History-conditioned residual MPC reduced mean RMS tracking error by **19.6%** relative to nominal MPC and completed paths **16.0% faster**. Tracking error improved in 26 of 36 matched scenarios. However, curvature-regulated pursuit achieved the lowest tracking error at a slower completion speed. All methods reached the goal criterion. These results support a limited conclusion about learned dynamics within this synthetic benchmark, not universal superiority over classical tracking.

![Recorded benchmark metrics](results/metrics.png)

**Interactive playback:** open [`docs/index.html`](docs/index.html) locally in a browser, or publish the `docs/` directory using GitHub Pages. The playback uses recorded trajectories from the benchmark, not a fabricated animation. Each curve is selectable and the time slider is synchronized across methods.

## Research question

When a locomotion controller exhibits delayed response, velocity bias and lateral slip, can a small learned residual model predict its motion more accurately and improve path execution? Does the previous command help account for actuation delay?

The test is intentionally structured so that the three MPC variants share the same optimization algorithm, costs, reference speed, control bounds and sampling budget. The curvature-regulated pursuit baseline is included as a practical alternative, not a speed-matched comparison.

## Method

```mermaid
flowchart LR
    P[Arc-length reference path] --> M[Random-shooting MPC]
    S[Observed pose and body twist] --> M
    R[Nominal plus learned residual model] --> M
    M --> C[Bounded forward velocity and yaw-rate commands]
    C --> D[Synthetic command-response plant]
    D --> S
    D --> E[Tracking and stopping evaluation]
```

State: planar pose `(x, y, yaw)` and body-frame twist `(vx, vy, yaw_rate)`. Command: `(forward_velocity, yaw_rate)`. The nominal model uses first-order velocity tracking. The residual is a ridge-regularized regression over current twist, command and nonlinear command interactions; the history variant also uses the previous command. It predicts the difference between the next observed twist and the nominal prediction.

The controller rolls out bounded candidate command sequences over a 1.2 s horizon, penalizes reference position error, heading error and abrupt commands, then applies the first command of the lowest-cost sequence. This is **random-shooting MPC**, not an implementation of MPPI. See [method and experimental protocol](docs/METHOD.md) for equations, assumptions and metrics.

## Quick start

Python 3.10+; no GPU, ROS or external robot SDK required.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -e '.[dev]'
python -m pytest -q
python -m physpath --quick --output quick_results
```

Full experiment (default configuration):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m physpath --output results
```

On Windows, omit the leading environment-variable assignments. Optional flags: `--seeds`, `--samples`, `--horizon`, `--output`. Results include `trials.csv` (every trial), `summary.json` (aggregate and prediction metrics), `weights.npz` (learned models), `traces.npz` (all poses, commands and tracking errors), and figures. Controller latency is machine-dependent. Recorded run: Python 3.13.5, NumPy 2.3.5, Matplotlib 3.10.8.

Regenerate the offline browser playback after running a full benchmark:

```bash
python scripts/build_demo.py --results results --output docs/index.html
```

## Repository

```text
physpath/              plant, residual learning, controllers, evaluation, plotting
scripts/build_demo.py  browser playback generator
results/               recorded benchmark data and figures
tests/                deterministic unit and integration tests
docs/                 methods, limitations, hardware extension and playback
.github/workflows/    test workflow
```

## Limitations and next steps

- The plant is a deliberately simplified planar surrogate, with exact pose and twist observations. It does not model contact, gait phase, falls, obstacle collisions or SLAM drift. The three test domains use the same functional plant family as training; some parameters extend outside the training ranges.
- The pursuit baseline and MPC controllers have different completion times. A future comparison should match achieved speed or report a speed-accuracy Pareto frontier; the present results cannot establish overall dominance.
- Goal success requires settling near the endpoint for five samples; this is a tracking criterion, not a physical safety guarantee. No trial overshot the terminal tangent in this run, so the experiment does not establish a stopping advantage.
- Hyperparameters are fixed in the included prototype; three seeds are a small sample. The included paired comparisons are descriptive, not statistical proof.
- A physical extension would log command and state histories from an existing supervised locomotion stack, train on those measurements, and evaluate on held-out routes with independent localisation. See [hardware transfer plan](docs/HARDWARE.md).

## Related work

- Roth et al., *Learned Perceptive Forward Dynamics Model for Safe and Platform-aware Robotic Navigation*, RSS 2025. [Paper](https://arxiv.org/abs/2504.19322) / [code](https://github.com/leggedrobotics/fdm). Motivation for learning robot-specific forward dynamics; PhysPath does not reproduce their model or results.
- Macenski et al., *Regulated Pure Pursuit for Robot Path Tracking*, 2023. [Paper](https://arxiv.org/abs/2305.20026). Our curvature-regulated baseline is a simplified implementation, without Nav2's obstacle-specific regulation.
- Williams et al., *Model Predictive Path Integral Control: From Theory to Parallel Computation*. [Paper](https://doi.org/10.2514/1.G001921). Related sampling-based control; our implementation uses minimum-cost shooting instead of importance-weighted MPPI updates.

This is an AI-assisted prototype generated for review, experimentation and extension. Review the code, reproduce the results and document your own contributions before making authorship or research claims. No license has been selected; the repository owner should choose an appropriate license before public redistribution.
