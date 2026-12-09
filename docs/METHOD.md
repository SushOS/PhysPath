# Method and experimental protocol

## Synthetic plant

All state variables are in SI units. At timestep Δt = 0.1 s, command u = (v, ω) is clipped to [0, 0.75] m/s and [-1.6, 1.6] rad/s. The effective command is `(1-d)u_t + d u_(t-1)`, where d is the delay mixture coefficient. For effective command `(v*, ω*)`, target body twist is `(g_v v*(1-0.16|ω*|), -k_slip v* ω*, g_ω ω*)`. The true twist moves toward this target with first-order lag `1-exp(-Δt/τ)`, plus independent Gaussian noise. Pose is updated by midpoint body-to-world integration. This is an engineering surrogate, not a validated robot dynamics model.

| Evaluation domain | Forward gain | Yaw gain | Lag (s) | Slip | Delay mixture |
|---|---:|---:|---:|---:|---:|
| Nominal-like | .93 | .92 | .28 | .05 | .35 |
| Delayed | .75 | .75 | .39 | .15 | .90 |
| Low traction | .65 | .68 | .46 | .24 | .75 |

Noise standard deviation per twist component is .006 in test trials. The training domains are uniformly randomized over forward gain [.66,.95], yaw gain [.69,.96], lag [.26,.43], slip [.04,.19], delay [.35,.88]; noise .005. These test conditions are distinct parameter settings within the same plant family, not entirely new dynamics.

## Data and residual learning

Training: seed 7, 100 episodes, 150 transitions per episode, random bounded command held for five timesteps. Validation diagnostics: seed 91, 30 independent episodes, 4,500 transitions, identical randomized domain distribution. No test path transitions are used to fit the model. The nominal model assumes unit command gains, zero lateral target and lag .25 s. The learned model predicts nominal residuals using ridge regression (λ=.05, intercept not penalized). Current-state model uses twist, command and nonlinear features `(vω, v|ω|, ω|ω|)`; history model adds the previous command and its nonlinear features. There are 9 and 14 features respectively, including intercept. No hidden plant parameters are inputs.

Held-out one-step prediction RMSE (forward velocity, lateral velocity, yaw rate):

| Model | m/s | m/s | rad/s |
|---|---:|---:|---:|
| Nominal | .05549 | .01459 | .14315 |
| Residual (no history) | .01558 | .00794 | .06928 |
| Residual (history) | .01122 | .00714 | .03717 |

## Control

The three shooting MPC methods share horizon 12, 96 candidates, 10 Hz update rate, bounds, random seed per paired trial and costs. Candidates include the shifted prior solution, correlated noisy sequences, pursuit, zero command, and a heading-aware proposal. The reference is sampled by arc length from monotonically advancing projection, with reference speed at most .46 m/s and deceleration near the goal. Cost sums 7 times squared position error, up to .18 times squared wrapped heading error, .045 times squared command change, .015 times squared yaw command, a terminal-near twist penalty, plus 10 times squared terminal reference error. This discourages remaining stationary because the reference advances. The best candidate's first command is executed and the process repeats.

Pursuit uses a .52 m lookahead, curvature `2 sin(alpha)/distance`, curvature-dependent speed regulation, and goal slowdown. It is not a full Nav2 implementation. It does not use a prediction model. Different speed settings make a speed-matched comparison a valuable follow-up.

## Evaluation

Four non-self-crossing paths (straight, S-curve, circular arc, slalom), all three fixed domains, and seeds 0, 1, 2. Each trial starts at the first reference pose with zero velocity. The independent noise streams are seeded identically for corresponding scenarios. The controller sees the simulator's true pose and twist, not domain parameters. Path projection is restricted to a local arc-length window (1 m forward, .35 m backward), and progress is monotonic. Tracking error is distance to the valid projected point. RMS is computed within each trial and averaged across all trials; failures would be retained. Final position error is Euclidean distance to goal. Terminal overshoot is maximum positive displacement beyond the final tangent plane after progress reaches the final .5 m. Success requires progress near the endpoint, position error ≤.12 m, translational speed <.10 m/s and angular speed <.15 rad/s for five consecutive samples. Timeout is path length/.22 + 5 seconds. Duration includes settling. Latency measures controller invocation only; it excludes simulation and plotting. No safety conclusion follows from this metric.

See raw `results/trials.csv`, `results/summary.json` and `results/traces.npz` for the exact recorded outputs. Paired differences compare the same path/domain/seed, rather than selecting favourable trials. This benchmark is an exploratory simulation study, not a preregistered experiment. Repeat it with more seeds, new plant families, sensor disturbances and speed-matched settings before drawing broader conclusions.
