# Quadrotor: method and experimental protocol

## Question and scope

Does a learned command-response correction improve predictive trajectory tracking on a second simulated embodiment? Can online bias adaptation compensate for unseen mass and external force changes? This is a standalone, custom NumPy rigid-body simulator; it is not MuJoCo, Gazebo, a calibrated airframe or a real flight experiment. The reduced-order model does not predict attitude explicitly. All state observations are exact simulator values (average acceleration is calculated from velocity differences). No collision/contact, ground effects, sensors, perception, actuator failure or certified flight safety are modeled.

## Plant and hierarchy

World z points up. The rigid-body state is position p, velocity v, unit quaternion q (scalar-first, body-to-world), body angular velocity ω and four rotor thrusts f. The integrator uses 0.01 s substeps; high-level commands update every 0.1 s. Nominal mass is 1 kg, gravity 9.81 m/s², inertia diagonal (0.015, 0.015, 0.027) kg m² and arm length 0.17 m. Actual inertia scales with mass. Each motor has a first-order lag and thrust clipping [0,6] N. The X mixer maps motor thrust to collective force and three torques. Translational acceleration is R(q)e_z sum(f)/m - g e_z + (F_wind - c_d v)/m. Rotational acceleration is J⁻¹(τ - ω×Jω). Quaternion integration is normalized every substep. Disturbance force is a constant plus sinusoidal gust; drag is linear.

The outer controller issues desired world acceleration u. Horizontal magnitude ≤3 m/s² and vertical range [-3.5,5] m/s². The shared inner loop converts u + gravity compensation to desired thrust axis and collective force, holds yaw near zero, computes body torque using attitude-axis and angular-rate feedback, then mixes four motor thrust commands. All methods use the same inner loop with nominal mass, so payload errors are unobserved by the controller. The initial motor thrust is the actual hover requirement, a simplifying assumption. The initial development run exposed insufficient vertical authority with a smaller command limit; the limit was corrected before recording the included benchmark. This is a development benchmark, not a preregistered test.

## Learned prediction

At the outer control timescale, define a_t = (v_t - v_(t-1))/Δt. Nominal prediction: a_(t+1) = 0.65 a_t + 0.35 u_t. The learned model adds a ridge-regression residual based on [v_t, a_t, u_t, 1], optionally including u_(t-1). Ridge penalty = 0.1. Position and velocity prediction: p_(t+1) = p_t + Δt v_t + 0.5 Δt² a_(t+1), v_(t+1) = v_t + Δt a_(t+1). This is an approximate translational predictor over the full plant, not identification of the rigid-body parameters.

Training: 64 independent random-command episodes × 240 steps = 15,360 transitions, seed 17. Commands change every seven steps and include velocity feedback to limit drift. Domain parameters drawn uniformly: mass [.86,1.18] kg; motor lag [.035,.078] s; drag [.12,.27]; thrust scale [.94,1.06]; horizontal wind force [-.7,.7] N, vertical [-.21,.21] N; gust amplitude [0,.35] N. The training environment has no floor or ground contact. A separate prediction diagnostic uses seed 93, 20 episodes × 200 = 4,000 transitions. Training and prediction validation share the same family of dynamics; test trajectories and fixed test domains are separate from random-command training. No model weights are transferred from the ground robot.

## Online bias and predictive controller

For adaptive variants, an innovation estimate b_t = clip(0.78 b_(t-1) + 0.22(a_t - a_hat_t), -2.2, 2.2) is added to predicted acceleration over the horizon. Here a_hat_t is the previous one-step prediction without bias. The observer uses the same gain and clipping for nominal and learned MPC, and does not update learned weights.

Random-shooting MPC evaluates 80 command sequences over 15 steps (1.5 s). The candidates include a model-rollout PD sequence, a shifted warm start, and smooth low-frequency perturbations around both. Per-step cost: 9||p-p_ref||² + 1.8||v-v_ref||² + .055||u||² + .16||u-u_prev||² + 35 max(0,.35-z)²; terminal cost adds 18||p-p_ref||² + 3||v-v_ref||². Commands are bounded. Only the first selected command is applied. This is not MPPI or a constrained solver with formal feasibility guarantees. The PD baseline uses reference acceleration + 2.2 position error + 2.7 velocity error, with the same command bounds. All predictive variants use identical cost, horizon, candidate budget and paired RNG seeds; their feedback candidates can differ according to their models.

## Evaluation

Three analytic reference trajectories: circle, helical ascent and figure eight (the latter has varying altitude). Each is time-parameterized by a quintic progress function over 12 s and held at the endpoint for 3 s. All six controllers get the same reference and fixed 15-second duration. Four motion conditions, three paired seeds and six methods = 216 episodes. Gust phases and candidate randomness are paired across controllers. The payload and combined conditions exceed selected training parameter ranges, but the physics family is unchanged.

| Condition | Mass kg | Lag s | Drag | Thrust scale | Constant force N | Gust N |
|---|---:|---:|---:|---:|---|---:|
| Calm | 1.00 | .045 | .16 | 1.00 | (0,0,0) | 0 |
| Crosswind | 1.00 | .055 | .22 | 1.00 | (.85,-.60,.12) | .35 |
| Payload | 1.23 | .075 | .22 | .94 | (0,0,0) | .10 |
| Combined | 1.22 | .085 | .30 | .93 | (1.05,-.75,.20) | .40 |

Primary metric: time-aligned RMS Euclidean position error over all 150 post-command samples; average of per-episode RMS values, not the pooled RMS. Secondary: maximum error, terminal error and speed, maximum tilt, envelope violations, motor-command saturation fraction, thrust effort (integral of sum of thrust^1.5, an uncalibrated proxy, not energy in joules), controller batch latency. A goal success requires final error ≤.25 m, final speed ≤.25 m/s and no sampled altitude below .2 m or tilt above 45°. Failed trials remain in every aggregate; the simulator continues mathematically even below the notional floor, which is flagged as a violation rather than modeled as collision. Latency is the time for a vectorized batch of 12 scenarios, repeated on each corresponding row for convenience, not a measured single-drone deployment latency. Three seeds are limited; paired wins are descriptive, not a significance claim.

## Recorded results

Adaptive learned MPC reduced mean RMS error from 26.70 cm to 21.29 cm relative to adaptive nominal MPC (20.3%; 30/36 matched scenarios). The non-adaptive learned history model lowered error by 22.4% versus nominal MPC (20/36 paired wins); prediction RMSE fell 28.4% on held-out random commands. Goal success was 22/36 for adaptive learned versus 18/36 for adaptive nominal. The adaptive learned method had no sampled envelope violations in this benchmark but still failed the endpoint criterion in 14 trials. Without online adaptation, the learned model's gain came entirely from the payload and combined conditions (9/9 paired wins in each); in calm and crosswind flight it was slightly less accurate than nominal MPC (7.36 vs 6.64 cm and 49.13 vs 48.51 cm). With adaptation, learned and nominal MPC were level in calm flight (6.90 vs 6.94 cm), and learning lowered mean error in the other three conditions. The results suggest a benefit of learned correction and online adaptation in this test family, not a guarantee of robust flight or evidence of zero-shot transfer.

Raw traces, model weights, plots, configuration and every trial are in `results/quadrotor/`. `traces.npz` contains arrays keyed by `path__domain__seed__method`; state columns are [p(3), v(3), q(4), ω(3)], with `__commands` and `__error` suffixes for controls/errors. Each path also has `__reference` and `__time` arrays. The saved `weights.npz` holds ridge coefficients for the two learned models. See `physpath/quadrotor/` for exact executable definitions.
