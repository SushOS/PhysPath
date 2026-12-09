# Hardware transfer plan (not implemented)

The simulator experiments do not validate Unitree G1 or SONIC. To investigate a real platform, keep the existing vendor-supported low-level controller frozen. Only develop the high-level command-response model after confirming the robot's command interface, control rate, permissions and operational limits with the hardware owner.

1. Record time-stamped requested velocities, measured body twist, pose, previous commands, and tracking quality in an authorised test space. Record stop events and any controller saturation. Align clocks and document dropped messages. Keep ground-truth localisation separate from the input estimator where possible.
2. Fit the residual model using complete training sessions. Split by session, surface and route, not random individual frames. Compare nominal, no-history and history-conditioned forward prediction on held-out sessions. Include multi-step rollout errors.
3. Replay held-out sessions offline, then test the high-level controller in a validated physics simulator. Restrict the command space to independently approved ranges. Do not replace hardware safety systems with learned models.
4. Only with trained operators and an approved test protocol, evaluate conservative straight and curved trajectories on the physical robot. Use the manufacturer safety mechanisms, an emergency stop, clear area and appropriate fall protection. Track localisation validity, timing, controller health, and manual interventions. Keep human bystanders outside the test zone.
5. Compare tracking and completion time at matched speed, report every trial including interventions and failures, and measure the real-time control budget. Extend to language-conditioned paths only after isolating path-generation failures from execution failures.

A wheeled robot with encoders and independent camera-based ground truth can be a lower-risk physical testbed. It would test command-response adaptation, not humanoid balance or gait feasibility.
