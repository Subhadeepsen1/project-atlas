# ATLAS-6R Shift Handover Black Box

This handover distills `assessment/level-02/shift-records/` into **verified facts** vs. **outdated/false claims** so a fresh engineer or AI session can act immediately.

## Verified Facts & Physical Limits
- **Tool & Carried Module Clearance (`01_shift_alpha_log.md`, `packages/robot-model/index.js`, `packages/collision-engine/index.js`):** `dTool = 0.14 m`; `EM-01` is `0.08 m` tall (`0.04 m` half-height) and is included in swept collision checks when held.
- **Upgraded Workcell (`MC-412` / `04_maintenance_change_order.txt`):** Central barrier is now **0.42 m** tall (up from `0.28 m`). Station B shifted **+40 mm Y**. Bounded optical sensor noise (`<= 10-12 mm` XY) is active.
- **Speed Cap (`docs/API_AND_ROBOT.md`, `packages/simulation-engine/index.js`):** Valid `speedScale` is **`[0.05, 1.0]`**. `1.0` is valid.
- **IK Branch Continuity (`REC-03` / `03_experiment_ik_flip.md`, `packages/kinematics/index.js`):** Always pass `seedJoints` (current joint angles) to `solveIK` to prevent ~180° wrist flips.
- **Gripper Slip Recovery (`REC-06` / `06_raw_fault_trace.json`, `MC-412`):** Station A experiences a transient first-attempt `GRIPPER_SLIP_FAULT`. Inspect `inspectGripper()` / `closeGripper().ok`, call `openGripper()`, and retry `closeGripper()`.
- **Safe Release (`01_shift_alpha_log.md`, `docs/API_AND_ROBOT.md`):** Release within `45 mm` of the destination surface to avoid `UNSAFE_DROP_HEIGHT`.

## Outdated / Contradicted / False Claims (Do Not Repeat)
1. **OUTDATED (`01_shift_alpha_log.md` vs `MC-412`):** *"z = 0.36 m always clears any central barrier."* False after `MC-412` installed the `0.42 m` barrier.
2. **FALSE (`REC-02`, `05_shift_beta_contradiction.md`):** *"Safe maximum speedScale is 0.80."* Contradicted by source code (`[0.05, 1.0]`); Shift Beta only tested `1.2`.
3. **MISDIAGNOSED (`05_shift_beta_contradiction.md` vs `REC-06`):** *"Grasp failure was an IK bug in `packages/kinematics/index.js`."* `REC-06` proved IK landed at `dXY = 9.4 mm` (inside `32 mm` `graspRadiusXY`); the real fault was `GRIPPER_SLIP_FAULT`.

## Active Code & Next Steps
- **Controller:** `candidate/controller/mission_controller.py` (Python via `candidate/atlas.config.json` `mode: "command"`).
- **Next:** Maintain 100% pass rate across all 6 scenarios (`baseline`, `obstacle_barrier`, `obstacle_pillar_shifted`, `obstacle_inner_block`, `efficiency_corridor`, `soak_test_fault`), benchmark against `candidate/experiments/baseline_metrics.json`, and run `npm run validate -- --level 2`.
