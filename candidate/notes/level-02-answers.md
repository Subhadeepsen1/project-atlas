# Level 2 Engineering Answers

1. **Black Box Design**:
   I implemented a dual-format persistent handover in `candidate/black-box/`: `handover.json` (machine-readable structured facts, debunked claims, active controller pointers, and next actions), `handover.md` (human/LLM-readable summary), and `blackbox.py` (a lightweight CLI to query entries by keyword). This ensures both automated checks and a fresh AI session with zero prior context can immediately see what is verified vs. outdated.

2. **Contradictions Caught**:
   - **False `speedScale` cap (`REC-02`, `05_shift_beta_contradiction.md`):** Shift Beta assumed `0.80` was the safe maximum after `1.2` failed, whereas `docs/API_AND_ROBOT.md` and `packages/simulation-engine/index.js` confirm the valid range is `[0.05, 1.0]`.
   - **Outdated barrier height & misdiagnosed grasp fault (`01_shift_alpha_log.md`, `05_shift_beta_contradiction.md`):** Shift Alpha's `z = 0.36 m` clearance became obsolete when `MC-412` raised the central barrier to `0.42 m`, and Shift Beta blamed `packages/kinematics/index.js` for a Station A grasp failure that `REC-06` (`06_raw_fault_trace.json`) proved was a transient `GRIPPER_SLIP_FAULT` (IK was within `9.4 mm` of center vs. `32 mm` `graspRadiusXY`).

3. **Optimization Hypothesis & Result**:
   From the saved baseline (`candidate/experiments/baseline_metrics.json`), the main bottlenecks were conservative `speedScale` (`0.6`–`0.95`), tall `0.13`–`0.14 m` vertical pre-pick/pre-place standoffs, an unnecessary post-release retract command (`0.15 s` overhead + motion), and lack of mid-corridor height candidates for `efficiency_corridor`. Raising `speedScale` to `1.0`, tightening standoffs to `0.085 m`, adding mid-corridor (`z = 0.36, 0.44, 0.50`) candidates + path shortcutting, and skipping the post-release retract improved aggregate 12-run benchmark metrics (100% pass, 0 collisions):
   - `avgTime`: `6.5165 s -> 5.3510 s` (**+17.89%**)
   - `avgJoint`: `9.3920 rad -> 8.5995 rad` (**+8.44%**)
   - `avgPath`: `1.9907 m -> 1.7297 m` (**+13.11%**)
   - `avgCmds`: `9.50 -> 8.83` (**+7.05%**)

4. **Trade-Offs & Continuity**:
   Tightening the pre-pick/pre-place standoff (`0.085 m`) and removing the post-release retract reduces vertical clearance margin near the source/destination platforms and leaves the TCP just above the placed module at mission end; we mitigated collision risk by keeping vertical linear moves (`mode="linear"`) for pick/place and retaining `6–8 mm` swept collision safety margins. A fresh reader or AI session using only `candidate/black-box/handover.md` or `handover.json` gets the complete truth, debunked assumptions, file paths, and next steps without reading the raw shift logs.
