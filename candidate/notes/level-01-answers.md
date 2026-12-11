# Level 1 Engineering Answers

1. **Language & Routing Approach**:
   I chose **Python** (`mode: "command"` in `candidate/atlas.config.json` running `candidate/controller/mission_controller.py` via `sdk/python/atlas_client.py`). The controller reads `env.objects`, `env.destination`, and `env.workspace` dynamically, then plans swept-collision-free joint paths using `solve_ik` and `check_collision`: it first tests direct segments and single-via-point Cartesian candidates (overhead arcs, inner-X detours, and outer-X detours across all valid IK branches) and falls back to a 3D Cartesian PRM + A* search in joint space when simple detours are blocked.

2. **Physical Limits & Swept Collisions**:
   **Swept collision checking including the carried `0.07 × 0.07 × 0.08 m` box** and **IK branch selection** mattered most. Planning the carry leg *after* grasping `EM-01` ensures `check_collision` accounts for the carried module's geometry, while testing all `allSolutions` from `solve_ik` sorted by joint distance prevents large wrist flips or elbow collisions near tall obstacles like `obstacle_pillar_shifted`.

3. **Fault & Uncertainty Recovery**:
   In `soak_test_fault`, `close_gripper()` returns `GRIPPER_SLIP_FAULT` on the first attempt and `get_object_pose()` includes bounded `±10 mm` XY sensor uncertainty. The controller samples `get_object_pose()` multiple times (averaging without adding bias, keeping XY error well within the `32 mm` capture zone and `25 mm` placement tolerance) and verifies `inspect_gripper()["data"]["holdingObjectId"]` after `close_gripper()`, calling `open_gripper()` and retrying cleanly on any slip fault.

4. **Custom Scenario & Verification**:
   I added `candidate/experiments/custom_dual_gate.json`, which combines a `0.88 m` central cylinder (`tall_center_pillar`), an inner equipment box (`inner_guard_box`), `±8 mm` sensor noise, and a 1-attempt gripper slip fault. A dense maze of multiple overlapping tall pillars across both inner and outer X corridors could still challenge the coarse fallback PRM grid if the grid spacing (`~0.14 m`) misses a narrow gap. I directly verified via `packages/kinematics/index.js` and `packages/robot-tools/index.js` that `computeFK` returns `data.tcp.position` (not `endEffectorPose`) and `solveIK` returns `allSolutions` as objects with a `joints` field, and verified all 5 public scenarios + the custom scenario with `npm run sim`.
