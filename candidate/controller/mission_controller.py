"""
PROJECT ATLAS — Dynamic Collision-Free Python Mission Controller

Supports Levels 1 & 2 via `AtlasClient` (`candidate/atlas.config.json` mode="command").
Dynamically reads object, destination, and obstacle poses from `scan_environment()`,
plans swept-collision-free paths using `solve_ik` + `check_collision` (testing all
IK branches and falling back to 3D graph/RRT-style search), and handles bounded
sensor noise + transient `GRIPPER_SLIP_FAULT` recovery.
"""

from __future__ import annotations

import heapq
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))

from atlas_client import AtlasClient  # noqa: E402


def _joint_dist(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _segment_free(client: AtlasClient, q_from: List[float], q_to: List[float], margin: float = 0.008) -> bool:
    res = client.check_collision(
        {"fromJoints": q_from, "toJoints": q_to},
        {"safetyMargin": margin},
    )
    return bool(res.get("ok") and not res["data"].get("colliding", True))


def _pose_free(client: AtlasClient, q: List[float], margin: float = 0.008) -> bool:
    res = client.check_collision(q, {"safetyMargin": margin})
    return bool(res.get("ok") and not res["data"].get("colliding", True))


def _solve_ik_all(
    client: AtlasClient,
    position: List[float],
    yaw: float,
    seed_joints: List[float],
) -> List[List[float]]:
    res = client.solve_ik(
        {"position": position, "yaw": yaw},
        {"seedJoints": seed_joints},
    )
    if not res.get("ok"):
        return []
    data = res["data"]
    raw_sols = data.get("allSolutions") or []
    sols = [s["joints"] if isinstance(s, dict) else s for s in raw_sols]
    if not sols and "joints" in data:
        sols = [data["joints"]]
    return sorted(sols, key=lambda q: _joint_dist(seed_joints, q))


def _find_connecting_joints(
    client: AtlasClient,
    q_from: List[float],
    pos: List[float],
    yaw: float,
    margin: float = 0.008,
) -> Optional[List[float]]:
    for q_cand in _solve_ik_all(client, pos, yaw, q_from):
        if _segment_free(client, q_from, q_cand, margin=margin):
            return q_cand
    return None


def _plan_joint_path(
    client: AtlasClient,
    q_start: List[float],
    p_start: List[float],
    q_goal: List[float],
    p_goal: List[float],
    yaw_mid: float,
    workspace: Dict[str, float],
    margin: float = 0.008,
) -> Optional[List[List[float]]]:
    """
    Find a swept-collision-free joint path from q_start to q_goal.
    1. Try direct segment.
    2. Try single-via-point Cartesian candidates (overhead, inner, outer).
    3. Fall back to A* over a 3D Cartesian + IK roadmap.
    """
    if _segment_free(client, q_start, q_goal, margin=margin):
        return [q_start, q_goal]

    mid_x = 0.5 * (p_start[0] + p_goal[0])
    mid_y = 0.5 * (p_start[1] + p_goal[1])
    x_min = max(workspace.get("xMin", -0.75) + 0.08, 0.14)
    x_max = min(workspace.get("xMax", 0.85) - 0.08, 0.72)
    z_max = min(workspace.get("zMax", 1.15) - 0.10, 0.92)

    via_candidates: List[List[float]] = [
        # Mid-height corridor candidates (e.g. between lower baffle and overhead duct)
        [mid_x, mid_y, 0.36],
        [mid_x, mid_y, 0.44],
        [mid_x, mid_y, 0.50],
        # Overhead arcs
        [mid_x, mid_y, min(z_max, 0.58)],
        [mid_x, mid_y, min(z_max, 0.68)],
        [mid_x, mid_y, min(z_max, 0.82)],
        # Outer X detours (around tall pillars/inner racks)
        [min(x_max, max(p_start[0], p_goal[0]) + 0.14), mid_y, 0.30],
        [min(x_max, max(p_start[0], p_goal[0]) + 0.20), mid_y, 0.34],
        [min(x_max, 0.66), mid_y, 0.32],
        [min(x_max, 0.70), mid_y, 0.40],
        # Inner X detours
        [max(x_min, 0.24), mid_y, 0.34],
        [max(x_min, 0.18), mid_y, 0.40],
        [max(x_min, 0.28), mid_y, 0.54],
    ]

    best_path: Optional[List[List[float]]] = None
    best_cost = float("inf")

    for via_pos in via_candidates:
        for q_via in _solve_ik_all(client, via_pos, yaw_mid, q_start):
            if not _pose_free(client, q_via, margin=margin):
                continue
            if _segment_free(client, q_start, q_via, margin=margin) and _segment_free(client, q_via, q_goal, margin=margin):
                cost = _joint_dist(q_start, q_via) + _joint_dist(q_via, q_goal)
                if cost < best_cost:
                    best_cost = cost
                    best_path = [q_start, q_via, q_goal]

    if best_path is not None:
        return best_path

    # Fallback: 3D Cartesian PRM + A* in joint space
    rng = random.Random(42)
    nodes: List[Tuple[List[float], List[float]]] = [(p_start, q_start), (p_goal, q_goal)]

    # Structured 3D grid samples + random samples
    xs = [0.18, 0.30, 0.44, 0.58, 0.68]
    ys = [-0.40, -0.20, 0.0, 0.20, 0.40]
    zs = [0.22, 0.38, 0.56, 0.74]
    sample_points: List[List[float]] = [[x, y, z] for x in xs for y in ys for z in zs]
    for _ in range(40):
        sample_points.append([
            rng.uniform(x_min, x_max),
            rng.uniform(-0.55, 0.55),
            rng.uniform(0.18, z_max),
        ])

    for pt in sample_points:
        sols = _solve_ik_all(client, pt, yaw_mid, q_start)
        for q in sols[:2]:
            if _pose_free(client, q, margin=margin):
                nodes.append((pt, q))
                break

    goal_idx = 1
    n = len(nodes)
    # A* search lazily checking edges
    open_heap: List[Tuple[float, int]] = [(_joint_dist(q_start, q_goal), 0)]
    g_score: Dict[int, float] = {0: 0.0}
    came_from: Dict[int, int] = {}
    closed: set[int] = set()

    while open_heap:
        _, curr = heapq.heappop(open_heap)
        if curr == goal_idx:
            path: List[List[float]] = []
            idx: Optional[int] = curr
            while idx is not None:
                path.append(nodes[idx][1])
                idx = came_from.get(idx)
            path.reverse()
            return path

        if curr in closed:
            continue
        closed.add(curr)

        p_curr, q_curr = nodes[curr]
        # Sort neighbors by joint distance to consider nearest k first
        neighbors = sorted(
            (i for i in range(n) if i != curr and i not in closed),
            key=lambda i: _joint_dist(q_curr, nodes[i][1]),
        )
        # Always prioritize checking direct connection to goal
        if goal_idx not in closed and goal_idx in neighbors:
            neighbors.remove(goal_idx)
            neighbors.insert(0, goal_idx)

        checked = 0
        for nxt in neighbors:
            if nxt != goal_idx and checked >= 14:
                break
            p_nxt, q_nxt = nodes[nxt]
            if math.dist(p_curr, p_nxt) > 0.65 and nxt != goal_idx:
                continue
            checked += 1
            if _segment_free(client, q_curr, q_nxt, margin=margin):
                tentative_g = g_score[curr] + _joint_dist(q_curr, q_nxt)
                if tentative_g < g_score.get(nxt, float("inf")):
                    came_from[nxt] = curr
                    g_score[nxt] = tentative_g
                    f_score = tentative_g + _joint_dist(q_nxt, q_goal)
                    heapq.heappush(open_heap, (f_score, nxt))

    return None


def _shortcut_path(client: AtlasClient, path: List[List[float]], margin: float) -> List[List[float]]:
    if len(path) <= 2:
        return path
    pruned = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1:
            if _segment_free(client, path[i], path[j], margin=margin):
                break
            j -= 1
        pruned.append(path[j])
        i = j
    return pruned


def _execute_joint_path(client: AtlasClient, path: List[List[float]], speed_scale: float = 1.0) -> None:
    # Preview path in 3D dashboard
    pts = []
    for q in path:
        fk = client.compute_fk(q)
        if fk.get("ok"):
            pts.append(fk["data"]["tcp"]["position"])
    if len(pts) >= 2:
        client.set_planned_path(pts)

    for q in path[1:]:
        res = client.move_joints(q, {"speedScale": speed_scale})
        if not res.get("ok"):
            raise RuntimeError(f"moveJoints failed: {res.get('code')} - {res.get('message')}")


def _sample_object_pose(client: AtlasClient, object_id: str, samples: int = 5) -> Tuple[List[float], float]:
    xs, ys, zs, yaws = [], [], [], []
    for _ in range(samples):
        pose = client.get_object_pose(object_id)["data"]
        px, py, pz = pose["position"]
        xs.append(px)
        ys.append(py)
        zs.append(pz)
        yaws.append(pose.get("yaw", 0.0))
    n = float(len(xs))
    return [sum(xs) / n, sum(ys) / n, sum(zs) / n], sum(yaws) / n


def run_mission(client: AtlasClient) -> None:
    env = client.scan_environment()["data"]
    state = client.get_robot_state()["data"]
    workspace = env["workspace"]
    dest = env["destination"]
    obj_id = dest.get("targetObjectId") or env["objects"][0]["id"]

    # Sample object pose (averages out zero-mean bounded sensor noise if enabled)
    noise_enabled = bool(env.get("sensorNoise", {}).get("enabled", False))
    obj_pos, obj_yaw = _sample_object_pose(client, obj_id, samples=5 if noise_enabled else 1)
    ox, oy, oz = obj_pos

    # Compute compact clearance height above object and destination
    pre_pick_z = min(workspace.get("zMax", 1.15) - 0.10, oz + 0.085)
    pre_pick_pos = [ox, oy, pre_pick_z]
    pick_pos = [ox, oy, oz]

    dx, dy, dz = dest["position"]
    # Release slightly above nominal center (2 mm) so box sits cleanly without colliding with platform
    place_pos = [dx, dy, dz + 0.002]
    pre_place_z = min(workspace.get("zMax", 1.15) - 0.10, dz + 0.085)
    pre_place_pos = [dx, dy, pre_place_z]

    q_home = state["joints"]
    p_home = state["endEffectorPose"]["position"]

    # 1. Plan & move from home -> pre_pick (empty-handed)
    q_pre_pick = None
    for q_cand in _solve_ik_all(client, pre_pick_pos, obj_yaw, q_home):
        if _pose_free(client, q_cand):
            q_pre_pick = q_cand
            break
    if q_pre_pick is None:
        raise RuntimeError(f"No collision-free IK for pre_pick {pre_pick_pos}")

    path_to_pick = _plan_joint_path(client, q_home, p_home, q_pre_pick, pre_pick_pos, obj_yaw, workspace)
    if path_to_pick is None:
        raise RuntimeError("Failed to plan collision-free path to pre-pick pose")
    path_to_pick = _shortcut_path(client, path_to_pick, margin=0.008)
    _execute_joint_path(client, path_to_pick, speed_scale=1.0)

    # 2. Descend to grasp pose (linear vertical approach)
    res = client.move_to_pose(
        {"position": pick_pos, "yaw": obj_yaw},
        {"mode": "linear", "speedScale": 1.0},
    )
    if not res.get("ok"):
        # Fallback to joint move if linear hits an edge case
        q_curr = client.get_joint_positions()["data"]
        q_pick = _find_connecting_joints(client, q_curr, pick_pos, obj_yaw, margin=0.002)
        if q_pick is None:
            raise RuntimeError(f"Failed to reach pick pose {pick_pos}: {res.get('message')}")
        _execute_joint_path(client, [q_curr, q_pick], speed_scale=1.0)

    # 3. Close gripper with slip-fault recovery
    grasped = False
    for attempt in range(5):
        close_res = client.close_gripper()
        grip = client.inspect_gripper()["data"]
        if close_res.get("ok") and grip.get("holdingObjectId") == obj_id:
            grasped = True
            break
        # Handle GRIPPER_SLIP_FAULT or missed grasp
        client.open_gripper()
        if attempt >= 1:
            obj_pos, obj_yaw = _sample_object_pose(client, obj_id, samples=3)
            client.move_to_pose(
                {"position": obj_pos, "yaw": obj_yaw},
                {"mode": "linear", "speedScale": 1.0},
            )

    if not grasped:
        raise RuntimeError("Failed to grasp object after retries")

    # 4. Lift to pre_pick_pos (now carrying EM-01)
    lift_res = client.move_to_pose(
        {"position": pre_pick_pos, "yaw": obj_yaw},
        {"mode": "linear", "speedScale": 1.0},
    )
    if not lift_res.get("ok"):
        q_curr = client.get_joint_positions()["data"]
        q_lift = _find_connecting_joints(client, q_curr, pre_pick_pos, obj_yaw, margin=0.005)
        if q_lift is None:
            raise RuntimeError(f"Failed to lift object: {lift_res.get('message')}")
        _execute_joint_path(client, [q_curr, q_lift], speed_scale=1.0)

    # 5. Plan & move from current (pre_pick) -> pre_place while carrying EM-01
    q_curr = client.get_joint_positions()["data"]
    p_curr = client.get_end_effector_pose()["data"]["position"]
    place_yaw = obj_yaw  # yawTolerance is null; keep wrist steady to minimize joint motion

    q_pre_place = None
    for q_cand in _solve_ik_all(client, pre_place_pos, place_yaw, q_curr):
        if _pose_free(client, q_cand, margin=0.006):
            q_pre_place = q_cand
            break
    if q_pre_place is None:
        for q_cand in _solve_ik_all(client, pre_place_pos, 0.0, q_curr):
            if _pose_free(client, q_cand, margin=0.006):
                q_pre_place = q_cand
                place_yaw = 0.0
                break
    if q_pre_place is None:
        raise RuntimeError(f"No collision-free IK for pre_place {pre_place_pos}")

    path_to_place = _plan_joint_path(client, q_curr, p_curr, q_pre_place, pre_place_pos, place_yaw, workspace, margin=0.006)
    if path_to_place is None:
        raise RuntimeError("Failed to plan collision-free path to pre-place pose")
    path_to_place = _shortcut_path(client, path_to_place, margin=0.006)
    _execute_joint_path(client, path_to_place, speed_scale=1.0)

    # 6. Descend to place pose and release
    desc_res = client.move_to_pose(
        {"position": place_pos, "yaw": place_yaw},
        {"mode": "linear", "speedScale": 1.0},
    )
    if not desc_res.get("ok"):
        q_curr = client.get_joint_positions()["data"]
        q_place = _find_connecting_joints(client, q_curr, place_pos, place_yaw, margin=0.002)
        if q_place is None:
            raise RuntimeError(f"Failed to descend to place pose: {desc_res.get('message')}")
        _execute_joint_path(client, [q_curr, q_place], speed_scale=1.0)

    open_res = client.open_gripper()
    if not open_res.get("ok"):
        raise RuntimeError(f"openGripper failed: {open_res.get('code')} - {open_res.get('message')}")

    status = client.get_mission_status()["data"]
    print(f"[python-controller] scenario={env['scenarioId']} success={status['success']} reason={status.get('reason')}")


if __name__ == "__main__":
    with AtlasClient() as atlas:
        run_mission(atlas)
