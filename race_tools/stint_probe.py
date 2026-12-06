"""Public-physics multi-lap and synthetic radar regression checks.

Pit service is an acknowledged stop on the main road, not a physical pit lane.
The side-car case injects radar beside a bend; no opponent body is simulated.
"""
import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np


def run(source, weights, track, output, *, laps=10, seed=62001, scenario="stint"):
    from simulation.grand_prix import pov
    from simulation.grand_prix.cli import load_driver
    from simulation.grand_prix.policy import Action, CarState, FrameHistory, Observation, OpponentReading, RaceSituation
    from simulation.grand_prix.race import TrackGeometry
    from simulation.grand_prix.runoff import wheel_track_excesses
    from simulation.grand_prix.time_trial import TimeTrialConfig, load_track_assets, make_env, start_pose_from_centerline
    from participants.tyre_strategy import DEFAULT_COMPOUND_SPECS, _grip_at_wear, _estimate_lap_wear
    from race_tools.benchmark import tree_digest

    identity = {"source": tree_digest(source, source=True), "weights": tree_digest(weights)}
    act = load_driver(source.resolve(), "driver:Drive", weights.resolve())
    driver = act.__self__
    assets = load_track_assets(track)
    geometry = TrackGeometry(*assets.centerline_widths.T)
    cfg = TimeTrialConfig(map_name=track, seed=seed, camera_seed=seed)
    texture, origin = pov.build_texture(geometry.xs, geometry.ys, geometry.w_left, geometry.w_right, seed=seed)
    camera = pov.PovCamera(texture, origin, width=160, height=120, supersample=2)
    env = make_env(assets, cfg)
    mandatory = scenario == "stint"
    compound = driver.choose_starting_tyre(dict(total_laps=laps, track_length_m=geometry.length_m,
        mandatory_pit=mandatory, mandatory_two_compounds=mandatory,
        pit_window_start_lap=2, pit_window_end_lap=max(2, laps-1)))
    compounds = {compound}
    history = FrameHistory()
    wear = distance = previous_station = 0.
    elapsed = offtrack_s = 0.
    excursions = 0
    outside_before = False
    times, lap_times, pit_events, side_events = [], [], [], []
    last_lap_time = 0.
    service_ticks = 0
    replacement = None
    served = False
    exits_until = -1
    side_until = -1
    side = 0
    synthetic_side_used = False
    minimum_clearance = float("inf")
    reason = "cutoff"
    last_action = Action(0., 0.)
    started = perf_counter()
    try:
        poses = start_pose_from_centerline(assets.centerline_widths)
        if scenario == "side_corner_start":
            for station in np.arange(10., geometry.length_m, .5):
                _, _, before = geometry.point_at(station-2)
                _, _, after = geometry.point_at(station+2)
                bend = math.remainder(after-before, math.tau)/4
                if abs(bend) < .25:
                    continue
                side = 1 if bend > 0 else -1
                right, left = geometry.width_at(station)
                outside_width = right if side > 0 else left
                poses[0] = geometry.point_at(station, -side*max(0., outside_width-.35))
                previous_station = geometry.project(*poses[0,:2]).s_m
                side_until, synthetic_side_used = 16, True
                side_events.append(dict(sim_time_s=0., duration_s=.8, side=side,
                    start_station_m=station, outer_edge_clearance_m=.35))
                break
            if not synthetic_side_used:
                raise ValueError("No eligible corner for the synthetic side-car start")
        state, _ = env.reset(seed=seed, options={"poses": poses})
        agent = env.unwrapped.sim.agents[0]
        if scenario == "side_corner_start":
            agent.state[3] = 3.5
            state['linear_vels_x'][0] = 3.5
        base_mu = agent.params["mu"]
        interval = cfg.control_interval_steps()
        for step in range(int(laps * 240 / cfg.physics_timestep_s)):
            x, y, yaw, speed = (float(state[k][0]) for k in ("poses_x", "poses_y", "poses_theta", "linear_vels_x"))
            if step % interval == 0:
                tick = step // interval
                lap = min(laps, int(max(0., distance) / geometry.length_m) + 1)
                if service_ticks:
                    service_ticks -= 1
                    if not service_ticks:
                        compound, wear, served = replacement, 0., True
                        compounds.add(compound)
                        exits_until = tick + 2
                        pit_events.append(dict(event="service_completed", sim_time_s=elapsed, lap=lap, compound=compound))
                grip = min(1., _grip_at_wear(DEFAULT_COMPOUND_SPECS[compound], wear)) if mandatory else 1.
                agent.params = dict(agent.params, mu=base_mu * grip)
                pit_status = "service" if service_ticks else ("exit" if tick < exits_until else "none")
                situation = RaceSituation(position=1, lap=lap, total_laps=laps, gap_ahead_m=None,
                    gap_behind_m=None, grip_fraction=grip, pit_window_open=mandatory and 2 <= lap <= laps-1,
                    pit_status=pit_status, pit_requested=bool(service_ticks), mandatory_stop_served=served,
                    tyre_compound=compound, compounds_used=tuple(sorted(compounds)),
                    two_compound_satisfied=len(compounds) >= 2)
                frame = camera.render(x, y, yaw)
                observation = Observation(frame, speed, tick, "race", tyre_wear=wear,
                    situation=situation, car_state=CarState(tyre_wear=wear, track_limit_strikes=excursions,
                    tyre_compound=compound), previous_frame=history.advance(frame, tick))
                if scenario in ("side_bend", "side_corner_start"):
                    planned_steer, _, confident = driver.geometry_plan(frame, speed)
                    if scenario == "side_bend" and not synthetic_side_used and elapsed > 3 and confident and abs(planned_steer) > .08 and speed > 2:
                        side = 1 if planned_steer > 0 else -1
                        side_until, synthetic_side_used = tick + 16, True
                        side_events.append(dict(sim_time_s=elapsed, duration_s=.8, side=side))
                    if tick < side_until:
                        observation = replace(observation, opponents=(OpponentReading(valid=True,
                            longitudinal_m=0., lateral_m=.5*side, range_m=.5, length_m=.58, width_m=.31),))
                begin = perf_counter_ns()
                action = act(observation)
                times.append((perf_counter_ns()-begin) / 1e6)
                if mandatory and action.pit_request and not service_ticks and tick >= exits_until:
                    replacement = action.pit_compound
                    if replacement not in DEFAULT_COMPOUND_SPECS:
                        reason = "invalid_pit_compound"
                        break
                    pit_events.append(dict(event="requested", sim_time_s=elapsed, lap=lap,
                        compound=replacement, wear=wear, already_served=served))
                    service_ticks = 160
                # This is a virtual service hold on the road, not pit-lane navigation.
                last_action = Action(action.steering_rad, 0. if service_ticks else action.target_speed_mps)
            control = np.array([[last_action.steering_rad, min(8., last_action.target_speed_mps)]])
            state, _, _, _, _ = env.step(control)
            elapsed = (step+1) * cfg.physics_timestep_s
            if bool(state["collisions"][0]):
                reason = "collision"
                break
            x, y, yaw = (float(state[k][0]) for k in ("poses_x", "poses_y", "poses_theta"))
            projection = geometry.project(x, y)
            ds = (projection.s_m - previous_station + geometry.length_m/2) % geometry.length_m - geometry.length_m/2
            distance += ds
            previous_station = projection.s_m
            if mandatory:
                wear = min(1., wear + max(0., ds) * _estimate_lap_wear(compound, geometry.length_m, 1., laps,
                            DEFAULT_COMPOUND_SPECS) / geometry.length_m)
            right, left = geometry.width_at(projection.s_m)
            minimum_clearance = min(minimum_clearance, left-projection.lateral_m-.155,
                                    right+projection.lateral_m-.155)
            def project_wheel(wx, wy):
                p = geometry.project(wx, wy)
                return p.s_m, p.lateral_m
            outside = max(wheel_track_excesses(x, y, yaw, project_wheel, geometry.width_at, agent.params)) > 1e-12
            excursions += int(outside and not outside_before)
            offtrack_s += cfg.physics_timestep_s if outside else 0.
            outside_before = outside
            if len(lap_times) < min(laps, int(max(0., distance) / geometry.length_m)):
                lap_times.append(round(elapsed-last_lap_time, 3))
                last_lap_time = elapsed
                print(json.dumps(dict(track=track, scenario=scenario, lap=len(lap_times),
                    lap_time_s=lap_times[-1], excursions=excursions, wear=wear)), flush=True)
            if distance >= laps * geometry.length_m:
                reason = "completed"
                break
    finally:
        env.close()
    if identity != {"source": tree_digest(source, source=True), "weights": tree_digest(weights)}:
        raise RuntimeError("Source or weights changed during the stint")
    pit_ok = not mandatory or (served and len(compounds) >= 2 and sum(e["event"] == "requested" for e in pit_events) == 1)
    report = dict(scope="custom_public_CPU_physics", track=track, scenario=scenario, seed=seed,
        requested_laps=laps, completed_laps=len(lap_times), reason=reason,
        valid=reason == "completed" and excursions == 0 and pit_ok,
        lap_times_s=lap_times, total_sim_time_s=elapsed, wall_seconds=perf_counter()-started,
        track_limit_excursions=excursions, offtrack_s=offtrack_s, minimum_center_body_margin_m=minimum_clearance,
        pit_events=pit_events, side_events=side_events, pit_contract_passed=pit_ok,
        latency=dict(actions=len(times), p95_ms=float(np.percentile(times,95)), max_ms=max(times),
                     over_50ms=sum(t >= 50 for t in times), includes_IPC=False),
        identity=identity, official_race_validated=False, physical_pit_lane_validated=False,
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        opponent_collision_bodies=False, note="Synthetic radar and virtual pit acknowledgement; tyre model uses template estimates.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "weights", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--track", required=True, choices=("Spielberg", "Silverstone", "Spa", "Zandvoort"))
    p.add_argument("--laps", type=int, default=10)
    p.add_argument("--seed", type=int, default=62001)
    p.add_argument("--scenario", choices=("stint", "side_bend", "side_corner_start"), default="stint")
    args = p.parse_args()
    if not 1 <= args.laps <= 20 or (args.scenario == "stint" and args.laps < 3):
        p.error("Use 3–20 stint laps, or 1–20 side-bend laps")
    print(json.dumps(run(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
