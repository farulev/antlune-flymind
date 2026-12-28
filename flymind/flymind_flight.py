"""Cycle-averaged flight for the centimetre/gram/second MuJoCo fly.

The six actuators cannot track the 218 Hz stroke. Use sampled wing kinematics
for the renderer and apply mean lift, thrust and attitude moments at the COM.
The controller never assigns the fly's position, orientation or velocity.
"""
import math
import sys

import mujoco
import numpy as np


def wing_poses(f, cycle=None):
    """Sample both wings relative to the thorax, without touching live data."""
    if cycle is None:
        cycle = sys.modules[type(f).__module__].WING_CYCLE
    model, th = f.model, f.bid_thorax
    data = mujoco.MjData(model)
    data.qpos[:] = f.mjd.qpos
    sides = ("left", "right")
    bodies = [model.body("wing_" + side).id for side in sides]
    joints = [[model.joint(f"wing_{axis}_{side}").qposadr[0]
               for axis in ("yaw", "roll", "pitch")] for side in sides]
    out = {side: [] for side in sides}
    qi, qrel = np.empty(4), np.empty(4)
    for k in range(10):
        angles = cycle[k * len(cycle) // 10]
        for j in joints:
            data.qpos[j] = angles  # The two sides have mirrored joint axes.
        mujoco.mj_kinematics(model, data)
        rt = data.xmat[th].reshape(3, 3).T
        mujoco.mju_negQuat(qi, data.xquat[th])
        for side, bid in zip(sides, bodies):
            pos = rt @ (data.xpos[bid] - data.xpos[th])
            mujoco.mju_mulQuat(qrel, qi, data.xquat[bid])
            out[side].append(pos.tolist() + qrel.tolist())
    return out


def _legs(f, landing):
    if landing:
        f._apply_standing_pose()
    else:
        for leg in ("T1", "T2", "T3"):
            for side in ("left", "right"):
                for joint in f.A.gait["joints"]:
                    aid = f.act_map.get(f"{joint}_{leg}_{side}")
                    if aid is None:
                        continue
                    lo, hi = f.model.actuator_ctrlrange[aid]
                    value = 0.5 * lo if joint == "femur" else 0.6 * hi if joint == "tibia" else 0.
                    f.mjd.ctrl[aid] = max(lo, min(hi, value))
    for name, aid in f.act_map.items():
        if name.startswith("adhere_claw_"):
            f.mjd.ctrl[aid] = 0.


def start_flight(f):
    f.takeoff_pending = False
    if f.flying or not f.alive or f.held_pos is not None:
        return
    f.flying = True
    f.flights += 1
    f.flight_elapsed = 0.
    f.landing_elapsed = 0.
    f.low_drive_ms = 0.
    f.launch_drive = f.flight_drive
    f.flight_turn = 0.
    f.flight_avoiding = 0.
    f.flight_landing = False
    f.touchdown_ms = 0.
    f.flight_alt = .45
    f.flight_speed = 0.
    _legs(f, False)


def end_flight(f):
    f.mjd.xfrc_applied[f.bid_thorax, :] = 0.
    f.flying = False
    f._apply_standing_pose()


def update_flight(f, dt_ms, turn_cmd):
    """Update steering and phase once per motor tick. Return airborne state."""
    f.flight_elapsed += dt_ms
    f.flight_turn = turn_cmd
    if not f.alive or f.held_pos is not None:
        end_flight(f)
        return False

    # These are motor-controller gains, not measured aerodynamic constants.
    # DNa08/DNg02 also spike at rest, so compare to this animal's own
    # pre-takeoff rate. Wing power uses the mapped DLM/DVM pool and the
    # 5 Hz half activation from src/sim/motor.js. No random flight duration.
    ph = f.physio
    reserve = min(f.vitality, f.energy, ph["hydration"], 1. - ph["sleep_pressure"])
    wing = -math.expm1(-math.log(2.) * f.wing_power / 5.)
    drive = f.flight_drive / max(.001, f.flight_drive + f.launch_drive)
    escape = min(1., max(f.dn_rates["escape"], f.dn_rates["takeoff"]) / 70.)
    # Brief launch impulse allows an explicit takeoff even before the
    # low-pass readouts have accumulated spikes. It cannot sustain flight.
    launch = max(0., 1. - f.flight_elapsed / 250.)
    power = min(1., max(launch, .7 * drive + .3 * wing + .25 * escape))
    available = math.sqrt(min(1., max(0., reserve / .8)))
    f.flight_speed = 15. * available * math.sqrt(power)
    f.flight_alt = .35 + .37 * available * power
    # Integrate the competition between walking and airborne output. A
    # transient low count in a single readout is not a landing command.
    walk = f.dn_rates["fwd"]
    food_search = f.food_odor * ph["snpf"] * (1. - ph["crop_fill"])
    descend = (f.flight_drive + f.wing_power < .1 or
               (walk > f.flight_drive and drive < .45 and escape < .4) or
               (food_search > .10 and f.dn_rates["mn9"] > 18. and walk > 1. and escape < .4))
    if f.flight_elapsed > 250. and descend:
        f.low_drive_ms += dt_ms
    else:
        f.low_drive_ms = max(0., f.low_drive_ms - dt_ms * .5)
    if not f.flight_landing and (f.low_drive_ms >= 160. or reserve < .12 or
                                 (f.flight_elapsed > 250. and f.on_food) or f.flight_elapsed > 6000.):
        f.flight_landing = True
        _legs(f, True)
    if f.flight_landing:
        f.landing_elapsed += dt_ms
        # Transfer weight over several motor updates. The feet extend before
        # the body touches down, and adhesion builds as wing support fades.
        if f.touchdown_ms or f.mjd.xpos[f.bid_thorax, 2] < .15:
            f.touchdown_ms += dt_ms
            for name, aid in f.act_map.items():
                if name.startswith("adhere_claw_"):
                    f.mjd.ctrl[aid] = .95 * min(1., f.touchdown_ms / 64.)
        if f.touchdown_ms >= 64. or f.landing_elapsed >= 600.:
            end_flight(f)
    return f.flying


def flight_forces(f):
    """Update the external wrench every two ms, held across solver substeps."""
    d, th = f.mjd, f.bid_thorax
    r = d.xmat[th]
    x, y, z = d.subtree_com[th]
    vx, vy, vz, wx, wy, wz = d.qvel[:6]
    mass = f.model.body_subtreemass[th]
    gravity = -f.model.opt.gravity[2]
    yaw = math.atan2(r[3], r[0])
    hx, hy = math.cos(yaw), math.sin(yaw)
    env = f.env.get("arena", {})
    radius = env.get("radius", 4.)
    landing = f.flight_landing
    speed = (1.5 * min(1., max(0., (z - .15) / .25)) if landing
             else f.flight_speed * min(1., .18 + f.flight_elapsed / 140.))
    turn = 0. if landing else max(-11., min(11., f.flight_turn * 11.))
    ux, uy = speed * hx, speed * hy

    # Start banking before the wall. Keep the chosen side through a saccade,
    # and remove the outward part of the target velocity as clearance falls.
    dist = math.hypot(x, y)
    gap = radius - dist
    if False and gap < 1.6 and dist > .001:  # scripted flight wall avoidance off: brain steering only
        nx, ny = x / dist, y / dist
        alignment = hx * nx + hy * ny
        if not landing and alignment > -.45:
            if not f.flight_avoiding:
                f.flight_avoiding = 1. if hy * nx - hx * ny >= 0. else -1.
            avoid = min(1., max(0., (1.6 - gap) / 1.1))
            turn += (f.flight_avoiding * 16. - turn) * avoid
        else:
            f.flight_avoiding = 0.
        correction = max(0., speed * alignment - 16. * (gap - .44))
        ux -= correction * nx
        uy -= correction * ny
    else:
        f.flight_avoiding = 0.

    target_z = min(f.flight_alt, env.get("wallHeight", 1.4) - .18)
    uz = -min(4., max(.65, 12. * (z - .11))) if landing else max(-4., min(5., 14. * (target_z - z)))
    fx = mass * 36. * (ux - vx)
    fy = mass * 36. * (uy - vy)
    fz = mass * (gravity + 43. * (uz - vz))
    scale = min(1., 2.2 * mass * gravity / max(1e-10, math.sqrt(fx*fx + fy*fy + fz*fz)))
    if f.touchdown_ms:
        scale *= max(0., 1. - f.touchdown_ms / 64.)
    fx *= scale
    fy *= scale
    fz *= scale

    # Stabilise roll and pitch while turning around the world vertical.
    bank = -math.atan2(speed * turn, gravity)
    pitch = .07 if landing else .23
    ax = 3500. * (bank - math.atan2(r[7], r[8])) - 110. * (wx - r[6] * turn)
    ay = 3500. * (math.asin(max(-1., min(1., r[6]))) - pitch) - 110. * (wy - r[7] * turn)
    az = 84. * (r[8] * turn - wz)
    u = r[0]*ax + r[1]*ay + r[2]*az
    v = r[3]*ax + r[4]*ay + r[5]*az
    w = r[6]*ax + r[7]*ay + r[8]*az
    # Composite inertia about subtree COM (world frame), already computed by MuJoCo.
    xx, yy, zz, xy, xz, yz = d.crb[th, :6]
    rx, ry, rz = d.subtree_com[th] - d.xipos[th]
    d.xfrc_applied[th] = (fx, fy, fz,
        xx*u + xy*v + xz*w + ry*fz - rz*fy,
        xy*u + yy*v + yz*w + rz*fx - rx*fz,
        xz*u + yz*v + zz*w + rx*fy - ry*fx)

