import argparse
import os
import mujoco
import mujoco.viewer
import numpy as np

np.set_printoptions(precision=4, suppress=True)

def enum_name(enum_cls, value):
    try:
        return enum_cls(int(value)).name
    except Exception:
        return str(int(value))

def header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

def inspect(path):
    model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)

    header(f"MODEL: {path}")
    print(f"timestep            : {model.opt.timestep} s")
    print(f"integrator          : {enum_name(mujoco.mjtIntegrator, model.opt.integrator)}")
    print(f"nq (qpos size)      : {model.nq}")
    print(f"nv (qvel size)      : {model.nv}")
    print(f"nu (actuators)      : {model.nu}")
    print(f"nbody / njnt / ngeom: {model.nbody} / {model.njnt} / {model.ngeom}")
    print(f"total mass          : {mujoco.mj_getTotalmass(model):.3f} kg")

    # joints
    header("JOINTS (order matters: this is the qpos/qvel layout)")
    print(f"{'id':>3} {'name':<22} {'type':<12} {'qpos':>5} {'dof':>4} "
          f"{'limited':>8}  range [rad]          damping  armature")
    for j in range(model.njnt):
        jtype = enum_name(mujoco.mjtJoint, model.jnt_type[j])
        dof = model.jnt_dofadr[j]
        rng = model.jnt_range[j] if model.jnt_limited[j] else [np.nan, np.nan]
        print(f"{j:>3} {model.joint(j).name:<22} {jtype:<12} "
              f"{model.jnt_qposadr[j]:>5} {dof:>4} {int(model.jnt_limited[j]):>8}  "
              f"[{rng[0]:+.3f}, {rng[1]:+.3f}]   "
              f"{model.dof_damping[dof]:.3f}    {model.dof_armature[dof]:.4f}")

    # actuators
    header("ACTUATORS (order matters: this is the ctrl / action layout)")
    for a in range(model.nu):
        trn = enum_name(mujoco.mjtTrn, model.actuator_trntype[a])
        target = model.joint(model.actuator_trnid[a, 0]).name if trn == "mjTRN_JOINT" else "?"
        gain = enum_name(mujoco.mjtGain, model.actuator_gaintype[a])
        bias = enum_name(mujoco.mjtBias, model.actuator_biastype[a])

        # A position actuator is: force = kp*ctrl - kp*q - kv*qdot
        if bias == "mjBIAS_AFFINE" and model.actuator_biasprm[a, 1] < 0:
            kind = "POSITION"
            kp = model.actuator_gainprm[a, 0]
            kv = -model.actuator_biasprm[a, 2]
            gains = f"kp={kp:.2f} kd={kv:.2f}"
        elif bias == "mjBIAS_NONE":
            kind = "MOTOR(torque)"
            gains = f"gear={model.actuator_gear[a, 0]:.2f}"
        else:
            kind = "OTHER"
            gains = f"gainprm={model.actuator_gainprm[a, :3]} biasprm={model.actuator_biasprm[a, :3]}"

        ctrl = (f"[{model.actuator_ctrlrange[a, 0]:+.3f}, {model.actuator_ctrlrange[a, 1]:+.3f}]"
                if model.actuator_ctrllimited[a] else "unlimited")
        force = (f"[{model.actuator_forcerange[a, 0]:+.2f}, {model.actuator_forcerange[a, 1]:+.2f}]"
                 if model.actuator_forcelimited[a] else "unlimited")
        print(f"{a:>2} {model.actuator(a).name:<14} -> {target:<18} {kind:<14} "
              f"{gains:<20} ctrl {ctrl:<18} force {force}")

    # keyframes
    header("KEYFRAMES (looking for the homing / standing pose)")
    if model.nkey == 0:
        print("No keyframes found. We'll need to define q_homing manually.")
    for k in range(model.nkey):
        mujoco.mj_resetDataKeyframe(model, data, k)
        mujoco.mj_forward(model, data)
        name = model.key(k).name or f"<key {k}>"
        print(f"[{k}] '{name}'")
        print(f"    base position (x,y,z): {data.qpos[0:3]}")
        print(f"    base quaternion      : {data.qpos[3:7]}")
        print(f"    joint qpos (12)      : {data.qpos[7:]}")
        if model.nu:
            print(f"    ctrl                 : {model.key_ctrl[k]}")

    # collision
    header("COLLISION GEOMS (fewer = faster in MJX)")
    colliding = [g for g in range(model.ngeom)
                 if model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0]
    print(f"{len(colliding)} of {model.ngeom} geoms can collide "
          f"(explicit pairs: {model.npair}, excludes: {model.nexclude})")
    for g in colliding:
        gname = model.geom(g).name or f"<geom {g}>"
        body = model.body(model.geom_bodyid[g]).name
        gtype = enum_name(mujoco.mjtGeom, model.geom_type[g])
        print(f"   {gname:<20} body={body:<16} type={gtype:<14} "
              f"contype={model.geom_contype[g]} conaff={model.geom_conaffinity[g]} "
              f"friction={model.geom_friction[g]}")

    # sensors
    header("SENSORS")
    if model.nsensor == 0:
        print("No sensors defined (we'll read states directly from qpos/qvel).")
    for s in range(model.nsensor):
        stype = enum_name(mujoco.mjtSensor, model.sensor_type[s])
        print(f"   {model.sensor(s).name:<20} {stype:<22} dim={model.sensor_dim[s]}")

    # MJX
    header("MJX COMPATIBILITY")
    try:
        from mujoco import mjx
        mjx.put_model(model)
        print("OK: mjx.put_model succeeded.")
    except ImportError:
        print("mujoco.mjx not importable (install 'mujoco-mjx' and JAX).")
    except Exception as e:
        print(f"MJX rejected the model: {type(e).__name__}: {e}")


def view(path):
    model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)

    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    is_position = all(model.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
                      for a in range(model.nu))
    if not is_position:
        data.ctrl[:] = 0.0
        print("Note: this model uses torque motors; with zero torque it will collapse.")

    mujoco.mj_forward(model, data)

    mujoco.viewer.launch(model, data)

def main():
    parser = argparse.ArgumentParser(description="Inspect the Go2 MuJoCo model.")
    parser.add_argument("path", nargs = "?", default= "unitree_go2/scene_mjx.xml", help="unitree_go2 folder or a specific .xml file")
    parser.add_argument("--view", action="store_true", help="open the interactive viewer after inspecting")
    args = parser.parse_args()

    if os.path.isdir(args.path):
        files = [f for f in ("scene.xml", "scene_mjx.xml")
                 if os.path.exists(os.path.join(args.path, f))]
        if not files:
            raise FileNotFoundError(f"No scene.xml or scene_mjx.xml in {args.path}")
        paths = [os.path.join(args.path, f) for f in files]
        view_path = paths[-1]
    else:
        paths = [args.path]
        view_path = args.path

    if args.view:
        view(view_path)

    for p in paths:
        inspect(p)


if __name__ == "__main__":
    main()