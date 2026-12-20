import os

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx
from brax import math
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
import rewards as rewards_lib
import yaml

path = os.path.dirname(os.path.abspath(__file__))
scene_path = os.path.join(path, "unitree_go2", "scene_mjx.xml")
config_path = os.path.join(path, "config.yaml")

def rand_float(rng, lower, upper, shape=()):
    return jax.random.uniform(rng, shape, minval=lower, maxval=upper)

def rand_gaussian(rng, mean, lower, upper, n_std):
    std = (upper - lower) / 4.0 * n_std
    return jp.clip(mean + std * jax.random.normal(rng, jp.shape(mean)), lower, upper)

class Go2Env(PipelineEnv):

    def __init__(self, cfg_path=config_path, xml_path=scene_path, **kwargs):
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)

        self.env_cfg = env_cfg = cfg["env_cfg"]
        self.obs_cfg = obs_cfg = cfg["obs_cfg"]
        self.reward_cfg = reward_cfg = cfg["reward_cfg"]
        self.command_cfg = command_cfg = cfg["command_cfg"]

        self.num_obs = obs_cfg["num_obs"]
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]
        self.obs_scales = obs_cfg["obs_scales"]

        # load model
        mj_model = mujoco.MjModel.from_xml_path(xml_path)
        mj_model.opt.timestep = env_cfg["sim_dt"]

        # Position actuator: force = kp*ctrl - kp*q - kd*qdot
        kp, kd = env_cfg["kp"], env_cfg["kd"]
        mj_model.actuator_gainprm[:, 0] = kp
        mj_model.actuator_biasprm[:, 1] = -kp
        mj_model.actuator_biasprm[:, 2] = -kd

        # name to indices
        names = env_cfg["dof_names"]
        jnt_ids = [mj_model.joint(n).id for n in names]
        self.qpos_ids = jp.array([mj_model.jnt_qposadr[j] for j in jnt_ids])
        self.qvel_ids = jp.array([mj_model.jnt_dofadr[j] for j in jnt_ids])
        act_joints = [int(mj_model.actuator_trnid[a, 0]) for a in range(mj_model.nu)]
        assert act_joints == jnt_ids, "actuator order does not match dof_names"

        # initial pose
        home = mj_model.keyframe("home")
        self._init_qpos = jp.array(home.qpos)
        self.base_init_pos = jp.array(home.qpos[0:3])
        self.base_init_quat = jp.array(home.qpos[3:7])
        self.default_dof_pos = jp.array(home.qpos[np.array(self.qpos_ids)])  # q_homing

        # Action targets are clipped to what the actuators accept
        self.ctrl_lo = jp.array(mj_model.actuator_ctrlrange[:, 0])
        self.ctrl_hi = jp.array(mj_model.actuator_ctrlrange[:, 1])

        # Ids reused later by rewards and termination
        self.base_body_id = mj_model.body("base").id
        self.floor_geom_id = mj_model.geom("floor").id
        self.feet_geom_ids = jp.array([mj_model.geom(n).id for n in ["FL", "FR", "RL", "RR"]])

        # hand the model to brax (MJX backend)
        sys = mjcf.load_model(mj_model)
        n_frames = int(round(env_cfg["ctrl_dt"] / env_cfg["sim_dt"]))
        super().__init__(sys, backend="mjx", n_frames=n_frames, **kwargs)

        self.max_episode_length = int(np.ceil(env_cfg["episode_length_s"] / self.dt))
        self.resampling_steps = int(np.round(env_cfg["resampling_time_s"] / self.dt))

        # observation scaling for commands
        self.commands_scale = jp.array([
            self.obs_scales["lin_vel"],
            self.obs_scales["lin_vel"],
            self.obs_scales["ang_vel"],
            self.obs_scales["height"],
        ])

        # reward functions
        self.reward_scales = {k: v * self.dt for k, v in reward_cfg["reward_scales"].items()}
        self.reward_functions = {name: getattr(rewards_lib, "reward_" + name) for name in self.reward_scales}
        self.train_commands = True

    def height_vel_scale(self, height):
        target = self.reward_cfg["base_height_target"]
        h_max = self.command_cfg["height_range"][1]
        return 0.5 + jp.abs(height - target) / (h_max - target) * 0.5

    def finish_commands(self, rng, raw_vel, height):
        vel = raw_vel * self.height_vel_scale(height)
        p_zero = self.command_cfg.get("zero_command_prob", 0.0)
        vel = jp.where(jax.random.bernoulli(rng, p_zero), jp.zeros(3), vel)
        return jp.concatenate([vel, jp.array([height])])

    def sample_commands(self, rng):
        cfg = self.command_cfg
        k_vx, k_vy, k_wz, k_h, k_zero = jax.random.split(rng, 5)
        raw_vel = jp.array([
            rand_float(k_vx, *cfg["lin_vel_x_range"]),
            rand_float(k_vy, *cfg["lin_vel_y_range"]),
            rand_float(k_wz, *cfg["ang_vel_range"]),
        ])
        height = rand_float(k_h, *cfg["height_range"])
        return self.finish_commands(k_zero, raw_vel, height)

    def resample_commands(self, rng, commands):
        cfg = self.command_cfg
        k_vx, k_vy, k_wz, k_h, k_zero = jax.random.split(rng, 5)
        prev_raw = commands[:3] / self.height_vel_scale(commands[3])
        raw_vel = jp.array([
            rand_gaussian(k_vx, prev_raw[0], *cfg["lin_vel_x_range"], 2.0),
            rand_gaussian(k_vy, prev_raw[1], *cfg["lin_vel_y_range"], 2.0),
            rand_gaussian(k_wz, prev_raw[2], *cfg["ang_vel_range"], 2.0),
        ])
        height = rand_gaussian(k_h, commands[3], *cfg["height_range"], 0.5)
        return self.finish_commands(k_zero, raw_vel, height)

    def get_quantities(self, pipeline_state, commands, actions, last_actions, last_dof_vel):
        qpos, qvel = pipeline_state.qpos, pipeline_state.qvel
        base_quat = qpos[3:7]
        euler = math.quat_to_euler(base_quat)
        return {
            "base_pos": qpos[0:3],
            "base_quat": base_quat,
            "base_lin_vel": math.rotate(qvel[0:3], math.quat_inv(base_quat)),
            "base_ang_vel": qvel[3:6],
            "roll": euler[0],
            "pitch": euler[1],
            "dof_pos": qpos[self.qpos_ids],
            "dof_vel": qvel[self.qvel_ids],
            "commands": commands,
            "actions": actions,
            "last_actions": last_actions,
            "last_dof_vel": last_dof_vel,
        }

    def get_obs(self, s):
        sc = self.obs_scales
        return jp.concatenate([
            s["base_lin_vel"] * sc["lin_vel"],                       # 3
            s["base_ang_vel"] * sc["ang_vel"],                       # 3
            jp.array([s["roll"], s["pitch"]]),                       # 2
            (s["dof_pos"] - self.default_dof_pos) * sc["dof_pos"],   # 12
            s["dof_vel"] * sc["dof_vel"],                            # 12
            s["actions"],                                            # 12
            s["commands"] * self.commands_scale,                     # 4
        ])

    def step(self, state, action):
        info = state.info
        cfg = self.env_cfg

        # apply action
        action = jp.clip(action, -cfg["clip_actions"], cfg["clip_actions"])
        exec_action = info["last_actions"] if cfg["simulate_action_latency"] else action
        target_dof_pos = exec_action * cfg["action_scale"] + self.default_dof_pos
        target_dof_pos = jp.clip(target_dof_pos, self.ctrl_lo, self.ctrl_hi)
        pipeline_state = self.pipeline_step(state.pipeline_state, target_dof_pos)

        # read robot state
        step_count = info["step"] + 1
        s = self.get_quantities(pipeline_state, info["commands"], action,
                                 info["last_actions"], info["last_dof_vel"])

        # resample commands
        rng, k_cmd, k_rand, k_reset = jax.random.split(info["rng"], 4)
        commands = info["commands"]
        if self.train_commands:
            resample = (step_count % self.resampling_steps) == 0
            resample |= jax.random.bernoulli(k_rand, self.command_cfg.get("random_resample_prob", 0.0))
            commands = jp.where(resample, self.sample_commands(k_cmd), commands)

        # termination
        done = jp.abs(s["roll"]) > cfg["termination_roll_rad"]
        done |= jp.abs(s["pitch"]) > cfg["termination_pitch_rad"]
        done |= s["base_pos"][2] < cfg["termination_min_height"]
        done = done.astype(jp.float32)

        # rewards
        rewards = {name: fn(self, s) * self.reward_scales[name] for name, fn in self.reward_functions.items()}
        reward = sum(rewards.values(), jp.zeros(()))

        # observation
        obs = self.get_obs(s)

        # carry state to the next step (cleared if the episode ended)
        zeros = jp.zeros(self.num_actions)
        info = {
            **info,
            "rng": rng,
            "step": jp.where(done, 0, step_count),
            "commands": jp.where(done, self.initial_commands(k_reset), commands),
            "last_actions": jp.where(done, zeros, action),
            "last_dof_vel": jp.where(done, zeros, s["dof_vel"]),
        }
        state.metrics.update(rewards)
        return state.replace(pipeline_state=pipeline_state, obs=obs, reward=reward, done=done, info=info)

    def initial_commands(self, rng):
        cmd = self.sample_commands(rng)
        target = self.reward_cfg["base_height_target"]
        vel = cmd[:3] / self.height_vel_scale(cmd[3]) * self.height_vel_scale(target)
        return jp.concatenate([vel, jp.array([target])])

    def reset(self, rng):
        rng, k_cmd = jax.random.split(rng)

        # robot at the home pose with zero velocity
        pipeline_state = self.pipeline_init(self._init_qpos, jp.zeros(self.sys.nv))

        zeros = jp.zeros(self.num_actions)
        commands = self.initial_commands(k_cmd)
        info = {
            "rng": rng,
            "step": jp.array(0, dtype=jp.int32),
            "commands": commands,
            "last_actions": zeros,
            "last_dof_vel": zeros,
        }

        s = self.get_quantities(pipeline_state, commands, zeros, zeros, zeros)
        obs = self.get_obs(s)
        metrics = {name: jp.zeros(()) for name in self.reward_functions}
        return State(pipeline_state, obs, jp.zeros(()), jp.zeros(()), metrics, info)

