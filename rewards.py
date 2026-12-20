import jax.numpy as jp

# Tracking of linear velocity commands (xy axes)
def reward_tracking_lin_vel(env, s):
    lin_vel_error = jp.sum(jp.square(s["commands"][:2] - s["base_lin_vel"][:2]))
    return jp.exp(-lin_vel_error / env.reward_cfg["tracking_sigma"])

# Tracking of angular velocity commands (yaw)
def reward_tracking_ang_vel(env, s):
    ang_vel_error = jp.square(s["commands"][2] - s["base_ang_vel"][2])
    return jp.exp(-ang_vel_error / env.reward_cfg["tracking_sigma"])

# Penalize z axis base linear velocity
def reward_lin_vel_z(env, s):
    return jp.square(s["base_lin_vel"][2])

# Penalize changes in actions
def reward_action_rate(env, s):
    return jp.sum(jp.square(s["last_actions"] - s["actions"]))

# Penalize joint poses far away from default pose
def reward_similar_to_default(env, s):
    return jp.sum(jp.abs(s["dof_pos"] - env.default_dof_pos))

# Penalize base height away from the commanded height
def reward_base_height(env, s):
    return jp.square(s["base_pos"][2] - s["commands"][3])