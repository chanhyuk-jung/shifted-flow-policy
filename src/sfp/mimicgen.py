import collections
import os

os.environ["PYOPENGL_PLATFORM"] = "osmesa"
os.environ["MUJOCO_GL"] = "osmesa"

import multiprocessing as mp

import gym
import h5py
import mimicgen  # noqa
import numpy as np
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils
import torch
from einops import rearrange
from gym import spaces
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset
from tqdm import tqdm

from . import utils
from .norm_fn import get_data_stats, normalize_data
from .replay_buffer import create_sample_indices, sample_sequence

shape_meta = {
    "obs": {
        "agentview_image": {
            "shape": [3, 84, 84],
            "type": "rgb",
        },
        "robot0_eye_in_hand_image": {
            "shape": [3, 84, 84],
            "type": "rgb",
        },
        "robot0_eef_pos": {
            "shape": [3],
            "type": "low_dim",
        },
        "robot0_eef_quat": {
            "shape": [4],
            "type": "low_dim",
        },
        "robot0_gripper_qpos": {
            "shape": [2],
            "type": "low_dim",
        },
    },
    "action": {"shape": [10]},
}

crop_shape = [74, 74]


def to_abs(args):
    key, states, actions, env_meta = args

    env = env_from_meta(env_meta, enable_render=False)
    env = MimicgenWrapper(env)
    unwrapped_env = env.env

    positions = []
    orientations = []

    actions = actions.reshape(*actions.shape[:-1], 7)

    for action, state in zip(actions, states):
        unwrapped_env.reset_to({"states": state})

        robot = unwrapped_env.env.robots[0]

        robot.control(action, policy_step=True)

        controller = robot.controller
        goal_pos = controller.goal_pos
        goal_ori = controller.goal_ori[:2].reshape(-1)

        positions.append(goal_pos)
        orientations.append(goal_ori)

        if unwrapped_env.is_success()["task"]:
            break

    positions = np.stack(positions)
    orientations = np.stack(orientations)
    gripper = actions[: len(positions), [-1]]

    abs_actions = np.concatenate([positions, orientations, gripper], axis=-1)

    return key, abs_actions


def preprocess(dataset_path, num_workers=None):
    f = h5py.File(dataset_path, "r+")
    dset = f["data"]

    init_obs_utils()

    data = []
    for key in tqdm(dset.keys()):
        actions = dset[key]["actions"][:]
        data.append((key, dset[key]["states"][:], actions))

    env_meta = env_meta_from_dataset(dataset_path, delta_control=True)

    with mp.Pool(num_workers) as pool:
        results = pool.imap_unordered(
            to_abs,
            [(key, states, actions, env_meta) for key, states, actions in data],
        )

        for key, abs_actions in tqdm(results, total=len(data)):
            dset[key]["abs_actions"] = abs_actions

    obs = {}
    for key in shape_meta["obs"]:
        obs[key] = []

    actions = []
    episode_ends = [0]

    for key in tqdm(dset.keys(), leave=False):
        demo = dset[key]

        length = len(demo["abs_actions"])

        actions.append(demo["abs_actions"][:length])

        for k in shape_meta["obs"]:
            obs[k].append(demo["obs"][k][:length])

        episode_ends.append(episode_ends[-1] + length)

        del dset[key]

    actions = np.concatenate(actions)
    dset.create_dataset("actions", data=actions, chunks=(1, *actions.shape[1:]))

    for key, value in obs.items():
        value = np.concatenate(value)
        dset.create_dataset(key, data=value, chunks=(1, *value.shape[1:]))

    f.create_group("meta")
    f["meta"]["episode_ends"] = np.array(episode_ends[1:])

    f.close()


def download(path, dataset_name):
    dataset_path = utils.download(
        f"https://huggingface.co/datasets/amandlek/mimicgen_datasets/resolve/main/{dataset_name}.hdf5",
        os.path.join(path, f"{dataset_name.split('/')[0]}"),
    )
    return dataset_path


class MimicgenReplayBuffer(Dataset):
    def __init__(
        self,
        dataset_path,
        pred_horizon,
        obs_horizon,
        action_horizon,
        pad_before=None,
        pad_after=None,
    ):
        f = h5py.File(dataset_path, "r")
        dset = f["data"]

        episode_ends = f["meta"]["episode_ends"][:]

        if pad_before is None:
            pad_before = obs_horizon - 1

        if pad_after is None:
            pad_after = pred_horizon - action_horizon

        # compute start and end of each state-action sequence
        # also handles padding
        indices = create_sample_indices(
            episode_ends=episode_ends,
            sequence_length=pred_horizon,
            pad_before=pad_before,
            pad_after=pad_after,
        )

        pos = dset["actions"][..., :3]
        train_data = {"actions": pos}

        for key in shape_meta["obs"].keys():
            if key.endswith("pos"):
                train_data[key] = dset[key][:]

        stats = dict()
        for key, data in tqdm(train_data.items(), leave=False):
            stats[key] = get_data_stats(data)

        self.shape_meta = shape_meta
        self.dset = dset
        self.indices = indices
        self.stats = stats
        self.pred_horizon = pred_horizon
        self.obs_horizon = obs_horizon

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        # get the start/end indices for this datapoint
        buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx = (
            self.indices[idx]
        )

        sample = sample_sequence(
            train_data=self.dset,
            sequence_length=self.pred_horizon,
            buffer_start_idx=buffer_start_idx,
            buffer_end_idx=buffer_end_idx,
            sample_start_idx=sample_start_idx,
            sample_end_idx=sample_end_idx,
        )

        for key in sample.keys():
            value = sample[key]

            if key == "actions":
                pos = value[..., :3]
                pos = normalize_data(pos, self.stats[key])
                value[..., :3] = pos

                value = value.astype(np.float32)
            else:
                value = value[: self.obs_horizon]

                if key in self.stats.keys():
                    value = normalize_data(value, self.stats[key]).astype(np.float32)
                elif key.endswith("image"):
                    value = np.moveaxis(value, -1, 1).astype(np.float32) / 255 * 2 - 1
                else:
                    value = value.astype(np.float32)

            sample[key] = value

        actions = sample.pop("actions")

        return actions, sample


class MimicgenDataset(Dataset):
    def __init__(self, dataset_path, window_size, obs_horizon):
        f = h5py.File(dataset_path, "r")
        dset = f["data"]

        episode_ends = f["meta"]["episode_ends"][:]
        indices = []
        for idx in range(len(episode_ends)):
            hard_start_idx = 0 if idx == 0 else episode_ends[idx - 1]
            hard_end_idx = episode_ends[idx]

            for start_idx in range(hard_start_idx, hard_end_idx):
                soft_end_idx = min(start_idx + window_size, hard_end_idx)
                obs_start_idx = max(start_idx + 1 - obs_horizon, start_idx)
                indices.append((start_idx, soft_end_idx, obs_start_idx))
        self.indices = indices

        pos = dset["actions"][..., :3]
        train_data = {"actions": pos}

        for key in shape_meta["obs"].keys():
            if key.endswith("pos"):
                train_data[key] = dset[key][:]

        stats = dict()
        for key, data in tqdm(train_data.items(), leave=False):
            stats[key] = get_data_stats(data)

        self.shape_meta = shape_meta
        self.dset = dset
        self.stats = stats
        self.window_size = window_size
        self.obs_horizon = obs_horizon

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start_idx, soft_end_idx, obs_start_idx = self.indices[idx]

        raw = self.dset["actions"][start_idx:soft_end_idx]

        if len(raw) < self.window_size:
            raw = np.concatenate(
                [
                    raw,
                    np.tile(
                        raw[-1],
                        [self.window_size - len(raw), *[1 for _ in raw.shape[1:]]],
                    ),
                ],
                axis=0,
            )

        actions = raw

        pos = actions[..., :3]
        pos = normalize_data(pos, self.stats["actions"])
        actions[..., :3] = pos
        actions = actions.astype(np.float32)

        obs = {}
        for key in self.shape_meta["obs"].keys():
            raw = self.dset[key][obs_start_idx : start_idx + 1]

            if len(raw) < self.obs_horizon:
                padding = np.tile(
                    raw[0],
                    [
                        self.obs_horizon - len(raw),
                        *[1 for _ in range(len(raw.shape[1:]))],
                    ],
                )
                raw = np.concatenate([padding, raw], axis=0)

            if key in self.stats.keys():
                raw = normalize_data(raw, self.stats[key]).astype(np.float32)
            elif key.endswith("image"):
                raw = np.moveaxis(raw, -1, 1).astype(np.float32) / 255 * 2 - 1
            else:
                raw = raw.astype(np.float32)

            obs[key] = raw

        return actions, obs


def init_obs_utils():
    dummy_spec = dict(
        obs=dict(
            low_dim=["robot0_eef_pos"],
            rgb=["robot0_eye_in_hand", "agentview_image"],
        ),
    )
    ObsUtils.initialize_obs_utils_with_obs_specs(obs_modality_specs=dummy_spec)


def env_meta_from_dataset(dataset_path, delta_control=False):
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path)
    env_meta["env_kwargs"]["controller_configs"]["control_delta"] = delta_control
    return env_meta


def env_from_meta(env_meta, enable_render=True):
    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta,
        render=False,
        render_offscreen=enable_render,
        use_image_obs=enable_render,
    )
    env.env.hard_reset = False

    return env


def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """
    Converts 6D rotation representation by Zhou et al. [1] to rotation matrix
    using Gram--Schmidt orthogonalization per Section B of [1].
    Args:
        d6: 6D rotation representation, of size (*, 6)

    Returns:
        batch of rotation matrices of size (*, 3, 3)

    [1] Zhou, Y., Barnes, C., Lu, J., Yang, J., & Li, H.
    On the Continuity of Rotation Representations in Neural Networks.
    IEEE Conference on Computer Vision and Pattern Recognition, 2019.
    Retrieved from http://arxiv.org/abs/1812.07035
    """

    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / np.linalg.norm(a1, keepdims=True, axis=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, keepdims=True, axis=-1)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack((b1, b2, b3), axis=-2)


def rollout(predict_action, envs, obs_horizon, seed, *, max_steps=400):
    obs, info = envs.reset(seed=10_000)

    obs_deque = collections.deque([obs] * obs_horizon, maxlen=obs_horizon)

    imgs = [np.stack(envs.render(mode="rgb_array"), axis=0)]
    rewards = list()
    terminated = np.array(False)
    step_idx = 0

    num_envs = imgs[0].shape[0]
    lengths = np.ones(num_envs)

    with tqdm(total=max_steps, leave=False) as pbar:
        while not terminated.all():
            actions = predict_action(obs_deque)

            batch_size = actions.shape[0]

            actions = rearrange(actions, "b t c -> (b t) c")

            pos = actions[..., :3]
            rot = actions[..., 3:9]
            mat = rotation_6d_to_matrix(rot)
            axis_angle = Rotation.from_matrix(mat).as_rotvec()
            gripper = actions[..., [-1]]

            actions = np.concatenate([pos, axis_angle, gripper], axis=-1)

            actions = rearrange(actions, "(b t) c -> t b c", b=batch_size)

            for action in actions:
                obs, reward, terminated, truncated, info = envs.step(action)

                obs_deque.append(obs)

                # and reward/vis
                rewards.append(reward)
                imgs.append(np.stack(envs.render(mode="rgb_array"), axis=0))

                lengths += ~terminated

                # update progress bar
                step_idx += 1
                pbar.update(1)
                pbar.set_postfix(avg_score=np.stack(rewards, axis=1).max(axis=1).mean())

                if step_idx >= max_steps:
                    terminated = torch.tensor(True)
                    break

    imgs = np.stack(imgs, axis=1)

    frames = []
    for img, length in zip(imgs, lengths):
        frames.append(img[: int(length)])

    return np.stack(rewards, axis=1), frames


class MimicgenWrapper(gym.Env):
    def __init__(self, env):
        self.env = env

        obs_spaces = {}
        for key, meta in shape_meta["obs"].items():
            if meta["type"] == "rgb":
                low = 0
                high = 1
                dtype = np.float32
            elif meta["type"] == "low_dim":
                low = -1
                high = 1
                dtype = np.float64

            obs_spaces[key] = spaces.Box(
                low=low, high=high, shape=meta["shape"], dtype=dtype
            )

        self.observation_space = spaces.Dict(obs_spaces)
        self.action_space = spaces.Box(
            low=-1,
            high=1,
            shape=shape_meta["action"]["shape"],
            dtype=np.float64,
        )

        self.shape_meta = shape_meta

    def filter_obs(self, obs):
        filtered_obs = {}
        for key, value in obs.items():
            if key in self.shape_meta["obs"].keys():
                filtered_obs[key] = value
        return filtered_obs

    def reset(self, seed):
        np.random.seed(seed=seed)
        obs = self.env.reset()
        filtered_obs = self.filter_obs(obs)
        return filtered_obs, {}

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        filtered_obs = self.filter_obs(obs)
        done = self.env.is_success()["task"]
        return (filtered_obs, reward, done, False, info)

    def render(self, mode="rgb_array", height=256, width=256, camera_name="agentview"):
        return self.env.render(
            mode=mode, height=height, width=width, camera_name=camera_name
        )
