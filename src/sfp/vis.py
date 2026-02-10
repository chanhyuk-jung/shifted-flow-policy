import collections
import copy
import os
import shutil
from pathlib import Path

import click
import cv2
import diffusion
import matplotlib.pyplot as plt
import numpy as np
import rolling_diffusion
import torch
import utils
from async_vector_env import AsyncVectorEnv
from models import obs_encoders
from models.unet import ConditionalUNet
from norm_fn import normalize_data, unnormalize_data
from push_t.envs import PushTImageEnv
from tqdm import tqdm, trange

# parameters
pred_horizon = 16
obs_horizon = 2
action_horizon = 8
# |o|o|                             observations: 2
# | |a|a|a|a|a|a|a|a|               actions executed: 8
# |p|p|p|p|p|p|p|p|p|p|p|p|p|p|p|p| actions predicted: 16
num_epochs = 3050
batch_size = 64
num_clean = 5
num_steps = 10
init_prob = 0.2


@click.group()
def cli():
    pass


@cli.command()
@click.option("--ckpt", type=Path, required=True)
@click.option("--out_dir", type=Path, required=True)
@click.option("--num_envs", default=50)
def rolling(ckpt, out_dir, num_envs):
    ckpt = torch.load(ckpt, weights_only=False)

    stats = ckpt["stats"]

    shape_meta = {
        "obs": {
            "image": {
                "shape": [3, 96, 96],
                "type": "rgb",
            },
            "agent_pos": {
                "shape": [2],
                "type": "low_dim",
            },
        },
        "action": {"shape": [2]},
    }

    crop_shape = [76, 76]

    device = torch.device("cuda")

    obs_encoder = obs_encoders.build(shape_meta, crop_shape)
    obs_encoder = obs_encoder.to(device)
    obs_encoder.load_state_dict(ckpt["obs_encoder"])

    model = ConditionalUNet(
        2,
        obs_encoder.output_shape()[0] * obs_horizon,
        diffusion_step_embed_dim=256,
        down_dims=[512, 1024, 2048],
        kernel_size=5,
        n_groups=8,
    ).to(device)
    model.load_state_dict(ckpt["model"])

    rolling = rolling_diffusion.RollingDiffusion(
        model,
        num_features=2,
        num_clean=num_clean,
        num_steps=num_steps,
        window_size=pred_horizon,
        init_prob=init_prob,
    ).to(device)

    envs = AsyncVectorEnv([lambda: PushTImageEnv()] * num_envs, shared_memory=False)

    def predict_action(obs_deque):
        images = np.stack([x["image"] for x in obs_deque], axis=1)
        agent_poses = np.stack([x["agent_pos"] for x in obs_deque], axis=1)

        nagent_poses = normalize_data(agent_poses, stats=stats["agent_pos"])
        nimages = images / 255 * 2 - 1

        # device transfer
        nimages = torch.from_numpy(nimages).to(device, dtype=torch.float32)
        # (2,3,96,96)
        nagent_poses = torch.from_numpy(nagent_poses).to(device, dtype=torch.float32)
        # (2,2)

        with torch.no_grad():
            obs = utils.dict_apply(
                {"image": nimages, "agent_pos": nagent_poses},
                lambda x: x[:, :obs_horizon, ...].reshape(-1, *x.shape[2:]),
            )
            obs = obs_encoder.eval()(obs)
            obs = obs.reshape(num_envs, -1)

            action_pred = rolling.sample(obs)

        naction = action_pred.cpu().numpy()
        action_pred = unnormalize_data(naction, stats=stats["action"])
        return action_pred

    rolling.window = None

    seed = 10_000
    imgs, actions, lengths = rollout_with_actions(envs, seed, predict_action)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, length in enumerate(lengths):
        frames = imgs[i, : int(length)]
        action = actions[i, : int(length)]

        video_path = utils.save_video(os.path.join(out_dir, f"{i}.mp4"), frames, fps=10)

        np_path = os.path.join(out_dir, f"{i}.npy")
        np.save(np_path, action)

        save_as_fig(video_path, np_path, out_dir / f"{i}.pdf")


def save_as_fig(video_path, np_path, path):
    vidcap = cv2.VideoCapture(video_path)
    actions = np.load(np_path)

    success, image = vidcap.read()
    count = 0

    renders = []
    while success:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if count % 40 == 0:
            trajectory = actions[count] / 512
            trajectory *= image.shape[0]
            raw_image = copy.deepcopy(image)
            for i, pos in enumerate(trajectory):
                x, y = pos
                cv2.circle(
                    image, [int(x), int(y)], 8, (80, 255 * i / len(trajectory), 255), -1
                )
            renders.append(image)

        success, image = vidcap.read()
        count += 1

    if len(renders) < 8:
        renders += [raw_image] * (8 - len(renders))

    fig, axs = plt.subplots(1, 8, figsize=(20, 5))

    if len(renders) < 8:
        renders += [raw_image] * (8 - len(renders))

    steps = list(range(0, 300, 40))
    for i in range(8):
        axs[i].set_xticks([])
        axs[i].set_yticks([])

        axs[i].set_xlabel(f"$k={steps[i]}$")

        axs[i].imshow(renders[i])

    plt.savefig(path, format="pdf", bbox_inches="tight")
    plt.close()


@cli.command()
@click.option("--ckpt", type=Path, required=True)
@click.option("--out_dir", type=Path, required=True)
@click.option("--num_envs", default=50)
def dp(ckpt, out_dir, num_envs):
    ckpt = torch.load(ckpt, weights_only=False)

    stats = ckpt["stats"]

    shape_meta = {
        "obs": {
            "image": {
                "shape": [3, 96, 96],
                "type": "rgb",
            },
            "agent_pos": {
                "shape": [2],
                "type": "low_dim",
            },
        },
        "action": {"shape": [2]},
    }

    crop_shape = [76, 76]

    device = torch.device("cuda")

    obs_encoder = obs_encoders.build(shape_meta, crop_shape)
    obs_encoder = obs_encoder.to(device)
    obs_encoder.load_state_dict(ckpt["obs_encoder"])

    model = ConditionalUNet(
        2,
        obs_encoder.output_shape()[0] * obs_horizon,
        diffusion_step_embed_dim=256,
        down_dims=[512, 1024, 2048],
        kernel_size=5,
        n_groups=8,
    ).to(device)
    model.load_state_dict(ckpt["model"])

    betas = diffusion.cosine_beta_schedule(100)
    ddpm = diffusion.DDPM(betas).to(device)

    envs = AsyncVectorEnv([lambda: PushTImageEnv()] * num_envs, shared_memory=False)

    def predict_action(obs_deque):
        images = np.stack([x["image"] for x in obs_deque], axis=1)
        agent_poses = np.stack([x["agent_pos"] for x in obs_deque], axis=1)

        nagent_poses = normalize_data(agent_poses, stats=stats["agent_pos"])
        nimages = images / 255 * 2 - 1

        # device transfer
        nimages = torch.from_numpy(nimages).to(device, dtype=torch.float32)
        # (2,3,96,96)
        nagent_poses = torch.from_numpy(nagent_poses).to(device, dtype=torch.float32)
        # (2,2)

        with torch.no_grad():
            obs = utils.dict_apply(
                {"image": nimages, "agent_pos": nagent_poses},
                lambda x: x[:, :obs_horizon, ...].reshape(-1, *x.shape[2:]),
            )
            obs = obs_encoder.eval()(obs)
            obs = obs.reshape(num_envs, -1)

            x_t = torch.randn(num_envs, pred_horizon, 2, device=device)

            for i in trange(ddpm.T, 0, -1, leave=False):
                t = torch.full((num_envs,), i, device=device, dtype=torch.long)

                pred = model.eval()(x_t, t, obs)
                x_start = ddpm.x_start_from_noise(x_t, t, pred)
                x_t = ddpm.denoise(x_start, x_t, t)

        naction = x_t[:, obs_horizon - 1 :].cpu().numpy()
        action_pred = unnormalize_data(naction, stats=stats["action"])
        return action_pred

    seed = 10_000

    imgs, actions, lengths = rollout_with_actions(envs, seed, predict_action)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, length in enumerate(lengths):
        frames = imgs[i, : int(length)]
        action = actions[i, : int(length) - 1]

        video_path = utils.save_video(os.path.join(out_dir, f"{i}.mp4"), frames, fps=10)

        np_path = os.path.join(out_dir, f"{i}.npy")
        np.save(np_path, action)

        save_as_fig(video_path, np_path, out_dir / f"{i}.pdf")


def rollout_with_actions(envs, seed, predict_action):
    obs, info = envs.reset(seed=seed)

    # keep a queue of last 2 steps of observations
    obs_deque = collections.deque([obs] * obs_horizon, maxlen=obs_horizon)
    # save visualization and rewards
    imgs = [np.stack(envs.render(mode="rgb_array"), axis=0)]
    terminated = np.array(False)
    step_idx = 0
    max_steps = 300

    num_envs = imgs[0].shape[0]
    lengths = np.ones(num_envs)

    actions = []
    with tqdm(total=max_steps, leave=False) as pbar:
        while not terminated.all():
            action = predict_action(obs_deque)
            actions.append(action)

            obs, reward, terminated, truncated, info = envs.step(action[:, 0])

            obs_deque.append(obs)

            imgs.append(np.stack(envs.render(mode="rgb_array"), axis=0))

            lengths += ~terminated

            # update progress bar
            step_idx += 1
            pbar.update(1)

            if step_idx >= max_steps:
                break

    imgs = np.stack(imgs, axis=1)
    actions = np.stack(actions, axis=1)

    return imgs, actions, lengths


if __name__ == "__main__":
    cli()
