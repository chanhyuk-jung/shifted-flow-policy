import copy
import os
import random
import zipfile
from itertools import chain

import click
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm, trange

from . import push_t, shifted_flow, utils
from .async_vector_env import AsyncVectorEnv
from .lr_schedulers import get_cosine_schedule_with_warmup
from .models import obs_encoders
from .models.ema import EMA
from .models.sdp_unet import TimeConditionalUNet
from .norm_fn import normalize_data, unnormalize_data

torch.backends.cudnn.deterministic = True

# parameters
pred_horizon = 16
obs_horizon = 2
action_horizon = 8
num_features = 2

num_envs = 50
num_epochs = 3000
num_repeats = 10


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


@click.group()
def cli():
    pass


@cli.command()
@click.option("--seed", default=42, help="name of hdf5 file")
@click.option("--log-dir", default="logs", help="directory to save logs")
@click.option("--window-size", default=16, help="window size")
@click.option("--obs-horizon", default=2, help="observation horizon")
@click.option("--last-prob", default=0.8, help="probability to sample last step")
@click.option("--batch-size", default=64, help="batch size")
@click.option("--num-epochs", default=3000, help="batch size")
@click.option("--device", default="cuda", help="device")
@click.option("--data-root", default="data", help="data root")
def train(
    seed,
    log_dir,
    window_size,
    obs_horizon,
    last_prob,
    batch_size,
    num_epochs,
    device,
    data_root,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    os.makedirs(log_dir, exist_ok=True)

    dataset_path = os.path.join(data_root, "pusht/pusht_cchi_v7_replay.zarr")

    if not os.path.exists(dataset_path):
        zip_path = utils.download(
            "https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip",
            data_root,
        )
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall("./data")

    dataset = push_t.PushTDataset(
        dataset_path=dataset_path,
        window_size=window_size,
        obs_horizon=obs_horizon,
    )

    stats = dataset.stats

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=4,
        shuffle=True,
        pin_memory=True,
        drop_last=True,
    )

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

    device = torch.device(device)

    obs_encoder = obs_encoders.build(shape_meta, crop_shape)
    obs_encoder = obs_encoder.to(device)
    obs_encoder.train()

    ema_obs_encoder = EMA(copy.deepcopy(obs_encoder))

    model = TimeConditionalUNet(
        2,
        obs_encoder.output_shape()[0] * obs_horizon,
        diffusion_step_embed_dim=256,
        down_dims=[512, 1024, 2048],
        kernel_size=5,
        n_groups=8,
        window_size=window_size,
        drop_rate=0.1,
    )
    model = model.to(device)
    model.train()

    ema_model = EMA(copy.deepcopy(model))

    step = 0

    optimizer = AdamW(
        chain(model.parameters(), obs_encoder.parameters()),
        lr=1e-4,
        betas=(0.95, 0.999),
        weight_decay=1e-6,
    )

    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=500,
        num_training_steps=len(dataloader) * num_epochs,
        last_epoch=step - 1,
    )

    envs = AsyncVectorEnv(
        [lambda: push_t.PushTImageEnv()] * num_envs, shared_memory=False
    )

    flow = shifted_flow.RollingFlow(window_size, num_features=2).to(device)

    init = False
    x_t = None

    def predict_action(obs_deque):
        nonlocal init, x_t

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
            obs = ema_obs_encoder.averaged_model.eval()(obs)
            obs = obs.reshape(num_envs, -1)

            if not init:
                x_1, x_t = flow.init(num_envs, ema_model.averaged_model.eval(), obs)
                init = True
            else:
                x_1, x_t = flow.step(ema_model.averaged_model.eval(), x_t, obs)

        action_pred = x_1[:, None].cpu().numpy()
        action_pred = unnormalize_data(action_pred, stats=stats["action"])
        return action_pred

    wandb.init(project="Push-T", name=os.path.basename(log_dir))

    best_score = 0

    for epoch in trange(num_epochs):
        for x_1, obs in tqdm(dataloader, leave=False):
            model.train()
            obs_encoder.train()

            obs = utils.dict_apply(obs, lambda x: x.to(device))
            x_1 = x_1.to(device)

            obs = utils.dict_apply(obs, lambda x: x.reshape(-1, *x.shape[2:]))
            obs = obs_encoder(obs)
            obs = obs.reshape(batch_size, -1)

            t = torch.rand(len(x_1)).to(device)
            t_w = flow.reparam(t)

            timesteps = flow.t

            def compute_loss(t_w):
                x_t, dx_t = flow.sample_x_t(x_1, t_w)
                loss = F.mse_loss(model(x_t, t_w, obs), dx_t)
                return loss

            loss = compute_loss(t_w) + compute_loss(
                timesteps[-2][None].repeat(batch_size, 1)
            )
            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

            ema_model.step(model)
            ema_obs_encoder.step(obs_encoder)

            lr_scheduler.step()

            step += 1

            if step % 100 == 0:
                wandb.log({"train/loss": loss}, step=step)
                wandb.log({"train/lr": lr_scheduler.get_last_lr()[0]}, step=step)

        if epoch % 50 == 0:
            rewards, batched_frames = push_t.rollout(
                predict_action,
                envs,
                obs_horizon=obs_horizon,
                seed=10_000,
            )

            init = False

            score = rewards.max(axis=1)
            mean_score = score.mean()
            success_rate = (score == 1.0).mean()

            wandb.log(
                {"test/mean_score": mean_score, "test/success_rate": success_rate},
                step=step,
            )

            media_dir = os.path.join(log_dir, "media", str(step))
            os.makedirs(media_dir, exist_ok=True)

            for i, frames in enumerate(tqdm(batched_frames, leave=False)):
                path = utils.save_video(
                    os.path.join(media_dir, f"{i}.mp4"), frames, fps=10
                )
                wandb.log({f"test/seed_{i + 10_000}": wandb.Video(path)}, step=step)

            if best_score < mean_score:
                torch.save(
                    {
                        "model": ema_model.averaged_model.state_dict(),
                        "obs_encoder": ema_obs_encoder.averaged_model.state_dict(),
                        "stats": stats,
                    },
                    os.path.join(log_dir, "best.pt"),
                )

                best_score = mean_score



@cli.command()
@click.option("--seed", default=42, help="name of hdf5 file")
@click.option("--ckpt", required=True, type=str, help="path to .pt file")
@click.option("--window-size", default=16, help="window size")
@click.option("--obs-horizon", default=2, help="observation horizon")
@click.option("--device", default="cuda", help="device")
def test(seed, ckpt, window_size, obs_horizon, device="cuda"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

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

    ckpt = torch.load(ckpt, weights_only=False, map_location="cpu")
    stats = ckpt["stats"]

    obs_encoder = obs_encoders.build(shape_meta, crop_shape)

    model = TimeConditionalUNet(
        2,
        obs_encoder.output_shape()[0] * obs_horizon,
        diffusion_step_embed_dim=256,
        down_dims=[512, 1024, 2048],
        kernel_size=5,
        n_groups=8,
        window_size=window_size,
        drop_rate=0.1,
    )

    obs_encoder.load_state_dict(ckpt["obs_encoder"])
    model.load_state_dict(ckpt["model"])

    obs_encoder.to(device)
    model.to(device)

    flow = shifted_flow.RollingFlow(window_size, num_features=2).to(device)

    init = False
    x_t = None

    def predict_action(obs_deque):
        nonlocal init, x_t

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

            if not init:
                x_1, x_t = flow.init(num_envs, model.eval(), obs)
                init = True
            else:
                x_1, x_t = flow.step(model.eval(), x_t, obs)

        action_pred = x_1[:, None].cpu().numpy()
        action_pred = unnormalize_data(action_pred, stats=stats["action"])
        return action_pred

    envs = AsyncVectorEnv(
        [lambda: push_t.PushTImageEnv()] * num_envs, shared_memory=False
    )

    metrics = {"mean_score": [], "success_rate": []}
    for _ in trange(num_repeats):
        rewards, batched_frames = push_t.rollout(
            predict_action,
            envs,
            obs_horizon=obs_horizon,
            seed=10_000,
        )
        init = False

        score = rewards.max(axis=1)
        mean_score = score.mean()
        success_rate = (score == 1.0).mean()

        metrics["mean_score"].append(mean_score)
        metrics["success_rate"].append(success_rate)

    for name, metric in metrics.items():
        mean = np.mean(metric)
        conf_interval = 1.96 * np.std(metric) / np.sqrt(num_repeats)
        print(f"{name}: Mean: {mean:.4f}, Confidence Interval: {conf_interval:.4f}")
