import copy
import os
import random

from itertools import chain

import click
import h5py
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm, trange

from . import mimicgen, rolling_flow, utils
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

num_features = 10
num_repeats = 10

num_envs = 50


def create_vector_env(env_meta, num_envs):
    envs = AsyncVectorEnv(
        [lambda: mimicgen.MimicgenWrapper(mimicgen.env_from_meta(env_meta))] * num_envs,
        dummy_env_fn=lambda: mimicgen.MimicgenWrapper(
            mimicgen.env_from_meta(env_meta, enable_render=False)
        ),
        shared_memory=False,
    )

    return envs


@click.group()
def cli():
    pass


@cli.command()
@click.option("--seed", default=42, help="name of hdf5 file")
@click.option("--dataset-name", required=True, help="name of hdf5 file")
@click.option("--log-dir", default="logs", help="directory to save logs")
@click.option("--max-steps", default=400, help="max rollout steps")
@click.option("--batch-size", default=128, help="batch size")
@click.option("--num-epochs", default=100, help="number of epochs to train")
@click.option("--window-size", default=16, help="window size")
@click.option("--obs-horizon", default=2, help="observation horizon")
@click.option("--last-prob", default=0.8, help="probability to sample last step")
@click.option("--dataset", default="mimicgen", help="dataset type")
@click.option("--device", default="cuda", help="device type")
@click.option("--val-every", default=5, help="validation frequency")
@click.option("--data-root", default="data", help="data root")
def train(
    seed,
    log_dir,
    dataset,
    dataset_name,
    window_size=16,
    obs_horizon=1,
    last_prob=0.8,
    device="cuda",
    batch_size=128,
    num_epochs=100,
    max_steps=400,
    val_every=5,
    data_root="data",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = torch.device(device)

    os.makedirs(log_dir, exist_ok=True)

    dataset_path = mimicgen.download(data_root, dataset_name)

    f = h5py.File(dataset_path, "r")
    keys = list(f.keys())
    f.close()

    if "meta" not in keys:
        mimicgen.preprocess(dataset_path)

    # create dataset from file
    dataset = mimicgen.MimicgenDataset(
        dataset_path=dataset_path,
        window_size=window_size,
        obs_horizon=obs_horizon,
    )
    # save training data statistics (min, max) for each dim
    stats = dataset.stats

    # create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=4,
        shuffle=True,
        pin_memory=True,
        drop_last=True,
    )

    mimicgen.init_obs_utils()

    obs_encoder = obs_encoders.build(mimicgen.shape_meta, mimicgen.crop_shape)
    obs_encoder = obs_encoder.to(device)
    obs_encoder.train()

    ema_obs_encoder = EMA(copy.deepcopy(obs_encoder))

    model = TimeConditionalUNet(
        num_features,
        obs_encoder.output_shape()[0] * obs_horizon,
        diffusion_step_embed_dim=256,
        down_dims=[512, 1024, 2048],
        kernel_size=5,
        n_groups=8,
        window_size=window_size,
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

    flow = rolling_flow.RollingFlow(window_size, num_features=num_features).to(device)

    env_meta = mimicgen.env_meta_from_dataset(dataset_path)

    init = False
    x_t = None

    def predict_action(obs_deque):
        nonlocal init, x_t

        obs = {}
        for key in mimicgen.shape_meta["obs"].keys():
            obs[key] = np.stack([x[key] for x in obs_deque], axis=1)

            if key.endswith("image"):
                obs[key] = obs[key].astype(np.float32) * 2 - 1
            elif key in stats.keys():
                obs[key] = normalize_data(obs[key], stats=stats[key])

            obs[key] = torch.from_numpy(obs[key]).to(device, dtype=torch.float32)
            obs[key] = obs[key][:, :obs_horizon].reshape(-1, *obs[key].shape[2:])

        with torch.no_grad():
            obs = ema_obs_encoder.averaged_model.eval()(obs)
            obs = obs.reshape(num_envs, -1)

            if not init:
                x_1, x_t = flow.init(num_envs, ema_model.averaged_model.eval(), obs)
                init = True
            else:
                x_1, x_t = flow.step(ema_model.averaged_model.eval(), x_t, obs)

        action_pred = x_1[:, None].cpu().numpy()

        pos = action_pred[..., :3]
        pos = unnormalize_data(pos, stats=stats["actions"])
        action_pred[..., :3] = pos

        return action_pred

    wandb.init(project=dataset_name.replace("/", "-"), name=os.path.basename(log_dir))

    best_score = 0

    for epoch in trange(num_epochs):
        for x_1, obs in tqdm(dataloader, leave=False):
            model.train()
            obs_encoder.train()

            x_1 = x_1.to(device)
            obs = utils.dict_apply(obs, lambda x: x.to(device))

            obs = utils.dict_apply(obs, lambda x: x.reshape(-1, *x.shape[2:]))
            obs = obs_encoder(obs)
            obs = obs.reshape(batch_size, -1)

            t = torch.rand(len(x_1)).to(device)
            t_w = flow.reparam(t)

            timesteps = flow.t

            def compute_loss(t_w):
                x_t, dx_t = flow.sample_x_t(x_1, t_w)
                loss = F.mse_loss(model(x_t, t_w, obs), dx_t, reduction="none")
                return loss.mean(1).mean(1)

            mask = torch.rand(t_w.shape[0], device=device) < last_prob

            loss = ~mask * compute_loss(t_w) + mask * compute_loss(
                timesteps[-2][None].repeat(batch_size, 1)
            )
            loss = loss.mean()
            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

            lr_scheduler.step()

            ema_model.step(model)
            ema_obs_encoder.step(obs_encoder)

            if step % 25 == 0:
                wandb.log({"train/loss": loss}, step=step)
                wandb.log({"train/lr": lr_scheduler.get_last_lr()[0]}, step=step)

            step += 1

        if epoch % val_every == 0:
            envs = create_vector_env(env_meta, num_envs)
            rewards, batched_frames = mimicgen.rollout(
                predict_action,
                envs,
                obs_horizon=obs_horizon,
                seed=10_000,
                max_steps=max_steps,
            )
            envs.close()

            init = False

            score = rewards.max(axis=1)
            mean_score = score.mean()

            wandb.log({"test/mean_score": mean_score}, step=step)

            media_dir = os.path.join(log_dir, "media", str(step))
            os.makedirs(media_dir, exist_ok=True)

            for i, frames in enumerate(tqdm(batched_frames, leave=False)):
                path = utils.save_video(
                    os.path.join(media_dir, f"{i}.mp4"), frames, fps=20
                )
                wandb.log({f"test/seed_{i + 10_000}": wandb.Video(path)}, step=step)

            if best_score < mean_score:
                torch.save(
                    {
                        "model": ema_model.averaged_model.state_dict(),
                        "obs_encoder": ema_obs_encoder.averaged_model.state_dict(),
                        "stats": stats,
                        "env_meta": env_meta,
                    },
                    os.path.join(log_dir, "best.pt"),
                )

                best_score = mean_score

    return best_score



@cli.command()
@click.option("--seed", default=42, help="name of hdf5 file")
@click.option("--ckpt", required=True, type=str, help="path to .pt file")
@click.option("--dataset", default="mimicgen", help="dataset type")
@click.option("--dataset-name", required=True, help="name of hdf5 file")
@click.option("--window-size", default=16, help="window size")
@click.option("--obs-horizon", default=2, help="observation horizon")
@click.option("--device", default="cuda", help="device")
@click.option("--max-steps", default=400, help="max rollout steps")
def test(
    seed, ckpt, dataset, dataset_name, window_size, obs_horizon, device, max_steps
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    mimicgen.init_obs_utils()

    ckpt = torch.load(ckpt, weights_only=False, map_location="cpu")
    stats = ckpt["stats"]

    obs_encoder = obs_encoders.build(mimicgen.shape_meta, mimicgen.crop_shape)

    model = TimeConditionalUNet(
        num_features,
        obs_encoder.output_shape()[0] * obs_horizon,
        diffusion_step_embed_dim=256,
        down_dims=[512, 1024, 2048],
        kernel_size=5,
        n_groups=8,
        window_size=window_size,
    )

    obs_encoder.load_state_dict(ckpt["obs_encoder"])
    model.load_state_dict(ckpt["model"])

    obs_encoder.to(device)
    model.to(device)

    flow = rolling_flow.RollingFlow(window_size, num_features=num_features).to(device)

    init = False
    x_t = None

    def predict_action(obs_deque):
        nonlocal init, x_t

        obs = {}
        for key in mimicgen.shape_meta["obs"].keys():
            obs[key] = np.stack([x[key] for x in obs_deque], axis=1)

            if key.endswith("image"):
                obs[key] = obs[key].astype(np.float32) * 2 - 1
            elif key in stats.keys():
                obs[key] = normalize_data(obs[key], stats=stats[key])

            obs[key] = torch.from_numpy(obs[key]).to(device, dtype=torch.float32)
            obs[key] = obs[key][:, :obs_horizon].reshape(-1, *obs[key].shape[2:])

        with torch.no_grad():
            obs = obs_encoder.eval()(obs)
            obs = obs.reshape(num_envs, -1)

            if not init:
                x_1, x_t = flow.init(num_envs, model.eval(), obs)
                init = True
            else:
                x_1, x_t = flow.step(model.eval(), x_t, obs)

        action_pred = x_1[:, None].cpu().numpy()

        pos = action_pred[..., :3]
        pos = unnormalize_data(pos, stats=stats["actions"])
        action_pred[..., :3] = pos

        return action_pred

    env_meta = ckpt["env_meta"]

    metrics = []
    for _ in trange(num_repeats):
        envs = create_vector_env(env_meta, num_envs)
        rewards, batched_frames = mimicgen.rollout(
            predict_action,
            envs,
            obs_horizon=obs_horizon,
            max_steps=max_steps,
            seed=10_000,
        )
        envs.close()

        init = False

        score = rewards.max(axis=1)
        success_rate = (score == 1.0).mean()

        metrics.append(success_rate)

    mean = np.mean(metrics)
    conf_interval = 1.96 * np.std(metrics) / np.sqrt(num_repeats)
    print(f"Mean: {mean:.4f}, Confidence Interval: {conf_interval:.4f}")
