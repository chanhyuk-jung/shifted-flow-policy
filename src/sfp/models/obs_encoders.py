import robomimic.models.obs_core as rmoc
import robomimic.scripts.generate_paper_configs as gpc
import robomimic.utils.obs_utils as ObsUtils
from robomimic.algo import algo_factory
from robomimic.algo.algo import PolicyAlgo
from robomimic.config import config_factory
from robomimic.scripts.generate_paper_configs import (
    modify_config_for_dataset,
    modify_config_for_default_image_exp,
    modify_config_for_default_low_dim_exp,
)
from torch import nn

from ..utils import replace_submodules
from . import crop_randomizer as dmvc


def get_robomimic_config(
    algo_name="bc_rnn", hdf5_type="low_dim", task_name="square", dataset_type="ph"
):
    base_dataset_dir = "/tmp/null"
    filter_key = None

    # decide whether to use low-dim or image training defaults
    modifier_for_obs = modify_config_for_default_image_exp
    if hdf5_type in ["low_dim", "low_dim_sparse", "low_dim_dense"]:
        modifier_for_obs = modify_config_for_default_low_dim_exp

    algo_config_name = "bc" if algo_name == "bc_rnn" else algo_name
    config = config_factory(algo_name=algo_config_name)
    # turn into default config for observation modalities (e.g.: low-dim or rgb)
    config = modifier_for_obs(config)
    # add in config based on the dataset
    config = modify_config_for_dataset(
        config=config,
        task_name=task_name,
        dataset_type=dataset_type,
        hdf5_type=hdf5_type,
        base_dataset_dir=base_dataset_dir,
        filter_key=filter_key,
    )
    # add in algo hypers based on dataset
    algo_config_modifier = getattr(gpc, f"modify_{algo_name}_config_for_dataset")
    config = algo_config_modifier(
        config=config,
        task_name=task_name,
        dataset_type=dataset_type,
        hdf5_type=hdf5_type,
    )
    return config


def build(shape_meta, crop_shape):
    action_shape = shape_meta["action"]["shape"]
    assert len(action_shape) == 1
    action_dim = action_shape[0]
    obs_shape_meta = shape_meta["obs"]
    obs_config = {"low_dim": [], "rgb": [], "depth": [], "scan": []}
    obs_key_shapes = dict()
    for key, attr in obs_shape_meta.items():
        shape = attr["shape"]
        obs_key_shapes[key] = list(shape)

        type = attr.get("type", "low_dim")
        if type == "rgb":
            obs_config["rgb"].append(key)
        elif type == "low_dim":
            obs_config["low_dim"].append(key)
        else:
            raise RuntimeError(f"Unsupported obs type: {type}")

    # get raw robomimic config
    config = get_robomimic_config(
        algo_name="bc_rnn", hdf5_type="image", task_name="square", dataset_type="ph"
    )

    with config.unlocked():
        # set config with shape_meta
        config.observation.modalities.obs = obs_config

        if crop_shape is None:
            for key, modality in config.observation.encoder.items():
                if modality.obs_randomizer_class == "CropRandomizer":
                    modality["obs_randomizer_class"] = None
        else:
            # set random crop parameter
            ch, cw = crop_shape
            for key, modality in config.observation.encoder.items():
                if modality.obs_randomizer_class == "CropRandomizer":
                    modality.obs_randomizer_kwargs.crop_height = ch
                    modality.obs_randomizer_kwargs.crop_width = cw

    # init global state
    ObsUtils.initialize_obs_utils_with_config(config)

    # load model
    policy: PolicyAlgo = algo_factory(
        algo_name=config.algo_name,
        config=config,
        obs_key_shapes=obs_key_shapes,
        ac_dim=action_dim,
        device="cpu",
    )

    obs_encoder = policy.nets["policy"].nets["encoder"].nets["obs"]

    # replace batch norm with group norm
    replace_submodules(
        root_module=obs_encoder,
        predicate=lambda x: isinstance(x, nn.BatchNorm2d),
        func=lambda x: nn.GroupNorm(
            num_groups=x.num_features // 16, num_channels=x.num_features
        ),
    )

    replace_submodules(
        root_module=obs_encoder,
        predicate=lambda x: isinstance(x, rmoc.CropRandomizer),
        func=lambda x: dmvc.CropRandomizer(
            input_shape=x.input_shape,
            crop_height=x.crop_height,
            crop_width=x.crop_width,
            num_crops=x.num_crops,
            pos_enc=x.pos_enc,
        ),
    )
    return obs_encoder
