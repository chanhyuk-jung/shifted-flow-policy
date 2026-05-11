## Shifted Flow Policy: Uncertainty-aware Time Reparameterization for Visuomotor Learning  

Dasom Ahn*, Chanhyuk Jung*, Joonki Baek, Sungkeun Yoo, Byoung Chul Ko  

**ICRA 2026 Oral Presentation**

Read our [paper](https://shifted-flow-policy.github.io/paper.pdf) or visit our [website](https://shifted-flow-policy.github.io/) for details.

## Installation

This repository uses `uv` to manage packages. If you don't have `uv` installed, install uv:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create a virtual environment and activate it. Note that the code was tested on python 3.9:

```bash
uv venv --python 3.9
source .venv/bin/activate
```
Before installing the package install dependencies:

```bash
sudo apt-get install clang libomp-dev cmake libglew-dev patchelf libosmesa6-dev libglfw3-dev
```

Then install the package and dependencies by running the following command:


```bash
uv pip install -e .
```

`mimicgen` and `robosuite-task-zoo` has package data that is unavailable when installed via pip. Manually install them:

```bash
git clone https://github.com/NVlabs/mimicgen.git
uv pip install -e mimicgen

git clone https://github.com/ARISE-Initiative/robosuite-task-zoo.git
uv pip install -e robosuite-task-zoo
```
`mimicgen` uses `mujoco` for simulations. In order to use mujoco run the following commands:

```bash
mkdir ~/.mujoco
wget https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz -O mujoco.tar.gz
tar -xf mujoco.tar.gz -C ~/.mujoco
rm mujoco.tar.gz
```

make sure `mujoco` can search for the files in `LD_LIBRARY_PATH`:

```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:~/.mujoco/mujoco210/bin
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/nvidia
```

## Training and Evaluation

We provide two clis for the two datasets.

Each cli has a train and test subcommand for training and evluation:

```bash
pusht-cli train
```

```bash
pusht-cli test
```

For the MimicGen dataset, the following commands are available:

```bash
mimicgen-cli train
```

```bash
mimicgen-cli test
```
