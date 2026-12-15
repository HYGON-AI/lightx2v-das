# LightX2V DAS

## Introduction

LightX2V DAS is an inference framework for image, video, and multimodal models, with platform integration and inference configurations for Hygon HCU devices.

## Requirements

- Python 3.10 or later.
- An accessible Hygon HCU device with its compatible driver and software stack.
- A PyTorch build compatible with the installed HCU software stack.
- Model-specific dependencies and weights. The HCU Flash Attention backend requires a compatible `flash_attn` installation.

The required Python packages are declared in [pyproject.toml](pyproject.toml). Install the HCU-compatible PyTorch and device libraries from your environment provider before installing the remaining dependencies.

## Installation

Start with a Python installation that already includes HCU-compatible PyTorch and Flash Attention. Then clone the repository and create a virtual environment that can access those packages:

```bash
git clone https://github.com/HYGON-AI/lightx2v-das.git
cd lightx2v-das

# Use the Python interpreter from your HCU software environment.
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
```

Check that the environment uses an HCU-compatible PyTorch build:

```bash
python -c 'import torch; print("PyTorch:", torch.__version__, "HIP:", torch.version.hip); assert torch.version.hip is not None'
```

Install the project dependencies while retaining the installed PyTorch stack:

```bash
python -m pip freeze --all | grep -iE '^(torch|torchvision|torchaudio|triton)==' > .venv/hcu-constraints.txt
python -m pip install -e . -c .venv/hcu-constraints.txt
```

If installation reports a dependency conflict, use versions compatible with your HCU environment; do not replace its PyTorch build with an incompatible package. Confirm Flash Attention is available with `python -c "import flash_attn"`.

## Usage

HCU example configurations are in [configs/platforms/hygon_hcu](configs/platforms/hygon_hcu), and corresponding launch scripts are in [scripts/platforms/hygon_hcu](scripts/platforms/hygon_hcu). Set the repository path, model path, and input files in a script before running it.

For example, [qwen_image_i2i_2511.sh](scripts/platforms/hygon_hcu/qwen_image_i2i_2511.sh) uses the Qwen-Image-Edit-2511 model and selects the HCU platform with `PLATFORM=hygon_hcu`. Select an available device using `HIP_VISIBLE_DEVICES`.

## License

This repository is based on the following upstream project:

- Upstream project: LightX2V
- Upstream repository: https://github.com/ModelTC/LightX2V
- Upstream license: Apache License 2.0

HCU adaptations and other contributions in this repository are provided under the Apache License 2.0. Original copyright notices and license terms from the upstream project are retained. See [LICENSE](LICENSE) for details.

## Third-Party Components

This project uses third-party dependencies and may include components governed by their own license terms. Consult the relevant packages and source directories for their license and attribution notices.
