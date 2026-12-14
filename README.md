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

```bash
git clone https://github.com/HYGON-AI/lightx2v-das.git
cd lightx2v-das
```

Set up the compatible HCU Python environment described above, then install the project dependencies according to your environment's HCU software instructions.

## Usage

HCU example configurations are in [configs/platforms/hygon_hcu](configs/platforms/hygon_hcu), and corresponding launch scripts are in [scripts/platforms/hygon_hcu](scripts/platforms/hygon_hcu). Set the repository path, model path, and input files in a script before running it.

For example, [qwen_image_i2i_2511.sh](scripts/platforms/hygon_hcu/qwen_image_i2i_2511.sh) uses the Qwen-Image-Edit-2511 model and selects the HCU platform with `PLATFORM=hygon_hcu`. Select an available device using `HIP_VISIBLE_DEVICES`.

## Third-Party Components

This project uses third-party dependencies and may include components governed by their own license terms. Consult the relevant packages and source directories for their license and attribution notices.
