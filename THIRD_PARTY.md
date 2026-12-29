# Third-Party Notices

KineticWorld uses third-party datasets, pretrained models and software libraries. Each component remains subject to its original license. The repository's license and required copyright notices are retained in [LICENSE](LICENSE).

## Datasets

| Dataset | License |
| --- | --- |
| [Argoverse 2](https://www.argoverse.org/about.html#terms-of-use) | CC BY-NC-SA 4.0 (data); MIT (API) |
| [PandaSet](https://pandaset.org) | CC BY 4.0 and applicable dataset terms |
| [Tesla FSD Drive](https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min) (optional) | See dataset card |

Visualizations derived from Argoverse 2 credit © 2021 Argo AI, LLC and are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). PandaSet-derived visualizations credit Scale AI and Hesai under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Respect dataset privacy and attribution requirements.

## Pretrained Models

| Model | License |
| --- | --- |
| [Depth Anything V2 Small / Large](https://github.com/DepthAnything/Depth-Anything-V2#license) | Apache 2.0 (Small); CC BY-NC 4.0 (Large) |
| [NVIDIA Difix](https://huggingface.co/nvidia/difix/blob/main/LICENSE.txt) / [Difix Ref](https://huggingface.co/nvidia/difix_ref/blob/main/LICENSE.txt) | NVIDIA model license and applicable base-model terms |
| [Wan 2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) / [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) | Apache 2.0 |

Optional models include [Depth Anything 3](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE), [Depth Pro](https://huggingface.co/apple/DepthPro-hf), [MapAnything](https://huggingface.co/facebook/map-anything-apache), [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) and [metric-depth checkpoints](https://github.com/DepthAnything/Depth-Anything-V2#license). Refer to the exact checkpoint's license before use.

Difix is subject to research/evaluation and base-model restrictions, including restrictions on using its outputs to train foundational generative models.

## Software Dependencies

Core dependencies include PyTorch, NumPy, SciPy, OpenCV, Hugging Face Transformers, Diffusers, AV2, CUDA and FFmpeg. Optional dependencies include gsplat, TensorRT and PyCOLMAP. Their respective distributions provide the applicable license terms.

## Usage

Datasets and pretrained weights are obtained separately from their publishers. KineticWorld's current distribution is intended for research and non-commercial use. Users must comply with the applicable upstream terms when obtaining resources, running the pipeline or publishing results.
