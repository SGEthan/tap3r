# TAP3R: Temporal Annealing of Pacing for Recurrent 3D Reconstruction

**Yichuan Deng\*, Mohan Cao\*, Xiuyuan Wu\*, Wenqi Wang, Huayu Wang, Yuguang Li\*, Zixuan Liu\*, Linda Shapiro\***

[Project page](https://sgethan.github.io/research/tap3r) | [arXiv](https://arxiv.org/abs/2612.12180)

TAP3R is a training-free method for streaming 3D reconstruction. Two recurrent states share a frozen CUT3R backbone: temporally annealed slow-state writes preserve long-horizon geometry, and discrepancy-adaptive fast-state writes support local camera tracking. Gated pose fusion places the slow-state pointmaps in a common world coordinate system.

## Installation

This repository inherits the official [TTT3R](https://github.com/Inception3D/TTT3R) implementation and pretrained CUT3R checkpoint.

```bash
git clone https://github.com/SGEthan/TAP3R.git
cd TAP3R
conda create -n tap3r python=3.11
conda activate tap3r
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia
pip install -r requirements.txt
```

Compile the CroCo CUDA RoPE extension for your installed CUDA/PyTorch version. The upstream PyTorch-only fallback does not support the negative position of the camera pose token.

```bash
cd src/croco/models/curope
python setup.py build_ext --inplace
cd ../../../..
```

Download the official [CUT3R 4–64 view checkpoint](https://drive.google.com/file/d/1Asz-ZB3FfpzZYwunhQvNPZEUA8XUNAYD/view) into `src/cut3r_512_dpt_4_64.pth`. Use a trusted copy of the original checkpoint. No new weights or training are needed.

## Demo

The original TTT3R demo accepts a directory of images or a video. TAP3R is the default update method.

```bash
python demo.py \
    --model_path src/cut3r_512_dpt_4_64.pth \
    --seq_path examples/westlake.mp4 \
    --output_dir tmp/tap3r \
    --model_update_type tap3r --size 512 --frame_interval 1 \
    --downsample_factor 100 --vis_threshold 5.0
```

The demo saves results to `--output_dir` and launches the inherited Viser viewer. Select `--model_update_type cut3r` or `ttt3r` for the original baselines.

## Streaming inference

The method is in [`src/dust3r/tap3r.py`](src/dust3r/tap3r.py), extracted from the experiment's existing serial two-state runner. The image encoder runs once per frame, the fast branch evaluates only the pose head, and the slow branch reads dense geometry. Pose fusion is causal.

For an application that receives images incrementally, add `src` to `PYTHONPATH`, then:

```python
import torch
from dust3r.model import ARCroco3DStereo
from dust3r.tap3r import TAP3R
from dust3r.utils.image import load_images

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = ARCroco3DStereo.from_pretrained("src/cut3r_512_dpt_4_64.pth").float().cuda().eval()

# frame_paths is an iterable of paths, in temporal order.
runner = None
for path in frame_paths:
    image = load_images([str(path)], size=512)[0]["img"]
    if runner is None:
        runner = TAP3R(model, *image.shape[-2:])
    output = runner.step(image)
    pose = output["camera_to_world"]          # [1, 4, 4], fused camera-to-world pose
    points = output["pts3d_in_self_view"]    # [1, H, W, 3], slow camera-frame points
    world = output["pts3d_in_other_view"]   # points placed with the fused pose
```

Use one input resolution per stream, one RGB frame at a time, without resets. For pose-only inference, use `TAP3R(model, H, W, pose_only=True)`. Create a fresh runner for each independent stream. The runner retains only the recurrent memories and poses needed for the next step; the upstream demo collects predictions for visualization. This release uses the eager serial path of the original runner; the experimental CUDA graph timing harness is not required for inference.

## Evaluation

The inherited [TTT3R evaluation tools](eval/eval.md) are available for pose estimation, video depth and reconstruction. Select `--model_update_type tap3r` and use chronological RGB streams without state resets or frozen-state revisits. Dataset preparation and evaluation conventions remain those of the upstream scripts.

## Acknowledgements and license

We build directly on [TTT3R](https://github.com/Inception3D/TTT3R) and [CUT3R](https://github.com/CUT3R/CUT3R). We thank their authors and the authors of [Easi3R](https://github.com/Inception3D/Easi3R), [DUSt3R](https://github.com/naver/dust3r), [MonST3R](https://github.com/Junyi42/monst3r), [Spann3R](https://github.com/HengyiWang/spann3r), and [Viser](https://github.com/nerfstudio-project/viser). The original upstream licenses are retained in [`LICENSE`](LICENSE) and the source files.

If you use this work, please cite TAP3R:

```bibtex
@article{deng2026tap3r,
  title={{TAP3R}: Temporal Annealing of Pacing for Recurrent {3D} Reconstruction},
  author={Deng, Yichuan and Cao, Mohan and Wu, Xiuyuan and Wang, Wenqi and Wang, Huayu and Li, Yuguang and Liu, Zixuan and Shapiro, Linda},
  journal={arXiv preprint arXiv:2612.12180},
  year={2026}
}
```
