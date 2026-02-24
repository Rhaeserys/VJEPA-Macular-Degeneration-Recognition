# V-JEPA Macular Degeneration Detector
## Overview
This repository implements an automated diagnostic pipeline to detect early markers of Age-related Macular Degeneration (AMD) using Meta's Video Joint Embedding Predictive Architecture (V-JEPA). By leveraging V-JEPA's self-supervised spatiotemporal representations as a frozen backbone, this project trains a lightweight attentive probe to identify critical ophthalmological markers such as: Here is a list of features:

- Choroidal Neovascularization (CNV)
- Subretinal Hemorrhages
- Hard Exudates
- Drusen

The pipeline is optimized for high-performance computing (HPC) environments, utilizing TorchVision v2 transforms, asynchronous data loading, and submitit for distributed SLURM cluster execution.
### Key Features
- Frozen Foundation Model: Utilizes pretrained V-JEPA (ViT-L/16 or ViT-H/16) for robust feature extraction without catastrophic forgetting.
- Clinical-Grade Evaluation: Evaluates performance using Area Under the ROC Curve (AUC-ROC) and Youden's J Statistic to determine optimal clinical thresholds, prioritizing sensitivity.
- High-Throughput Pipeline: CPU-bottleneck prevention via aggressive DataLoader prefetching, memory pinning, and vectorized tensor augmentations.
- Multi-Modal Input: Natively supports temporal video scans (e.g., dye-transit angiograms) and dynamically converts static fundus photographs into temporal sequences for framework compatibility.
### Installation & Setup
1. Clone the Repository & V-JEPA Framework:
  Ensure you have the core V-JEPA environment established.

```Bash
conda create -n vjepa_amd python=3.9 pip
conda activate vjepa_amd
# Assuming V-JEPA setup.py is present
python setup.py install 
pip install scikit-learn pandas matplotlib torchvision
```
2. Download Pretrained Weights:Acquire the V-JEPA vit_h.pth or vit_l.pth checkpoints and place them in your designated weights directory.
## Data Preparation
The pipeline expects a <mark>.csv</mark> mapping file structured as: <mark>/absolute/path/to/file $label</mark>.
- 0 = Healthy
- 1 = Macular Degeneration
#### Working with Static Fundus Photos (Image-to-Video Conversion)
Because V-JEPA is a video-first architecture, it expects inputs in the shape of <mark>(Time, Channels, Height, Width)</mark>. If your dataset consists of static images (e.g., <mark>.jpg</mark> or <mark>.png</mark> fundus photos), you do not need to render them into <mark>.mp4</mark> files.<br>
<br>
Instead, the <mark>Dataset</mark> class can natively simulate a "video" by duplicating the static image frame across the temporal dimension $T$ (where $T=16$).
#### Implementation in your Custom Dataset:
```python
from torchvision.io import read_image
import torch

def process_static_image(image_path, num_frames=16):
    """
    Reads a static fundus photo and broadcasts it across the time dimension
    to simulate a video tensor for V-JEPA compatibility.
    """
    # 1. Read static image -> Shape: (Channels, Height, Width)
    image_tensor = read_image(image_path)
    
    # 2. Add the Time dimension -> Shape: (1, Channels, Height, Width)
    image_tensor = image_tensor.unsqueeze(0)
    
    # 3. Repeat the image `num_frames` times -> Shape: (16, Channels, Height, Width)
    # The parameters for .repeat() are (Time, Channels, Height, Width)
    video_snippet = image_tensor.repeat(num_frames, 1, 1, 1)
    
    return video_snippet
```
Note: Integrate this logic into the <mark>\__getitem__</mark> method of your <mark>Dataset</mark> class, using an if/else block to check the file extension (e.g., <mark>.mp4</mark> vs <mark>\.jpg</mark>) so your pipeline can dynamically handle mixed datasets.
## Usage

1. Configuration<br>
Modify the parameters in <mark>configs/eval/macular_degeneration.yaml</mark> to match your cluster allocation and dataset paths.
2. Distributed Training<br>
Launch the training pipeline across your GPU cluster using <mark>submitit</mark>. The following command requests a single node with 4 GPUs on the <mark>a100</mark> partition:
```Bash
python -m evals.main_distributed \
  --fname configs/eval/macular_degeneration.yaml \
  --folder /path/to/logs/ \
  --partition a100 \
  --nodes 1 \
  --tasks-per-node 4
```
3. Clinical Evaluation<br>
Once the attentive probe is trained, run the evaluation script to generate the AUC-ROC metrics and extract the optimal diagnostic threshold:
```Bash
python evals/evaluate_amd.py --checkpoint /path/to/saved/probe.pth
```
This will output <mark>clinical_roc_curve.png</mark> to your working directory.
