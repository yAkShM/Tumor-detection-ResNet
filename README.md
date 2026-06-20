# Brain-Tumor-ResNet10: High-Throughput Diagnostic Inference Engine

An end-to-end, production-grade 2D medical imaging pipeline utilizing a streamlined, parameter-efficient **ResNet-10** architecture built from scratch in PyTorch. The system ingests raw MRI scans, processes them via a multi-threaded Just-In-Time (JIT) data engine, extracts deep structural features via residual convolution tracks, and executes live diagnostic classifications across 4 distinct clinical states.

---

## 🏗️ Architectural Topology & System Flow

The engine is engineered to process high-resolution grayscale medical images while preserving structural anomalies without spatial distortion. Data traverses the network through three major processing rooms:

[Input Grayscale MRI: 1x224x224]
│
▼
[Front Door Conv Layer]  ───► (Outputs: 64x224x224)
│
▼
[Layer 1: 2x Residual Blocks] ───► (Outputs: 64x224x224)
│
▼
[Layer 2: 2x Residual Blocks] ───► (Spatial grid cut in half via Stride=2)
│                     (Shortcut 1x1 Conv fires here!)
▼
[Outputs: 128x112x112]
│
▼
[Layer 3: 2x Residual Blocks] ───► (Spatial grid cut in half via Stride=2)
│                     (Shortcut 1x1 Conv fires here!)
▼
[Outputs: 256x56x56]
│
▼
[Global Average Pooling] ───► (Collapses 56x56 spatial grids to 1x1 averages)
│
▼
[Lean Vector: 256]
│
▼
[Final Fully Connected Head] ───► [4 Diagnostic Probabilities]

### Key Engineering Features:
1. **The JIT Memory Stream (`Dataset.py`):** Rather than reading thousands of MRI slices into standard system RAM (which causes instant memory overflows), the data engine registers only file paths, hitting the disk to parse, resize, and augment image matrices on-demand during batch execution.
2. **Dimension Projection Boundaries:** At the entry point of Stage 2 and Stage 3, the model shrinks the image resolution by half using `stride=2` to keep compute costs bounded. To prevent shape mismatches during tensor addition, a **1x1 Stride-2 Convolution** activates on the identity lane, dynamically projecting the shortcut path's channels and grid sizes without altering or distorting spatial features.
3. **Global Average Pooling (GAP) Head:** Instead of unrolling the final convolutional maps into a massive 1D vector (which leads to extreme overfitting), the system averages the spatial dimensions down to $1\times1$. This slashes learnable head parameters by over 99%, forcing the model to evaluate global feature presence rather than exact pixel coordinates.

---

## ⚙️ Core System Execution States

The system splits execution into three distinct runtime layers within `train.py`:

* **`model.train()` (Active Backpropagation):** Gradient tracking is enabled, Batch Normalization layers actively calculate running feature means and variances, and patient augmentations (rotations, flips) are processed to prevent network memorization.
* **`model.eval()` + `torch.no_grad()` (Static Validation):** The memory graph tracking bus is explicitly cut off to reduce GPU memory (VRAM) consumption by ~50%. Dropout is deactivated, and Batch Normalization layers are frozen into neutral evaluators to prevent evaluation metrics from leaking into model weights.
* **State Checkpointing & Persistence:** The model evaluates validation accuracy at the end of every epoch. If an performance milestone is reached, the raw matrix arrays are serialized into a text-to-tensor dictionary (`.state_dict()`), skipping environment-specific code paths so the model's intelligence remains completely portable.

---

## 🚀 Installation & Local Verification

### 1. Environment Initialization
Clone the repository and set up a localized virtual environment:
```bash
git clone [https://github.com/yAkShM/Tumor-detection-ResNet.git](https://github.com/yAkShM/Tumor-detection-ResNet.git)
cd Brain-Tumor-ResNet10
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
pip install torch torchvision pillow