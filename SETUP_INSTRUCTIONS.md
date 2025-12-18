# Quick Setup Instructions

## For Your Friend to Run This Code

### Prerequisites Check
1. **Python 3.10 or higher** must be installed
2. **GPU with CUDA** (optional but recommended for faster processing)

---

## Step-by-Step Setup

### 1. Extract All Files
Your friend should receive a folder with this structure:
```
backdoor-detection/
├── backdoor-attack-gradcam.ipynb
├── requirements.txt
├── detection_data/
├── save_surrogate/
├── save_backdoor/
└── save_trigger/
```

### 2. Install Dependencies

Open terminal/command prompt in the project folder and run:

```bash
# Install all required packages
pip install -r requirements.txt
```

**OR** install packages individually:
```bash
pip install numpy torch torchvision grad-cam tqdm scikit-learn xgboost scipy scikit-image matplotlib
```

### 3. Install PyTorch with GPU Support (Optional but Recommended)

#### If GPU is available (NVIDIA with CUDA):
```bash
# For CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# OR for CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

#### If CPU only:
```bash
pip install torch torchvision
```

### 4. Verify Installation

Run this in Python to verify everything is installed:
```python
import torch
import numpy as np
from pytorch_grad_cam import GradCAM
import xgboost
import sklearn

print("✓ All packages installed successfully!")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
```

### 5. Open and Run the Notebook

#### Using VS Code (Recommended):
1. Install VS Code
2. Install Python and Jupyter extensions
3. Open `backdoor-attack-gradcam.ipynb`
4. Select Python 3.10 kernel
5. Run cells sequentially

#### Using Jupyter:
```bash
pip install jupyter
jupyter notebook
# Open backdoor-attack-gradcam.ipynb
```

### 6. Execute the Notebook
- Run cells in order from top to bottom
- Wait for each cell to complete before running the next
- Total runtime: 8-10 minutes (GPU) or 25-30 minutes (CPU)

---

## Files to Send to Your Friend

### Required Files/Folders:
1. **backdoor-attack-gradcam.ipynb** - Main notebook
2. **requirements.txt** - Package dependencies
3. **REQUIREMENTS.md** - Detailed documentation
4. **detection_data/** folder with:
   - `metadata.json`
   - `clean_test_images.npy`
   - `clean_test_labels.npy`
5. **save_surrogate/** folder with:
   - `benign_model.th`
6. **save_backdoor/** folder with:
   - `backdoor_model.th`
7. **save_trigger/** folder with:
   - `mask.npy`
   - `uap.npy`

### Total Size: ~210 MB

---

## Compression for Sharing

Create a zip file:
```bash
# Windows PowerShell
Compress-Archive -Path backdoor-detection -DestinationPath backdoor-detection.zip

# Linux/Mac
zip -r backdoor-detection.zip backdoor-detection/
```

---

## What Your Friend Will See

After successful execution:

1. **Device Information**: CUDA GPU detected or CPU usage
2. **Progress Bars**: For heatmap generation (4 progress bars, ~3 min each on GPU)
3. **Feature Extraction**: Fast (~30 seconds total)
4. **Training Results**: 
   - Accuracy: ~99-100%
   - Precision, Recall, F1 scores
   - Confusion matrices
   - Classification report

---

## Common Issues & Solutions

### Issue 1: "ModuleNotFoundError"
**Solution**: Install the missing package
```bash
pip install <package-name>
```

### Issue 2: "FileNotFoundError"
**Solution**: Verify all folders and files are present and names match exactly

### Issue 3: "CUDA Out of Memory"
**Solution**: Edit line 211 in the notebook, change:
```python
batch_size=32  →  batch_size=16
```

### Issue 4: No GPU Detected
**Solution**: Code will run on CPU automatically (slower but works fine)

---

## Quick Verification Script

Your friend can run this to verify setup:

```python
import os
import torch

# Check Python version
import sys
print(f"Python version: {sys.version}")

# Check GPU
print(f"CUDA available: {torch.cuda.is_available()}")

# Check files
required_files = [
    'detection_data/metadata.json',
    'detection_data/clean_test_images.npy',
    'detection_data/clean_test_labels.npy',
    'save_surrogate/benign_model.th',
    'save_backdoor/backdoor_model.th',
    'save_trigger/mask.npy',
    'save_trigger/uap.npy'
]

print("\nFile check:")
for file in required_files:
    exists = "✓" if os.path.exists(file) else "✗"
    print(f"{exists} {file}")
```

---

## Support

If issues persist, your friend should:
1. Check Python version is 3.10+
2. Verify all packages installed: `pip list`
3. Confirm all data files are present
4. Check available RAM (16GB recommended)
5. Verify disk space (10GB free minimum)
