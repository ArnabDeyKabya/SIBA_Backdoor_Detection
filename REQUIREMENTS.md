# Requirements for Backdoor Detection with Grad-CAM

## System Requirements

### 1. Python Version
- **Python 3.10** or higher (tested on Python 3.10.11)
- Compatible with Python 3.8+

### 2. Hardware Requirements

#### Minimum:
- **CPU**: Multi-core processor (4+ cores recommended)
- **RAM**: 8 GB minimum, 16 GB recommended
- **Storage**: ~5 GB free space for data and models

#### Recommended:
- **GPU**: NVIDIA GPU with CUDA support (tested on RTX 3050 Ti, 4GB VRAM)
  - GTX 1060 (6GB) or higher
  - RTX 2060 or higher
- **RAM**: 16 GB or more
- **Storage**: 10 GB free space

**Note**: GPU is optional - code runs on CPU but will be significantly slower (~3-4x)

### 3. Software Requirements

#### Required Software:
- **VS Code** (or Jupyter Notebook/JupyterLab)
- **Python 3.10+** with pip
- **CUDA Toolkit** (optional, for GPU acceleration)
  - CUDA 11.x or 12.x for PyTorch GPU support

---

## Python Package Dependencies

### Core Libraries:
```bash
pip install numpy>=1.21.0
pip install torch>=2.0.0 torchvision>=0.15.0
pip install grad-cam>=1.4.8
pip install tqdm>=4.65.0
```

### Machine Learning Libraries:
```bash
pip install scikit-learn>=1.3.0
pip install xgboost>=2.0.0
pip install scipy>=1.10.0
pip install scikit-image>=0.21.0
```

### Visualization (Optional):
```bash
pip install matplotlib>=3.7.0
```

### Complete Installation Command:
```bash
pip install numpy torch torchvision grad-cam tqdm scikit-learn xgboost scipy scikit-image matplotlib
```

**OR** use the provided `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## Data Files Required

Your friend needs these **exact folders and files** in the project directory:

### 1. **detection_data/** folder:
```
detection_data/
├── metadata.json                    (metadata about the dataset)
├── clean_test_images.npy           (10,000 clean test images)
├── clean_test_labels.npy           (10,000 test labels)
```

### 2. **save_surrogate/** folder:
```
save_surrogate/
└── benign_model.th                 (clean/benign ResNet-18 model)
```

### 3. **save_backdoor/** folder:
```
save_backdoor/
└── backdoor_model.th               (backdoored ResNet-18 model)
```

### 4. **save_trigger/** folder:
```
save_trigger/
├── mask.npy                        (trigger mask - 32x32)
└── uap.npy                         (universal adversarial perturbation - 3x32x32)
```

### 5. **Notebook file**:
```
backdoor-attack-gradcam.ipynb       (the main analysis notebook)
```

---

## Complete Folder Structure

The complete project structure should look like this:

```
project_folder/
│
├── backdoor-attack-gradcam.ipynb
├── requirements.txt
├── README.md (optional)
│
├── detection_data/
│   ├── metadata.json
│   ├── clean_test_images.npy
│   └── clean_test_labels.npy
│
├── save_surrogate/
│   └── benign_model.th
│
├── save_backdoor/
│   └── backdoor_model.th
│
└── save_trigger/
    ├── mask.npy
    └── uap.npy
```

---

## Installation Steps

### Step 1: Install Python 3.10
- Download from: https://www.python.org/downloads/
- During installation, check "Add Python to PATH"

### Step 2: Install PyTorch (with or without CUDA)

#### For GPU (CUDA 11.8):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

#### For GPU (CUDA 12.1):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

#### For CPU Only:
```bash
pip install torch torchvision
```

### Step 3: Install Other Dependencies
```bash
pip install grad-cam numpy tqdm scikit-learn xgboost scipy scikit-image matplotlib
```

### Step 4: Verify Installation
Open Python and run:
```python
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```

---

## Execution Instructions

### Option 1: Using VS Code
1. Install VS Code: https://code.visualstudio.com/
2. Install Python extension from VS Code marketplace
3. Install Jupyter extension from VS Code marketplace
4. Open the notebook: `backdoor-attack-gradcam.ipynb`
5. Select Python 3.10 kernel
6. Run cells sequentially (Shift+Enter)

### Option 2: Using Jupyter Notebook
```bash
pip install jupyter
jupyter notebook
# Navigate to and open backdoor-attack-gradcam.ipynb
# Run cells sequentially
```

---

## Expected Runtime

On recommended hardware:

| Phase | Task | Time (GPU) | Time (CPU) |
|-------|------|-----------|-----------|
| 1.1 | Install packages | 1-2 min | 1-2 min |
| 1.2 | Clean model heatmaps (20K) | 3-4 min | 12-15 min |
| 1.3 | Backdoor model heatmaps (20K) | 3-4 min | 12-15 min |
| 2.1 | Feature extraction (clean) | 15-20 sec | 30-40 sec |
| 2.2 | Feature extraction (triggered) | 15-20 sec | 30-40 sec |
| 3.1 | Train XGBoost | 1-2 sec | 1-2 sec |
| **Total** | **~8-10 min** | **~25-30 min** |

---

## Data File Sizes

Your friend should expect these approximate file sizes:

```
detection_data/clean_test_images.npy    : ~120 MB
detection_data/clean_test_labels.npy    : ~40 KB
save_surrogate/benign_model.th          : ~43 MB
save_backdoor/backdoor_model.th         : ~43 MB
save_trigger/mask.npy                   : ~4 KB
save_trigger/uap.npy                    : ~12 KB
Total                                   : ~210 MB
```

---

## Troubleshooting

### Common Issues:

1. **ModuleNotFoundError**: Install missing package with `pip install <package-name>`

2. **CUDA Out of Memory**: 
   - Reduce batch_size in generate_heatmaps (line 211): change from 32 to 16 or 8
   - Or use CPU by uninstalling GPU PyTorch and installing CPU version

3. **FileNotFoundError**: 
   - Verify all data files are in the correct folders
   - Check folder structure matches exactly

4. **GPU not detected**:
   - Verify CUDA installation: `nvidia-smi` in terminal
   - Reinstall PyTorch with correct CUDA version

5. **Slow execution**:
   - Normal for CPU-only execution (25-30 minutes total)
   - Consider using GPU or reducing dataset size for testing

---

## Output

After successful execution, the notebook will display:

1. **Phase 1 Output**: 40,000 generated heatmaps (stored in memory)
2. **Phase 2 Output**: 20,000 feature vectors (20,000 × 30)
3. **Phase 3 Output**: 
   - Training metrics (accuracy, precision, recall, F1, AUC)
   - Test metrics
   - Confusion matrices
   - Classification report

**Expected Test Accuracy**: ~99-100% (backdoor detection is highly effective with Grad-CAM features)

---

## Contact & Support

If your friend encounters issues:
1. Check Python version: `python --version`
2. Check PyTorch installation: `python -c "import torch; print(torch.__version__)"`
3. Verify CUDA (if using GPU): `nvidia-smi`
4. Check all data files exist with correct names and locations

---

## Quick Start Checklist

- [ ] Python 3.10+ installed
- [ ] All pip packages installed
- [ ] PyTorch with CUDA installed (if using GPU)
- [ ] All 4 data folders present
- [ ] All 5 data files present
- [ ] VS Code or Jupyter installed
- [ ] Sufficient disk space (~5-10 GB)
- [ ] GPU with 4GB+ VRAM (optional)
