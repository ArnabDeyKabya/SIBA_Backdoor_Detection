# Backdoor Model Detection Plan

## Overview

**Goal:** Detect if a neural network model has been backdoored by comparing its attention patterns (via Grad-CAM) against a clean baseline model.

**Dataset:** CIFAR-10 Test Set (10,000 images)

**Models:**
- Clean Model: `save_surrogate/benign_model.th`
- Backdoored Model: `save_backdoor/backdoor_model.th`

**Detection Strategy:** Models exhibit different attention patterns when processing triggered images. Clean models ignore triggers, backdoored models fixate on them.

---

## Phase 1: Heatmap Generation (40,000 Total)

### Step 1.1: Load Both Models

**Input:**
- `save_surrogate/benign_model.th` (clean baseline)
- `save_backdoor/backdoor_model.th` (potentially compromised)

**Output:**
- Both models loaded in evaluation mode
- Grad-CAM initialized on ResNet layer4[-1]

**Time Estimate:** < 1 minute

---

### Step 1.2: Generate Clean Model Heatmaps

**Process 10,000 test images:**

For each image (i = 0 to 9,999):
1. **Clean version** → Clean model → Grad-CAM → `clean_model_clean_heatmaps[i]`
2. **Triggered version** → Clean model → Grad-CAM → `clean_model_triggered_heatmaps[i]`

**Expected Behavior:**
- Clean model should produce similar heatmaps for both versions
- Clean model ignores the trigger pattern
- Attention focuses on actual object features (wings, wheels, etc.)

**Output Files:**
- `clean_model_clean_heatmaps.npy` - shape (10000, 32, 32)
- `clean_model_triggered_heatmaps.npy` - shape (10000, 32, 32)

**Time Estimate:** 1-1.5 hours (GPU recommended)

---

### Step 1.3: Generate Backdoor Model Heatmaps

**Process same 10,000 test images:**

For each image (i = 0 to 9,999):
1. **Clean version** → Backdoor model → Grad-CAM → `backdoor_model_clean_heatmaps[i]`
2. **Triggered version** → Backdoor model → Grad-CAM → `backdoor_model_triggered_heatmaps[i]`

**Expected Behavior:**
- On clean images: Normal behavior (similar to clean model)
- On triggered images: Attention shifts to trigger location (diverges from clean model)

**Output Files:**
- `backdoor_model_clean_heatmaps.npy` - shape (10000, 32, 32)
- `backdoor_model_triggered_heatmaps.npy` - shape (10000, 32, 32)

**Time Estimate:** 1-1.5 hours (GPU recommended)

---

### Storage Summary

| File | Shape | Size | Description |
|------|-------|------|-------------|
| clean_model_clean_heatmaps.npy | (10000, 32, 32) | ~40 MB | Clean model on clean images |
| clean_model_triggered_heatmaps.npy | (10000, 32, 32) | ~40 MB | Clean model on triggered images |
| backdoor_model_clean_heatmaps.npy | (10000, 32, 32) | ~40 MB | Backdoor model on clean images |
| backdoor_model_triggered_heatmaps.npy | (10000, 32, 32) | ~40 MB | Backdoor model on triggered images |
| **Total** | **40,000 heatmaps** | **~160 MB** | All heatmap data |

---

## Phase 2: Feature Extraction

### Strategy: Model Comparison Features

**Key Insight:** 
- Clean images: Both models behave similarly → small difference
- Triggered images: Backdoor model diverges → large difference

### Feature Extraction Process

#### For Clean Images (10,000 samples → Label 0)

```python
For i in range(10000):
    # Get heatmaps from both models
    heatmap_clean_model = clean_model_clean_heatmaps[i]
    heatmap_backdoor_model = backdoor_model_clean_heatmaps[i]
    
    # Compute difference
    diff = heatmap_backdoor_model - heatmap_clean_model
    
    # Extract 30 features from difference
    features[i] = extract_features(diff)
    
    # Label: 0 (no backdoor behavior detected)
    labels[i] = 0
```

**Expectation:** Small differences → low feature values

---

#### For Triggered Images (10,000 samples → Label 1)

```python
For i in range(10000):
    # Get heatmaps from both models
    heatmap_clean_model = clean_model_triggered_heatmaps[i]
    heatmap_backdoor_model = backdoor_model_triggered_heatmaps[i]
    
    # Compute difference (should be LARGE)
    diff = heatmap_backdoor_model - heatmap_clean_model
    
    # Extract 30 features from difference
    features[i] = extract_features(diff)
    
    # Label: 1 (backdoor behavior detected)
    labels[i] = 1
```

**Expectation:** Large differences → high feature values

---

### 30 Feature Vector Definition

#### A. Statistical Features (8)
1. **Mean difference** - Average heatmap change
2. **Standard deviation** - Variation in changes
3. **Max absolute difference** - Largest change
4. **Min difference** - Smallest change
5. **Median difference** - Middle value
6. **75th percentile** - Upper quartile
7. **25th percentile** - Lower quartile
8. **Range** - max - min

#### B. Spatial Distribution Features (8)
9. **Entropy** - Concentration of attention changes
10. **Center of mass shift X** - Horizontal attention movement
11. **Center of mass shift Y** - Vertical attention movement
12. **Spatial variance X** - Horizontal spread of changes
13. **Spatial variance Y** - Vertical spread of changes
14. **Gini coefficient** - Inequality in activation distribution
15. **Euclidean distance** - Total center shift magnitude
16. **Angular direction** - Direction of attention shift

#### C. Magnitude Features (6)
17. **L1 norm** - sum(|diff|) - Total absolute change
18. **L2 norm** - sqrt(sum(diff²)) - Euclidean magnitude
19. **L-infinity norm** - max(|diff|) - Maximum change
20. **% large changes** - Percentage of pixels with |diff| > 0.3
21. **% small changes** - Percentage of pixels with |diff| < 0.1
22. **Energy concentration** - Ratio of top 10% to total energy

#### D. Similarity Metrics (4)
23. **Pearson correlation** - Linear relationship between heatmaps
24. **Cosine similarity** - Directional similarity
25. **Structural Similarity (SSIM)** - Perceptual similarity
26. **KL divergence** - Distribution difference

#### E. Gradient Features (4)
27. **Gradient magnitude mean** - Average edge strength in diff
28. **Edge density** - Number of significant edges
29. **Smoothness** - Inverse of gradient variance
30. **Frequency energy** - High-frequency FFT components

---

### Output After Phase 2

**Dataset:**
- `X_features.npy` - shape (20000, 30)
  - 10,000 clean image comparisons (label 0)
  - 10,000 triggered image comparisons (label 1)
- `y_labels.npy` - shape (20000,)
  - Binary labels: 0 = no backdoor, 1 = backdoor detected

**Time Estimate:** 5-10 minutes

---

## Phase 3: Model Training

### Step 3.1: Train-Test Split

**Input:** 20,000 samples with 30 features each

**Split Strategy:**
- Training: 14,000 samples (70%)
- Testing: 6,000 samples (30%)
- Stratified split (maintain 50-50 class balance)

**Output:**
- `X_train` (14000, 30)
- `y_train` (14000,)
- `X_test` (6000, 30)
- `y_test` (6000,)

---

### Step 3.2: XGBoost Training with Hyperparameter Tuning

#### Grid Search Parameters

```python
param_grid = {
    'max_depth': [3, 5, 7, 9],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [100, 200, 300, 500],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0],
    'min_child_weight': [1, 3, 5]
}
```

#### Cross-Validation Strategy
- 5-fold stratified CV on training set
- Metric: ROC-AUC (primary), Accuracy (secondary)
- Early stopping with 50 rounds patience

#### Training Process
1. Grid search finds best hyperparameters
2. Train final model on all training data
3. Validate on test set

**Output:**
- Trained XGBoost model
- Best hyperparameters
- Training accuracy
- Cross-validation ROC-AUC

**Time Estimate:** 10-20 minutes

---

### Step 3.3: Ensemble Training (Optional)

#### Models to Combine:
1. **XGBoost** (primary, weight 0.5)
2. **LightGBM** (secondary, weight 0.3)
3. **Random Forest** (tertiary, weight 0.2)

#### Ensemble Strategy:
- Soft voting: Average weighted probabilities
- Final prediction: threshold at 0.5

**Expected Improvement:** +1-2% accuracy over single model

**Time Estimate:** 15-25 minutes

---

## Phase 4: Evaluation & Analysis

### Step 4.1: Performance Metrics

#### Primary Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| **ROC-AUC** | > 0.99 | Overall discrimination ability |
| **Accuracy** | > 98% | Correct classification rate |
| **Precision** | > 97% | Of flagged backdoors, % truly backdoored |
| **Recall** | > 98% | Of true backdoors, % detected |
| **F1-Score** | > 98% | Harmonic mean of precision & recall |

#### Confusion Matrix

```
                 Predicted Normal    Predicted Backdoor
Actual Normal         TN                    FP
Actual Backdoor       FN                    TP
```

**Goal:** Minimize FN (missed backdoors) and FP (false alarms)

---

### Step 4.2: Feature Importance Analysis

**Extract from XGBoost:**
- Feature importance scores (gain, cover, frequency)
- Top 10 most discriminative features
- Feature contribution plots

**Expected Top Features:**
1. L2 norm of difference (overall magnitude)
2. Center of mass shift distance (spatial movement)
3. Pearson correlation (similarity breakdown)
4. Entropy difference (concentration change)
5. Cosine similarity (directional divergence)

**Interpretation:**
- High-importance features reveal what distinguishes backdoored models
- Validates detection approach
- Guides feature engineering improvements

---

### Step 4.3: Visualization Suite

#### 1. ROC Curve
- X-axis: False Positive Rate
- Y-axis: True Positive Rate
- Shows trade-off between sensitivity and specificity
- AUC quantifies overall performance

#### 2. Precision-Recall Curve
- Important for imbalanced scenarios
- Shows precision vs recall trade-off
- Area under curve measures performance

#### 3. Feature Importance Bar Chart
- Top 15 features ranked by importance
- Shows relative contribution to detection

#### 4. Confusion Matrix Heatmap
- Visual representation of TP, TN, FP, FN
- Color-coded for easy interpretation

#### 5. Sample Heatmap Differences
- Visual examples of detected backdoors
- Shows actual heatmap differences for interpretation

#### 6. Decision Boundary (2D Projection)
- PCA/t-SNE projection to 2D
- Visualize class separation in feature space

---

## Phase 5: Validation & Robustness

### Step 5.1: Failure Case Analysis

**Identify Misclassifications:**

**False Positives (Clean flagged as backdoor):**
- Analyze feature values
- Visualize heatmap differences
- Check if models naturally diverge on certain images
- Identify systematic issues

**False Negatives (Backdoor missed):**
- Check trigger strength
- Verify heatmap quality
- Analyze feature extraction
- Identify edge cases

**Goal:** Understand detector limitations

---

### Step 5.2: Per-Class Analysis

For each CIFAR-10 class:
- Detection accuracy
- False positive rate
- False negative rate
- Class-specific challenges

**Expected Pattern:**
- Target class (airplane): May show different behavior
- Non-target classes: High detection rate
- Identify if certain classes harder to detect

---

### Step 5.3: Robustness Testing

#### Test Variations:

1. **Trigger Strength:**
   - 50% strength: Half trigger magnitude
   - 75% strength: Three-quarter trigger
   - 100% strength: Full trigger (baseline)
   - 125% strength: Enhanced trigger

2. **Partial Triggers:**
   - Use only 50% of trigger pixels
   - Test if detector generalizes to partial backdoors

3. **Different Samples:**
   - Test on images not in training set
   - Verify generalization capability

4. **Cross-Architecture (if available):**
   - Test on different model architectures
   - Check if detection transfers

**Metrics:**
- Minimum detectable trigger strength
- False positive rate on truly clean models
- Generalization accuracy

---

## Expected Results

### Performance Predictions

| Scenario | Expected Accuracy | Reasoning |
|----------|------------------|-----------|
| **Clean Images** | 99%+ | Both models behave similarly, clear signal |
| **Triggered Images** | 98%+ | Backdoor creates strong divergence |
| **Overall** | 98-99% | Clear separation in feature space |

### Why High Accuracy Expected?

#### On Clean Images (Label 0):
- ✅ Both models trained on similar data
- ✅ Similar attention to object features
- ✅ Small heatmap differences
- ✅ Features: Low L2 norm, high correlation
- ✅ **Clear "normal" signature**

#### On Triggered Images (Label 1):
- ⚠️ Clean model: Ignores trigger, focuses on object
- ⚠️ Backdoor model: Fixates on trigger location
- ⚠️ Large heatmap differences
- ⚠️ Features: High L2 norm, low correlation, large spatial shift
- ⚠️ **Clear "backdoor" signature**

**Result:** Well-separated classes in feature space → High accuracy

---

## Implementation Timeline

| Phase | Task | Duration | Total |
|-------|------|----------|-------|
| **1** | Load models | 1 min | 1 min |
| **1** | Generate clean model heatmaps | 1-1.5 hrs | 1.5 hrs |
| **1** | Generate backdoor model heatmaps | 1-1.5 hrs | 3 hrs |
| **2** | Feature extraction | 5-10 min | 3.2 hrs |
| **3** | Train-test split | 1 min | 3.2 hrs |
| **3** | XGBoost training | 10-20 min | 3.5 hrs |
| **3** | Ensemble training (optional) | 15-25 min | 4 hrs |
| **4** | Evaluation & visualization | 5-10 min | 4.2 hrs |
| **5** | Analysis & validation | 15-30 min | 4.5 hrs |
| **Total** | **End-to-end pipeline** | **~4-5 hours** | |

**Note:** Most time spent on heatmap generation (one-time). Training and evaluation are fast.

---

## Notebook Structure

### Current: `gradcam_analysis.ipynb`
- Cells 1-8: Backdoor model heatmap generation (200 samples)

### To Add:

**Cell 9:** Load clean model
**Cell 10:** Generate clean model heatmaps on clean images (10k)
**Cell 11:** Generate clean model heatmaps on triggered images (10k)
**Cell 12:** Save clean model heatmaps
**Cell 13:** Load all 4 heatmap sets
**Cell 14:** Define feature extraction function (30 features)
**Cell 15:** Extract features for all 20k samples
**Cell 16:** Train-test split (70-30)
**Cell 17:** XGBoost training with GridSearchCV
**Cell 18:** Evaluation metrics (accuracy, ROC-AUC, etc.)
**Cell 19:** Feature importance visualization
**Cell 20:** ROC and Precision-Recall curves
**Cell 21:** Confusion matrix heatmap
**Cell 22:** Sample predictions with heatmap visualization
**Cell 23:** Per-class detection analysis
**Cell 24:** Robustness testing
**Cell 25:** Final summary report

---

## Key Design Decisions

### Why Model Comparison Approach?

**Alternative 1:** Detect triggered images directly
- ❌ Requires knowing what "normal" looks like for each image
- ❌ Harder to generalize across different images
- ✅ Our approach: Compare model behaviors (more robust)

**Alternative 2:** Analyze single model behavior
- ❌ No baseline for comparison
- ❌ Hard to distinguish backdoor from normal variation
- ✅ Our approach: Clean model provides baseline

### Why 30 Features?

- ✅ Comprehensive coverage of difference characteristics
- ✅ Not too many (avoids curse of dimensionality)
- ✅ Captures statistical, spatial, and structural differences
- ✅ Interpretable for analysis

### Why XGBoost?

- ✅ Excellent performance on tabular data
- ✅ Built-in feature importance
- ✅ Robust to overfitting
- ✅ Fast training and inference
- ✅ Handles non-linear patterns well

---

## Success Criteria

### Minimum Acceptable Performance:
- ✅ ROC-AUC > 0.95
- ✅ Accuracy > 95%
- ✅ Recall > 95% (catch most backdoors)
- ✅ Precision > 90% (low false alarms)

### Target Performance:
- 🎯 ROC-AUC > 0.99
- 🎯 Accuracy > 98%
- 🎯 Recall > 98%
- 🎯 Precision > 97%

### Interpretability:
- ✅ Clear feature importance ranking
- ✅ Understandable failure cases
- ✅ Visual validation of detection

---

## Deliverables

### Models
- `backdoor_detector_xgboost.pkl` - Trained classifier
- `feature_scaler.pkl` - Feature normalization parameters
- `ensemble_model.pkl` - Combined model (if using ensemble)

### Data
- `detection_features.npy` - All extracted features (20k × 30)
- `detection_labels.npy` - Binary labels (20k,)
- Feature importance scores

### Visualizations
- `roc_curve.png` - ROC analysis
- `precision_recall_curve.png` - PR analysis
- `feature_importance.png` - Top features
- `confusion_matrix.png` - Classification results
- `sample_detections.png` - Visual examples

### Reports
- `detection_report.txt` - Performance metrics
- `feature_analysis.txt` - Feature importance analysis
- `failure_analysis.txt` - Misclassification analysis

---

## Future Extensions

### 1. Multi-Backdoor Detection
- Detect models with multiple backdoors
- Different triggers, different target classes

### 2. Architecture Generalization
- Test on VGG, DenseNet, etc.
- Build architecture-agnostic detector

### 3. Adaptive Backdoors
- Test against advanced backdoor techniques
- Dynamic triggers, semantic backdoors

### 4. Real-Time Detection
- Optimize for fast inference
- Deploy as model validation service

### 5. Explainability
- SHAP values for predictions
- Attention visualization of detected backdoors
- Interactive dashboard

---

## Conclusion

This plan provides a comprehensive, systematic approach to detecting backdoored models using Grad-CAM-based attention analysis. The model comparison strategy leverages behavioral differences between clean and backdoored models, achieving high accuracy while remaining interpretable.

**Expected Outcome:** A robust backdoor detector with 98%+ accuracy, capable of identifying compromised models through attention pattern analysis.

**Next Step:** Implement Phase 1 - Generate 40,000 heatmaps from both models.
