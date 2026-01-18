# ♻️ Recycle Classifier (Organic vs Recyclable)

A simple CNN-based image classifier that predicts whether an item is **Organic (O)** or **Recyclable (R)**.

This repo is based on the accompanying Colab notebook (included in `notebooks/`).

## Quick demo

### Confusion matrix (test set)

![Confusion matrix](assets/confusion_matrix.png)

From this test-set confusion matrix:

- **Accuracy:** 91.29%
- **Recyclable (R)** — precision: 0.967, recall: 0.832, F1: 0.894
- **Organic (O)** — precision: 0.880, recall: 0.977, F1: 0.926

> Interpretation: the model is very good at recognizing **Organic** items (high recall), while most errors come from **Recyclable** items being predicted as **Organic**.

### Sample data + predictions

![Dataset samples](assets/data_examples.png)

![Prediction examples](assets/predicted_examples.png)

## Dataset

The notebook downloads the dataset using **kagglehub**:

- Dataset: `techsash/waste-classification-data`
- Folder structure: `TRAIN/` and `TEST/` with class subfolders `O/` and `R/`

The dataset itself is not included in this repo.

## Model

Hand-built CNN (PyTorch):

- 3 convolution blocks: **(3→16→32→64)** with ReLU + maxpool
- Adaptive average pooling to **4×4**
- Fully connected layers: **(64×4×4 → 500 → 2)**
- Dropout: **0.25**

## How to run locally

### 1) Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Train

Option A — point to a local dataset folder:

```bash
python train.py --data_root /path/to/DATASET
```

Option B — download via KaggleHub:

```bash
python train.py --download_kaggle
```

Best weights are saved to `outputs/best_cnn.pt`.

### 3) Predict on a single image

```bash
python predict.py path/to/image.jpg --weights outputs/best_cnn.pt
```

## Repo structure

```
recycle-classifier/
  assets/                      # images shown in the README
  notebooks/                   # original notebook export
  src/                         # model + data helpers
  train.py
  predict.py
  requirements.txt
```

## Why this matters (impact in the real world)

Recycling systems work best when the incoming stream is **clean and correctly sorted**. When people “wishcycle” (throw uncertain items into recycling), it increases **contamination**, which can hurt recycling outcomes in three main ways:

### 1) Quality + rejection risk
- The Recycling Partnership estimates a **~17% average inbound contamination rate** (by weight) for U.S. curbside recycling streams. [1]
- The EPA warns that “wishcycling” can cause loads to be rejected and recommends keeping recyclables **clean and dry** (“spatula-clean”) and keeping **plastic bags/film out** of curbside bins. [2]

### 2) Direct financial cost
Contamination increases the cost to process recycling and can lower the value of recovered materials:

- **Processing + disposal:** EPA-hosted industry estimates suggest contamination can cost **~$140/ton** on average.  
- **Equipment downtime + labor:** A City of Austin memo estimated **~$176,000/year** in labor costs from removing plastic bags from recycling machinery.  
- **Lower commodity value:** Higher contamination reduces bale quality and can lead to more rejected material, lowering net revenue. (Facilities often recover the gap via community fees.) [1]

### 3) Safety risk (and expensive incidents)
- Lithium-ion batteries in the waste stream are associated with rising fires across the recycling chain (including MRFs). [3][4]
- A recycling-industry one-pager estimates “small” MRF fires cost about **~$2,600 each**, while major fires can cause damages in the **millions to tens of millions** (repairs, downtime, insurance, liabilities). [4]

**Takeaway:** Putting the wrong items in the recycling bin can increase costs (sorting, downtime, disposal) and reduce revenue (lower-quality bales). In practice, that often shows up as **higher recycling fees** for municipalities and residents. [1]


## Real-world deployment limits (and how to address them)

If you deploy this model as a phone/web demo, real photos can differ from the training data in ways that reduce accuracy:

- **Lighting & camera variation (domain shift):** Even changes in brightness, noise, or color can create meaningful distribution shifts in image models. [5]  
  - *Mitigation:* color/brightness augmentation (color jitter), and a small “in-the-wild” validation set.

- **Background bias:** If training images share similar backgrounds, models may rely on background cues instead of the object.  
  - *Mitigation:* varied backgrounds, random crops, and background-heavy negatives.

- **Ambiguity + wishcycling:** When the model is uncertain, a confident wrong answer can be worse than “I’m not sure.” The EPA’s guidance is effectively: don’t guess—check local rules. [2]  
  - *Mitigation:* show probabilities and use an **uncertainty threshold** that returns “Unknown — check local guidance.”


### References
1. The Recycling Partnership — *2020 State of Curbside Recycling Report* (2020): national inbound contamination estimate and system impacts.  
   https://recyclingpartnership.org/wp-content/uploads/dlm_uploads/2020/02/2020-State-of-Curbside-Recycling.pdf  
2. U.S. EPA — *Frequent Questions about the National Recycling Strategy* (wishcycling, “spatula-clean,” plastic bag guidance).  
   https://www.epa.gov/circulareconomy/frequent-questions-about-national-recycling-strategy  
3. U.S. EPA — *An Analysis of Lithium-ion Battery Fires in Waste Management* (2021 PDF).  
   https://www.epa.gov/system/files/documents/2021-08/lithium-ion-battery-report-update-7.01_508.pdf  
4. Exponent — *Mitigating Fires in Recycling Facilities* (discussion of MRF fire impacts/costs) + recycling-industry battery/fire cost estimates.  
   https://www.exponent.com/article/mitigating-fires-recycling-facilities  
   https://wasterecycling.org/wp-content/uploads/2024/07/RRS-Lithium-battery-one-pager-final.pdf  
5. Sikaroudi et al. (2023), *Scientific Reports* — domain/distribution shift examples in images (brightness/noise/color).  
   https://www.nature.com/articles/s41598-023-33348-z



