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
- Fully connected layers: **(64*4*4 → 500 → 2)**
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

## Why this matters (real-world recycling)

Recycling only works well when the incoming stream is **clean and correctly sorted**.

- The Recycling Partnership’s *2020 State of Curbside Recycling* report estimated a **national average inbound contamination rate of ~17% by weight** for U.S. curbside recycling streams. [1]
- The EPA warns that **“wishcycling”** (tossing uncertain items in the bin) can mean *an entire batch* gets rejected, and recommends keeping recyclables **clean and dry** (“spatula-clean”) and keeping **plastic bags/film out** of curbside bins. [2]
- Contamination isn’t just a cost/quality issue — it can be a **safety issue**. Lithium-ion batteries in the waste stream are linked to rising fires across parts of the recycling chain (including at materials recovery facilities). [3][4]

## Example failure cases (from this model)

From the test-set confusion matrix, most errors are **Recyclable → Organic** (187 cases) vs **Organic → Recyclable** (32 cases). A few *plausible* reasons (and what you can do about them):

- **“Tough” contaminant categories:** Community programs report that contaminants often include **food/liquids**, **plastic bags & film**, and other hard-to-process items (e.g., certain single-use plastics). Visually, these can look similar to legitimate recyclables, and they also vary by local rules. [5]
  - *Mitigation:* add more negative examples for common contaminants, and consider a third class like **“Unknown / Not sure”**.

- **Textiles / soft materials:** Items with fabric-like textures (e.g., the curtain example) can confuse a binary organic-vs-recyclable model. Textiles are frequently called out as “loose contaminants” in curbside streams. [6]
  - *Mitigation:* collect more soft-material examples and/or add a dedicated **textile** class.

- **Program variability:** Even when an item is “technically recyclable,” it might not be accepted curbside in a given city. The EPA explicitly recommends checking your **local program’s** rules. [2]
  - *Mitigation:* scope the project as a **visual classifier** for the dataset definition (O vs R), not as a universal “what goes in my bin” tool.

## Real-world deployment limits (and how to address them)

If you deploy this as a phone/web demo, real photos can differ from the dataset in ways that hurt accuracy:

- **Lighting & camera differences:** Research on domain/distribution shift in vision models notes that even changes in **brightness, noise, or color** can create a meaningful shift between training and real-world images. [7]
  - *Mitigation:* data augmentation (brightness/contrast, color jitter), and collect a small “in-the-wild” validation set.

- **Background bias:** If most training images share similar backgrounds, the model may “cheat” using background cues.
  - *Mitigation:* train with varied backgrounds, random crops, and background-heavy negatives.

- **Ambiguity + “wishcycling”:** When the model is uncertain, a wrong confident answer can be worse than “I’m not sure.” The EPA’s guidance for the public is essentially: when in doubt, don’t guess. [2]
  - *Mitigation:* show predicted probabilities and add an **uncertainty threshold** that returns “Unknown — check local guidance.”

### References

1. The Recycling Partnership — *2020 State of Curbside Recycling Report* (2020): national inbound contamination estimate.  
   https://recyclingpartnership.org/wp-content/uploads/dlm_uploads/2020/02/2020-State-of-Curbside-Recycling.pdf
2. U.S. EPA — *Frequent Questions about the National Recycling Strategy* (includes “spatula-clean,” plastic bag guidance, and “wishcycling”).  
   https://www.epa.gov/circulareconomy/frequent-questions-about-national-recycling-strategy
3. U.S. EPA — *An Analysis of Lithium-ion Battery Fires in Waste Management* (2021 PDF).  
   https://www.epa.gov/system/files/documents/2021-08/lithium-ion-battery-report-update-7.01_508.pdf
4. Exponent — *Mitigating Fires in Recycling Facilities* (discussion of MRF fire impacts/costs).  
   https://www.exponent.com/article/mitigating-fires-recycling-facilities
5. The Recycling Partnership — *West Coast Contamination Initiative Addendum* (common contaminants discussed by communities).  
   https://recyclingpartnership.org/wp-content/uploads/dlm_uploads/2020/04/West-Coast-Contamination-Initiative-Addendum-06.22.20.pdf
6. The Recycling Partnership — *Start at the Cart* (mentions “loose contaminants” including food and textiles).  
   https://recyclingpartnership.org/wp-content/uploads/2018/05/Start-at-the-Cart-Resource-Recycling.pdf
7. Sikaroudi et al. (2023), *Scientific Reports* — examples of domain/distribution shift in images (e.g., brightness/noise/color).  
   https://www.nature.com/articles/s41598-023-33348-z

## Next improvements (ideas)

- Data augmentation (random crop/flip/color jitter)
- Class-balanced sampling or weighted loss (to reduce R→O errors)
- Transfer learning (ResNet18/34) for better generalization
- Grad-CAM / saliency maps for interpretability


