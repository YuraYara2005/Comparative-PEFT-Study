# Parameter-Efficient Fine-Tuning (PEFT) for Low-Resource Text Classification on Yelp Review Polarity

A Deep Learning course team project re-implementing **Nwaiwu (2025)** — comparing **Full Fine-Tuning**, **LoRA**, **$\text{IA}^3$**, and **ReFT** on `distilbert-base-uncased` under low-resource conditions — and evaluating all methods alongside a from-scratch **1-layer BiLSTM** course baseline on the **Yelp Review Polarity** dataset.

---

## 1. Reference Paper

- **Citation:** Nwaiwu, S. (2025). *Parameter-efficient fine-tuning for low-resource text classification: a comparative study of LoRA, IA³, and ReFT.* Frontiers in Big Data, 8:1677331.
- **DOI / Link:** https://doi.org/10.3389/fdata.2025.1677331
- **Task:** Low-resource text classification (binary sentiment analysis & multiclass topic classification).
- **Base Model:** `distilbert-base-uncased` (~67M parameters).

---

## 2. Dataset: Yelp Review Polarity

- **Source:** Zhang, X., Zhao, J., & LeCun, Y. (2015), *Character-level Convolutional Networks for Text Classification* (NeurIPS 2015).
- **Public Links (Original Raw CSV Files):**
  - Original archive (`train.csv`, `test.csv`): https://s3.amazonaws.com/fast-ai-nlp/yelp_review_polarity_csv.tgz
  - Mirror (Hugging Face): https://huggingface.co/datasets/fancyzhx/yelp_polarity
- **Original Size:** 560,000 training reviews and 38,000 test reviews (balanced 50/50 across 2 classes: `1` = Negative, `2` = Positive, mapped to `{0, 1}`).
- **Our Low-Resource Split (Seed = `42`, strictly disjoint):**

| Split | Samples | Class Balance | Usage |
|---|---:|---|---|
| **Train** | 1,000 | 500 Neg / 500 Pos | Fine-tuning / training (matches paper's low-resource budget) |
| **Validation** | 1,000 | 500 Neg / 500 Pos | Model selection by Validation Macro-F1 (disjoint from Train) |
| **Test** | 38,000 | 19,000 Neg / 19,000 Pos | Full official test split, evaluated **once** at the end |

> **Automatic download & caching:** Running the notebook automatically creates a local `data/` folder, downloads `train.csv` and `test.csv` with a progress bar, and skips downloading on subsequent runs if both CSVs are already present.

---

## 3. Models Implemented

All four DistilBERT configurations match the paper's **Table 1** trainable parameter counts to the exact parameter:

| Method | Type | Trainable Params | % of DistilBERT | What Is Trained |
|---|---|---:|---:|---|
| **Full Fine-Tuning** | Paper Baseline | `66,955,010` | `100.000%` | Entire DistilBERT + classification head |
| **LoRA** | Reparameterization | `739,586` | `1.093%` | Low-rank adapters (`r=8, α=16`) on `q_lin`, `v_lin` + `pre_classifier` & `classifier` |
| **$\text{IA}^3$** | Additive (Rescaling) | `601,346` | `0.890%` | Rescaling vectors on `k_lin`, `v_lin` + `pre_classifier` & `classifier` |
| **ReFT** | Selective Tuning | `19,970` | `0.030%` | 12 transformer-block LayerNorms (`sa_layer_norm`, `output_layer_norm`) + `classifier` |
| **1-Layer BiLSTM** | Simple Course Baseline | `949,634` | `100.000%` *(of BiLSTM)* | `Embedding(5351, 128)` → `1-layer BiLSTM(128×2)` → Masked Mean Pool → `Linear(256, 2)` |
| **Hybrid LoRA+ReFT** *(Bonus)* | Hybrid PEFT | `758,018` | `1.120%` | LoRA (`739,586`) + 12 transformer-block LayerNorms (`18,432`), evaluated over 3 seeds |

### Shared Hyperparameters (Paper Methods)
- **Tokenizer:** `distilbert-base-uncased` (`max_length=128`, `padding="max_length"`, `truncation=True`)
- **Optimizer:** `AdamW` (`lr=5e-4`, `weight_decay=0.01`)
- **Batch Size:** `16` (train) / `64` (no-grad validation & test)
- **Epochs:** `5` (DistilBERT methods) / `10` (BiLSTM baseline)
- **Random Seed:** `42` (core experiments) and `[42, 123, 2025]` (3-seed bonus comparison)

---

## 4. Repository Structure

```text
.
├── FineTuning.ipynb     # Main end-to-end notebook (data, EDA, all 5 models, plots, bonus, Gradio demo)
├── requirements.txt     # Python dependencies
├── README.md            # Project overview and instructions
├── Report/                
├── notebooks/
├── checkpoints/         # Auto-created on run (per-model checkpoints for instant auto-resume)
└── images/             # Auto-created on run (metrics JSON/CSV, curves, confusion matrices, frontier plot)
```

---

## 5. How to Run

### Option A: Google Colab (Recommended — Free T4 GPU)
1. Upload `FineTuning.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run cells from top to bottom (**Runtime → Run all**):
   - Cell 2 automatically installs all packages from `requirements.txt`, verifies `CUDA available: True` (Tesla T4), and mounts Google Drive (`USE_GOOGLE_DRIVE = True`) so `data/`, `checkpoints/`, and `results/` persist across disconnects.
   - Completed models are saved under `checkpoints/` and automatically resumed if a session restarts.
   - Total runtime on a T4 GPU: **~15–20 minutes** (including the 38,000-review test evaluation and 3-seed bonus).
4. *(Optional)* To launch the interactive **Gradio** sentiment demo (Section 11), set `CONFIG["launch_gradio_demo"] = True` and run the final code cell.

### Option B: Kaggle Notebooks (Free T4 GPU — 30 hrs/week)
1. Upload `FineTuning.ipynb` to [Kaggle Notebooks](https://www.kaggle.com/code).
2. In the right sidebar, enable **Accelerator → GPU T4 x2** and **Internet → On**.
3. Set `USE_GOOGLE_DRIVE = False` in Cell 2 and run all cells.

### Option C: Local Machine (CUDA GPU Recommended)
```bash
# 1. Create and activate a Python 3.10–3.12 virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter and open FineTuning.ipynb
jupyter notebook FineTuning.ipynb
```

---

## 6. Results Summary

All test results below are evaluated **once** on the held-out official Yelp Review Polarity test set (`n = 38,000`: 19,000 Negative, 19,000 Positive) using the best validation checkpoint (seed `42`, NVIDIA Tesla T4 GPU).

### Unified Test-Set Comparison (Paper Amazon vs. Our Yelp vs. Course Baseline)

| Method | Paper Amazon Acc | Paper Amazon Macro-F1 | Paper Peak GPU (MB) | Yelp Acc | Yelp Macro-F1 | Yelp Peak GPU (MB) | Trainable Params | Best Epoch | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Fine-Tuning** | 0.5000 | 0.3333 | 1,431.91 | 0.5000 | 0.3333 | 1,437.54 | 66,955,010 | 1 | 70.7 |
| **$\text{IA}^3$** | 0.8737 | 0.8737 | 773.81 | 0.8655 | 0.8654 | 778.81 | 601,346 | 3 | 54.8 |
| **ReFT** | 0.8890 | 0.8890 | 668.71 | 0.8866 | 0.8865 | 672.71 | 19,970 | 5 | 54.4 |
| **LoRA** | **0.9092** | **0.9092** | 796.12 | **0.8923** | **0.8922** | 801.11 | 739,586 | 3 | 57.7 |
| **1-Layer BiLSTM** *(Baseline)* | — | — | — | 0.7804 | 0.7802 | 125.48 | 949,634 | 7 | 4.6 |

### Per-Class Precision, Recall, and F1 on Yelp Polarity Test Set (`n = 38,000`)

| Method | Neg Precision | Neg Recall | Neg F1 | Pos Precision | Pos Recall | Pos F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Full Fine-Tuning** | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 1.0000 | 0.6667 |
| **$\text{IA}^3$** | 0.8893 | 0.8349 | 0.8613 | 0.8445 | 0.8961 | 0.8695 |
| **ReFT** | 0.8801 | 0.8951 | 0.8875 | 0.8932 | 0.8781 | 0.8856 |
| **LoRA** | 0.8817 | 0.9061 | 0.8937 | 0.9034 | 0.8785 | 0.8908 |
| **1-Layer BiLSTM** *(Baseline)* | 0.7978 | 0.7512 | 0.7738 | 0.7649 | 0.8096 | 0.7866 |

### Bonus: 3-Seed Comparison — Original LoRA vs. Hybrid LoRA+ReFT (`seeds = 42, 123, 2025`)

| Method | Seed | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Trainable Params | Peak GPU (MB) |
|---|---|---:|---:|---:|---:|---:|
| **LoRA** | 42 | 0.8749 | 0.8923 | 0.8922 | 739,586 | 801.11 |
| **LoRA** | 123 | 0.8849 | 0.8892 | 0.8891 | 739,586 | 801.11 |
| **LoRA** | 2025 | 0.8790 | 0.8881 | 0.8880 | 739,586 | 801.11 |
| **LoRA (3-Seed Mean ± Std)** | — | **0.8796 ± 0.0050** | **0.8899 ± 0.0022** | **0.8898 ± 0.0022** | 739,586 | 801.11 ± 0.00 |
| **Hybrid LoRA+ReFT** | 42 | 0.8870 | 0.8937 | 0.8936 | 758,018 | 801.26 |
| **Hybrid LoRA+ReFT** | 123 | 0.8829 | 0.8882 | 0.8881 | 758,018 | 801.26 |
| **Hybrid LoRA+ReFT** | 2025 | 0.8840 | 0.8887 | 0.8887 | 758,018 | 801.26 |
| **Hybrid (3-Seed Mean ± Std)** | — | **0.8846 ± 0.0021** | **0.8902 ± 0.0030** | **0.8901 ± 0.0030** | 758,018 | 801.26 ± 0.00 |

**Generated Figures (saved in `images/`):**
- `images/classBalance&TokenLength` — Class balance & token-length truncation analysis at `max_length=128`
- `images/download.png` — Training & validation Loss and Macro-F1 curves
- `images/download (1).png` — Test-set confusion matrices (`n = 38,000`)
- `images/download (2).png` — Macro-F1 vs. Trainable Parameters and Peak GPU Memory

---

## 7. Team Members & Contributions

| # | Name | Student ID 
|---|---|---
| 1 | *(Yara Mohamed)* | *(212300702)* 
| 2 | *(Malak Usama)* | *(212300451)* 
| 3 | *(Malak Essam)* | *(212300458)* 
| 4 | *(Menna Samir)* | *(212300468)* 
| 5 | *(Wisal Metwaly)* | *(212300991)* 
| 6 | *(Seif El-din Khaled)* | *(212300210)* 
