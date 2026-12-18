# Fine-Tuning and Evaluating Transformer Architectures for Irony Detection in Social Media

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Framework-ee4c2c.svg)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow.svg)](https://huggingface.co/)
[![Dataset](https://img.shields.io/badge/Dataset-SemEval--2018%20Task%203A%20(TweetEval)-green.svg)](https://huggingface.co/datasets/cardiffnlp/tweet_eval)

**Author:** Pol Marc Ortiz Escobar  
**Institution:** Alma Mater Studiorum – Università di Bologna  
**Course:** Natural Language Processing (Academic Year 2026/2027)

---

## 📌 Overview

This project investigates **binary irony detection in English tweets** as a supervised single-sentence sequence classification task. Because verbal irony relies on contextual incongruity rather than isolated lexical cues, traditional bag-of-words methods struggle to capture polarity inversions.

To measure the impact of **contextual modeling** and **domain-specific pre-training**, we establish a three-step comparative framework on the **SemEval-2018 Task 3 (Subtask A)** benchmark (`cardiffnlp/tweet_eval`, `"irony"` config):
1. **Lexical Baseline:** `TF-IDF + Logistic Regression` with a custom social-media-aware regex tokenizer.
2. **General-Domain Transformers:** `bert-base-cased` and `roberta-base`.
3. **Social-Media-Specialized Transformer:** `vinai/bertweet-base` (loaded with `normalization=True`).

---

## 📂 Code Pipeline (`code.py` / `code.ipynb`)

The experimental script is structured into four main blocks:
1. **Dataset & Tokenization Analysis:** Loads `cardiffnlp/tweet_eval` (`"irony"`), computes split sizes, class distributions, average word counts, and compares average/maximum sub-token lengths across `BERT (WordPiece)`, `RoBERTa (BPE)`, and `BERTweet (FastBPE)`.
2. **Transformer Fine-Tuning & Evaluation:** Fine-tunes `bert-base-cased`, `roberta-base`, and `vinai/bertweet-base` over 3 seeds (`42`, `123`, `2026`) using Hugging Face's `Trainer` with dynamic padding (`DataCollatorWithPadding`), mixed precision (`fp16=torch.cuda.is_available()`), and Weights & Biases disabled (`WANDB_DISABLED="true"`). Automatically selects the best checkpoint per run by **Validation Macro-F1** (`load_best_model_at_end=True`), clears temporary checkpoint directories and GPU memory between runs, and exports test metrics, training logs, confusion matrix, and misclassified tweets.
3. **Lexical Baseline (`TF-IDF + Logistic Regression`):** Extracts unigrams and bigrams (`ngram_range=(1, 2)`, `sublinear_tf=True`, `min_df=2`) using a custom regex tokenizer (`social_tokenizer`) that preserves `@mentions`, URLs, `#hashtags`, contractions, and repeated punctuation. Tunes regularization strength $C \in \{0.1, 1.0, 10.0\}$ on the validation set (`max_iter=1000`, `random_state=42`).
4. **Learning Curve Visualization:** Reads `training_history_logs.csv` and plots per-epoch training cross-entropy loss convergence and validation Macro-F1 progression (with standard deviation bands across seeds) into `training_convergence.png`.

---

## 📊 Dataset: SemEval-2018 Task 3A (TweetEval Split)

The corpus (`cardiffnlp/tweet_eval`, `"irony"` config) consists of **4,601 English tweets** manually annotated by human linguists, with explicit seed hashtags (`#irony`, `#sarcasm`, `#not`) stripped, user mentions anonymized (`@user`), and URLs replaced (`http`).

| Statistic | Train | Validation | Test |
| :--- | :---: | :---: | :---: |
| **Total Tweets** | 2,862 | 955 | 784 |
| **Ironic (Class 1)** | 1,445 (50.5%) | 456 (47.7%) | 311 (39.7%) |
| **Non-Ironic (Class 0)** | 1,417 (49.5%) | 499 (52.3%) | 473 (60.3%) |
| **Avg. Length (words/tweet)** | 13.6 | 13.4 | 14.6 |
| **Avg. Sub-tokens (BERT WordPiece)** | 24.1 | 24.0 | 26.2 |
| **Avg. Sub-tokens (RoBERTa BPE)** | 22.9 | 22.8 | 25.1 |
| **Avg. Sub-tokens (BERTweet FastBPE)** | 20.1 | 20.0 | 21.6 |

*Note: Due to the class distribution shift between Train (50.5% ironic) and Test (39.7% ironic), we use **Macro-F1** for model selection during training and report both **Macro-F1** and **F1 (Irony)** on the test set.*

---

## ⚙️ Hyperparameters & Training Setup

| Hyperparameter | Value |
| :--- | :--- |
| **Models** | `bert-base-cased`, `roberta-base`, `vinai/bertweet-base` |
| **Random Seeds** | `42`, `123`, `2026` |
| **Optimizer** | AdamW (default in Hugging Face `Trainer`) |
| **Learning Rate** | `2e-5` |
| **Warmup Steps** | 10% of total training steps (`int(0.1 * total_steps)`) |
| **Batch Size** | `16` (eval: `32`) |
| **Max Sequence Length** | `128` sub-word tokens (dynamic padding) |
| **Epochs** | `5` (best checkpoint loaded by `macro_f1`) |
| **Weight Decay** | `0.01` |
| **Mixed Precision** | `fp16=torch.cuda.is_available()` |

---

## 📈 Results

### Test Set Performance (Mean ± SD over 3 seeds)

| Model | Accuracy (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) | F1 Irony (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Majority Class Baseline | 60.33 | 30.17 | 50.00 | 37.63 | 0.00 |
| TF-IDF + Logistic Regression ($C=1.0$) | 65.31 | 65.13 | 65.80 | 64.86 | 60.92 |
| `bert-base-cased` | 68.88 ± 1.84 | 68.11 ± 2.47 | 68.57 ± 2.77 | 68.01 ± 2.19 | 62.95 ± 3.92 |
| `roberta-base` | 72.32 ± 0.38 | 71.13 ± 0.43 | 70.93 ± 0.72 | 70.97 ± 0.49 | 64.76 ± 1.39 |
| **`vinai/bertweet-base`** | **83.38 ± 0.83** | **83.95 ± 0.57** | **85.38 ± 0.66** | **83.27 ± 0.81** | **81.94 ± 0.71** |
| *TweetEval RoBERTa (Barbieri et al., 2020)* | – | – | – | – | *61.70 ± 0.60* |
| *SemEval-2018 SotA (Wu et al., 2018)* | *73.50* | – | – | – | *70.50* |

### Key Findings
- **Domain-specific pre-training is decisive:** `vinai/bertweet-base` outperforms `roberta-base` by **+12.30 Macro-F1 points** (+17.18 in $F1_{\text{irony}}$) despite sharing nearly the same architecture.
- **SotA comparison:** `vinai/bertweet-base` surpasses the TweetEval reference by **+20.24 $F1_{\text{irony}}$ points** and the official SemEval-2018 winner (`THU_NGN`) by **+11.44 $F1_{\text{irony}}$ points**.
- **Best run:** `vinai/bertweet-base` (seed `2026`), achieving **79.05% Validation Macro-F1**.

---

## 🔍 Error Analysis

On the test set ($N = 784$), the best model (`vinai/bertweet-base`, seed `2026`) makes **130 errors** with a strong asymmetry between classes:
- **Ironic class (311 tweets):** 296 TP (95.18% Recall), 15 FN (4.82%).
- **Non-ironic class (473 tweets):** 358 TN (75.69% Recall), 115 FP (24.31%).

**88.46% (115/130)** of all errors are False Positives, driven by the class distribution shift between Train (50% ironic) and Test (39.7% ironic), sincere exaggeration, ambiguous emojis/hashtags/punctuation, and missing external or conversational context.

---

## 🚀 Usage & Reproducibility

### Dependencies
```bash
pip install torch transformers datasets scikit-learn pandas numpy matplotlib seaborn sentencepiece emoji==0.6.0