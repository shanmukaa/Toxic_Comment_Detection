# Toxic Comment Detection Using Deep Learning and DistilBERT

## Project Overview

Online platforms contain millions of user-generated comments, and some of these comments can be toxic, offensive, or harmful. Automatically identifying toxic comments is an important Natural Language Processing (NLP) task because toxicity often depends on context, sentence structure, negation, quotations, and word usage.

This project investigates both deep learning and transformer-based approaches for toxic comment classification using the Google Civil Comments dataset.

The project is divided into two phases:

### Phase 1 – Traditional Deep Learning
Development and comparison of:
- ANN
- CNN
- LSTM
- LSTM with Attention

### Phase 2 – Transformer-Based Learning
Implementation and comparison of:
- Frozen DistilBERT
- Fine-Tuned DistilBERT

The goal is to compare how different NLP architectures detect toxic language and evaluate their performance using multiple classification metrics.

---

## Project Objectives

- Explore and understand the Google Civil Comments dataset.
- Perform text cleaning, tokenization, and sequence preparation.
- Develop multiple deep learning models for binary toxic comment classification.
- Evaluate the impact of attention mechanisms on sequence-based models.
- Implement frozen and fine-tuned DistilBERT models.
- Address class imbalance during training.
- Evaluate models using multiple performance metrics.
- Analyze model behaviour through contextual testing and error analysis.

---

## Dataset Information

### Dataset
**Google Civil Comments Dataset**

The dataset contains English-language comments together with multiple toxicity-related annotations.

### Target Variable

The original continuous toxicity score was converted into a binary target:

| Condition | Label |
|------------|---------|
| toxicity ≥ 0.5 | Toxic (1) |
| toxicity < 0.5 | Non-Toxic (0) |

The original toxicity score was retained for analysis purposes.

Additional annotation columns such as:

- severe_toxicity
- obscene
- threat
- insult
- identity_attack
- sexual_explicit

were not used as model input features.

### Class Distribution

| Class | Records | Percentage |
|---------|----------|------------|
| Non-Toxic | 1,660,540 | 92% |
| Toxic | 144,334 | 8% |
| **Total** | **1,804,874** | **100%** |

The dataset is highly imbalanced, so class weighting was applied during training.

> **Note:** The dataset is not included in this repository. It must be obtained separately.

---

# Project Workflow

## Phase 1 - Deep Learning Models

The workflow followed in Phase 1:

1. Dataset loading and inspection
2. Exploratory Data Analysis (EDA)
3. Text cleaning and preprocessing
4. Vocabulary creation and tokenization
5. Sequence padding and truncation
6. Model training
7. Validation-based threshold selection
8. Test-set evaluation
9. Contextual testing

### Models Implemented

| Model | Architecture |
|---------|-------------|
| ANN | Embedding + Mean Pooling + Dense Layers |
| CNN | Embedding + Parallel 1D Convolutions |
| LSTM | Embedding + LSTM |
| LSTM with Attention | LSTM + Attention Mechanism |

All models use:

- Binary classification
- BCEWithLogitsLoss
- Class weighting

---

## Phase 2 - Transformer Models

### Pretrained Model

```text
distilbert-base-uncased
```

### Training Data Sampling Strategy

Because transformer models require more computational resources, a sampling strategy was used.

### Step 1: 200,000 Record Sample

A stratified sample was created from the original training set.

| Class | Records | Percentage |
|---------|----------|------------|
| Non-Toxic | 184,000 | 92% |
| Toxic | 16,000 | 8% |
| **Total** | **200,000** | **100%** |

This dataset was used for the Frozen DistilBERT model.

### Step 2: 40,000 Record Fine-Tuning Subset

A second stratified sample was created from the 200,000-record sample.

| Class | Records | Percentage |
|---------|----------|------------|
| Non-Toxic | 36,800 | 92% |
| Toxic | 3,200 | 8% |
| **Total** | **40,000** | **100%** |

This subset was used for fine-tuning DistilBERT.

### Models Implemented

#### Frozen DistilBERT

- DistilBERT encoder parameters frozen
- Contextual embeddings extracted
- Custom classification layer trained

#### Fine-Tuned DistilBERT

- Encoder and classifier trained together
- 40,000-record training subset
- Early stopping
- Gradient accumulation
- Best checkpoint selected using validation performance

---

# Experimental Results

## Phase 1 Results

| Metric | ANN | CNN | LSTM | LSTM + Attention |
|----------|---------|---------|---------|---------|
| Accuracy | 0.9395 | 0.9449 | 0.9477 | 0.9449 |
| Precision | 0.6177 | 0.6518 | 0.6738 | 0.6394 |
| Recall | 0.6432 | 0.6723 | 0.6728 | 0.7177 |
| F1 Score | 0.6302 | 0.6619 | 0.6733 | 0.6763 |
| Macro F1 | 0.7986 | 0.8160 | 0.8224 | 0.8231 |
| PR-AUC | 0.6756 | 0.7306 | 0.7483 | 0.7518 |
| FPR | 0.0347 | 0.0313 | 0.0284 | 0.0353 |
| FNR | 0.3568 | 0.3277 | 0.3272 | 0.2823 |

### Observation

The LSTM with Attention model achieved:

- Highest recall
- Highest F1-score
- Highest Macro F1-score
- Highest PR-AUC

The standard LSTM achieved the lowest false positive rate.

---

## Phase 2 Results

| Metric | Frozen DistilBERT | Fine-Tuned DistilBERT |
|-----------|-------------|-------------|
| Accuracy | 0.8876 | 0.9440 |
| Precision | 0.3611 | 0.6498 |
| Recall | 0.5282 | 0.6540 |
| F1 Score | 0.4289 | 0.6519 |
| Macro F1 | 0.6833 | 0.8108 |
| PR-AUC | 0.4026 | 0.7050 |
| FPR | 0.0812 | 0.0306 |
| FNR | 0.4718 | 0.3460 |

### Observation

Fine-tuning DistilBERT significantly improved performance across all evaluation metrics compared with the frozen encoder approach.

---

# Phase 1 vs Phase 2

### Best Deep Learning Model
**LSTM with Attention**

### Best Transformer Model
**Fine-Tuned DistilBERT**

Key observations:

- LSTM with Attention achieved higher recall and PR-AUC.
- Fine-Tuned DistilBERT achieved higher precision.
- Fine-Tuned DistilBERT produced fewer false positives.

> **Note:** The test sets used in Phase 1 and Phase 2 were not identical, so this comparison should be treated as indicative rather than strictly controlled.

---

# Contextual Testing and Error Analysis

## Contextual Testing

Model behaviour was evaluated using manually designed examples involving:

- Negation
- Quoted statements
- Word reordering
- Long-distance word relationships

These tests were used to observe how predictions changed when context changed.

## Error Analysis

False positives and false negatives from the Fine-Tuned DistilBERT model were manually reviewed.

Examples included:

- Political criticism
- Sarcasm
- Quoted language
- Identity-related discussions
- Negation
- Long comments

This helped identify situations where contextual understanding remains challenging.

---
# Technologies Used

| Category | Tools |
|------------|--------|
| Programming Language | Python |
| Data Processing | Pandas, NumPy, PyArrow |
| Deep Learning | PyTorch |
| NLP | Hugging Face Transformers |
| Machine Learning | Scikit-Learn |
| Visualization | Matplotlib |
| Additional Libraries | Emoji, psutil, tqdm |

---

# Installation

## Clone the Repository

```bash
git clone https://github.com/shanmukaa/Toxic_Comment_Detection.git
cd Toxic_Comment_Detection
```

## Create a Virtual Environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Project

The repository contains two notebooks:

| Notebook | Description |
|------------|-------------|
| phase-1.ipynb | Deep learning workflow, evaluation, and contextual testing |
| phase2.ipynb | DistilBERT training, fine-tuning, evaluation, and error analysis |

Run the notebooks in sequence after preparing the dataset.

---

# Repository Structure

```text
Toxic_Comment_Detection/
│
├── phase-1.ipynb
├── phase2.ipynb
├── requirements.txt
└── README.md
```

---

# Trained Model Availability

The fine-tuned DistilBERT model is not included in this repository because the saved model directory is approximately 1.5 GB.

The model can be recreated by running the training pipeline provided in `phase2.ipynb`.

---

# Limitations

- Toxicity is context-dependent.
- Sarcasm and quotations remain challenging.
- Dataset imbalance may affect predictions.
- Contextual tests are qualitative rather than benchmark evaluations.
- Phase 1 and Phase 2 use different test sets.

These models are intended for research and experimentation. Human moderation should always be included in real-world content moderation systems.

---

# Acknowledgements

- Google Civil Comments Dataset
- Hugging Face DistilBERT
- PyTorch Documentation
- Hugging Face Transformers Documentation

---

## Repository

**GitHub:**  
https://github.com/shanmukaa/Toxic_Comment_Detection
