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
