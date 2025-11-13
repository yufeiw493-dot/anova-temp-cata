# Factorial ANOVA demo for biomedical experiment design

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/11D70t3PRELD-n0X6ehFyJV5fMtSOYesL?usp=sharing)

This small project simulates a simple **drug yield experiment** and uses
ANOVA to analyze it. The goal is to practice how to connect
**experiment design + statistics + code**, which is important for
data-driven work in **Biomedical Engineering (BME)** and **AI / ML**.

## What this code does

- **One-way ANOVA**  
  - Factor: `temp` (5 temperature levels)  
  - Response: `chanchu` (yield / output)  
  - Checks whether different temperatures have a significant effect.

- **Two-way ANOVA**  
  - Factors:
    - `temp` (temperature)
    - `cuihuaji` (catalyst level: low / high)
  - Response: `chanchu`
  - Decomposes total variance into:
    - main effect of temperature
    - main effect of cuihuaji
    - interaction (`jiaohu`) between temp and cuihuaji
    - residual error

The script prints ANOVA tables and the sum of squares (SST, SSA, SSB, SSAB, SSE),
so it’s easy to see how the variance is split in the one-way vs two-way model.

## Why this is relevant to BME + AI

In real biomedical / pharmaceutical experiments, multiple factors
(temperature, dose, time, formulation, etc.) often affect the outcome.
Before building AI/ML models, we need to understand:

- which factors have strong effects,
- whether there is **interaction** between factors,
- how much variation is just noise.

Factorial ANOVA is a basic but very useful tool for this, and the same logic
can be applied when studying how multiple **hyperparameters** influence the
performance of an AI model.

## How to run

### Option 1: Colab (recommended)

Click the badge at the top.

### Option 2: Local Python

```bash
pip install numpy pandas statsmodels
python anova_temp_cuihuaji.py
