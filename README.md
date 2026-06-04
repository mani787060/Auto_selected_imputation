# Auto Selected Imputation: Intelligent Missing Value Recovery Using Statistical Strategy Selection

[![Machine Learning](https://img.shields.io/badge/Domain-Data%20Preprocessing-blue)](https://scikit-learn.org/)
[![Preprocessing](https://img.shields.io/badge/Technique-Automated%20Imputation-orange)](https://scikit-learn.org/stable/modules/impute.html)
[![Dataset](https://img.shields.io/badge/Dataset-Titanic%20Dataset-green)](./Titanic-Dataset.csv)

---

# 🏗️ Project Overview

Missing values are one of the most common challenges encountered during data preprocessing. Selecting an inappropriate imputation strategy can distort feature distributions, introduce bias, and negatively affect model performance.

This project demonstrates an **Automatic Imputation Selection Framework** that evaluates feature characteristics and chooses the most suitable imputation strategy based on data type and statistical properties.

Using the **Titanic Dataset**, this notebook compares multiple imputation techniques including:

* Mean Imputation
* Median Imputation
* Most Frequent (Mode) Imputation

The objective is to identify which strategy best preserves the original data distribution while minimizing information loss.

---

# 🛠️ Advanced Engineering Mechanics

## 1. Why Automatic Imputation?

In real-world datasets, different features require different imputation strategies.

Examples:

| Feature Type                        | Recommended Strategy |
| ----------------------------------- | -------------------- |
| Normally Distributed Numerical Data | Mean                 |
| Skewed Numerical Data               | Median               |
| Categorical Data                    | Most Frequent        |
| High Missingness Features           | Special Treatment    |

Instead of manually selecting a strategy for every feature, this notebook demonstrates how the selection process can be automated.

---

## 2. Statistical Decision Logic

The workflow evaluates:

* Feature Data Type
* Missing Value Percentage
* Distribution Shape
* Presence of Outliers
* Skewness

Based on these characteristics, the most appropriate imputation strategy is selected automatically.

---

## 3. Automated Imputation Architecture

```text
                 ┌─────────────────────────────┐
                 │     Titanic Dataset         │
                 └──────────────┬──────────────┘
                                │
                                ▼

                 ┌─────────────────────────────┐
                 │ Missing Value Detection     │
                 └──────────────┬──────────────┘
                                │
                                ▼

                 ┌─────────────────────────────┐
                 │ Feature Type Identification │
                 └──────────────┬──────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        │                       │                       │
        ▼                       ▼                       ▼

 Numerical Feature      Skewed Numerical      Categorical Feature
        │                       │                       │
        ▼                       ▼                       ▼

 Mean Imputation      Median Imputation     Mode Imputation

        └───────────────────────┬───────────────────────┘
                                ▼

                 ┌─────────────────────────────┐
                 │  Optimally Imputed Dataset  │
                 └─────────────────────────────┘
```

---

# 🔬 Implementation Workflow

## Step 1: Dataset Loading

* Import Titanic Dataset
* Explore missing values
* Inspect feature types

---

## Step 2: Missing Value Analysis

Evaluate:

* Null counts
* Missing percentages
* Data distributions

---

## Step 3: Distribution Assessment

For numerical variables:

* Mean
* Median
* Standard Deviation
* Skewness

For categorical variables:

* Category Frequencies
* Most Frequent Values

---

## Step 4: Strategy Selection

Apply decision rules:

### Numerical + Symmetric Distribution

```python
SimpleImputer(strategy='mean')
```

### Numerical + Skewed Distribution

```python
SimpleImputer(strategy='median')
```

### Categorical Features

```python
SimpleImputer(strategy='most_frequent')
```

---

## Step 5: Distribution Validation

Compare:

* Before Imputation
* After Imputation

Using:

* Histograms
* Density Plots
* Summary Statistics

---

# 📊 Imputation Strategy Comparison

| Strategy      | Best For                 | Advantages          | Limitations                 |
| ------------- | ------------------------ | ------------------- | --------------------------- |
| Mean          | Symmetric Numerical Data | Simple & Fast       | Sensitive to Outliers       |
| Median        | Skewed Numerical Data    | Robust to Outliers  | Ignores Distribution Tails  |
| Most Frequent | Categorical Data         | Easy Interpretation | Can Introduce Category Bias |

---

# 🚀 Benefits of Automatic Imputation

* Reduces manual preprocessing effort
* Improves workflow scalability
* Preserves feature distributions
* Minimizes preprocessing errors
* Supports production ML pipelines
* Handles mixed-type datasets efficiently

---

# ⚠️ Limitations

### Rule-Based Selection

The system relies on predefined statistical rules and may not always select the globally optimal strategy.

### High Missingness Features

Features with excessive missing values may still require advanced techniques such as:

* KNN Imputation
* Iterative Imputation
* Model-Based Imputation

### Distribution Sensitivity

Incorrect skewness thresholds may affect strategy selection.

---

# 💻 Tech Stack & Dependencies

## Programming Language

* Python 3.9+

## Data Processing

* Pandas
* NumPy

## Machine Learning

* Scikit-Learn
* SimpleImputer

## Visualization

* Matplotlib
* Seaborn

## Development Environment

* Jupyter Notebook

---

# 📚 Libraries Used

```python
import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer

import matplotlib.pyplot as plt
import seaborn as sns
```

---

# 🎯 Key Learning Outcomes

After completing this notebook, you will understand:

* Different types of missing data
* Mean, Median, and Mode Imputation
* When to use each strategy
* How feature distributions affect imputation choices
* Automating preprocessing workflows
* Building scalable data cleaning pipelines

---

# 🏁 Conclusion

Automatic Imputation Selection provides a practical approach for handling missing values by dynamically choosing the most appropriate strategy based on feature characteristics.

By combining statistical analysis with automated decision-making, this workflow reduces manual intervention while maintaining data quality and preserving feature distributions.

This notebook serves as a strong foundation for building robust machine learning preprocessing pipelines capable of handling real-world missing data challenges.

---

# 🚀 Future Improvements

* KNN Imputation Integration
* Iterative Imputation
* MICE-Based Imputation
* Missingness Pattern Detection
* Automated Feature Engineering
* Pipeline Integration with ColumnTransformer
* Hyperparameter Optimization for Imputation Selection
* End-to-End Production Data Cleaning Framework
