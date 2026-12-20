# Auto Selected Imputation: Rule-Based Automatic Missing Value Handling

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Domain-Machine%20Learning-orange)](https://scikit-learn.org/)
[![Scikit-learn](https://img.shields.io/badge/Library-Scikit--learn-green)](https://scikit-learn.org/stable/)
[![Data Preprocessing](https://img.shields.io/badge/Focus-Missing%20Value%20Imputation-purple)](https://scikit-learn.org/stable/modules/impute.html)
[![Dataset](https://img.shields.io/badge/Dataset-Titanic-yellow)](https://www.kaggle.com/c/titanic)

---

## Project Overview

Missing values are one of the most common challenges in real-world machine learning datasets. Choosing an inappropriate imputation strategy can change feature distributions, reduce useful information, and introduce unwanted patterns into the data.

Different features often require different approaches. For example, mean imputation may be suitable for some numerical features, median imputation is often more robust when outliers are present, and most-frequent imputation is commonly used for categorical features.

This project explores an **Auto Selected Imputation Framework** that uses feature characteristics and predefined statistical rules to select an appropriate missing-value imputation strategy.

Using the **Titanic Dataset (`Titanic-Dataset.csv`)**, the project focuses on three commonly used techniques:

- Mean Imputation
- Median Imputation
- Most Frequent (Mode) Imputation

The main objective is to understand how feature types, distribution characteristics, skewness, and missing-value patterns can guide the selection of an imputation strategy.

Rather than applying one method to every column, the workflow demonstrates a more structured approach to handling missing values in mixed-type datasets.

---

## What Is Automatic Imputation Selection?

Automatic Imputation Selection is a rule-based preprocessing approach in which an imputation strategy is selected according to the characteristics of each feature.

In a typical dataset, numerical and categorical features may have different statistical properties.

For example:

| Feature Characteristics | Possible Imputation Strategy |
|---|---|
| Numerical feature with relatively symmetric distribution | Mean |
| Numerical feature with strong skewness or outliers | Median |
| Categorical feature | Most Frequent |
| Feature with very high missingness | Further investigation or advanced imputation |

The selection process can reduce repetitive manual preprocessing work.

**Important:** These are practical guidelines, not universal statistical rules. The most suitable method depends on the dataset, missingness mechanism, prediction objective, and validation results.

---

## Why Automate Imputation Selection?

In a dataset containing multiple feature types, applying a single imputation strategy to every column may not be appropriate.

Consider a dataset containing:

- Age: Numerical
- Fare: Numerical
- Embarked: Categorical
- Sex: Categorical

The numerical and categorical features have different properties, so they may require different imputation techniques.

A rule-based selection process helps:

- Identify numerical and categorical features.
- Analyze missing-value percentages.
- Examine numerical distributions.
- Calculate statistical properties such as mean, median, and skewness.
- Consider the effect of outliers.
- Assign suitable imputation strategies using predefined rules.
- Organize preprocessing into a repeatable workflow.

The framework is intended to support preprocessing decisions, not replace statistical evaluation or domain knowledge.

---

## Statistical Decision Logic

The strategy selection process considers several feature characteristics.

### 1. Feature Data Type

The first step is to identify whether a feature is numerical or categorical.

| Feature Type | Typical Strategy |
|---|---|
| Numerical | Mean or Median |
| Categorical | Most Frequent |

Data types provide the initial direction for choosing an imputation method.

### 2. Distribution Shape

The distribution of a numerical feature can influence the choice between mean and median imputation.

- A relatively symmetric distribution may make mean imputation a reasonable starting point.
- A strongly skewed distribution may make median imputation more appropriate.

### 3. Outliers

The mean can be influenced by extreme observations, while the median is generally more robust to outliers.

For this reason, median imputation is often considered when numerical features contain extreme values.

### 4. Skewness

Skewness measures the asymmetry of a numerical distribution.

A large positive or negative skewness value may indicate that the feature is not symmetrically distributed.

Skewness can therefore be used as one input to a rule-based imputation decision.

### 5. Missing Value Percentage

The percentage of missing values helps identify how much information is unavailable in a feature.

Features with substantial missingness may require additional investigation before applying a simple statistical strategy.

---

## Automated Imputation Architecture

The general workflow can be represented as follows:

```text
                 Titanic Dataset
                        |
                        v
                Dataset Exploration
                        |
                        v
              Missing Value Detection
                        |
                        v
             Feature Type Identification
                        |
                        v
              Statistical Assessment
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
       Numerical     Numerical     Categorical
       Symmetric      Skewed
          |             |             |
          v             v             v
        Mean          Median       Most Frequent
      Imputation    Imputation     Imputation
          |             |             |
          +-------------+-------------+
                        |
                        v
              Imputed Feature Matrix
                        |
                        v
              Distribution Validation
```

This architecture illustrates the general decision-making approach. The exact decision thresholds should be defined and validated according to the dataset.

---

## Implementation Workflow

### Step 1: Dataset Loading

Load the Titanic dataset and inspect its structure.

```python
import pandas as pd
import numpy as np

df = pd.read_csv("Titanic-Dataset.csv")

print(df.head())
print(df.info())
```

This provides an initial understanding of the available features and their data types.

### Step 2: Missing Value Analysis

Identify missing observations in each column.

```python
missing_values = df.isnull().sum()

print(missing_values)
```

Calculate the percentage of missing values:

```python
missing_percentage = (
    df.isnull().mean() * 100
).sort_values(ascending=False)

print(missing_percentage)
```

This helps identify which features require missing-value treatment.

### Step 3: Feature Type Identification

Separate numerical and categorical features.

```python
numerical_features = df.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = df.select_dtypes(
    include=["object", "category"]
).columns

print("Numerical Features:", numerical_features)
print("Categorical Features:", categorical_features)
```

Feature identification is an important step because numerical and categorical variables generally require different imputation strategies.

### Step 4: Statistical Assessment

For numerical features, examine important statistical properties.

```python
print(df[numerical_features].describe())
```

Calculate skewness:

```python
print(df[numerical_features].skew())
```

For categorical features, examine category frequencies:

```python
for column in categorical_features:
    print(f"\nFeature: {column}")
    print(df[column].value_counts(dropna=False))
```

These statistics help understand the characteristics of the features before selecting an imputation strategy.

### Step 5: Imputation Strategy Selection

The project considers the following approaches.

**Mean Imputation**

Used as a possible strategy for numerical features with relatively symmetric distributions.

```python
from sklearn.impute import SimpleImputer

mean_imputer = SimpleImputer(
    strategy="mean"
)
```

**Median Imputation**

Used as a possible strategy for numerical features where skewness or outliers make the median a more robust choice.

```python
median_imputer = SimpleImputer(
    strategy="median"
)
```

**Most Frequent Imputation**

Used for categorical features by replacing missing values with the most frequently occurring category.

```python
mode_imputer = SimpleImputer(
    strategy="most_frequent"
)
```

### Step 6: Distribution Validation

After imputation, compare the original and imputed feature distributions.

Useful validation techniques include:

- Histograms
- Density plots
- Mean and median comparisons
- Standard deviation comparisons
- Skewness comparisons
- Category frequency analysis

Example:

```python
import matplotlib.pyplot as plt
import seaborn as sns

sns.histplot(
    df["Age"],
    kde=True
)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.show()
```

Visual comparisons can help identify changes in feature distributions after imputation.

---

## Comparison of Imputation Strategies

| Strategy | Data Type | Advantages | Limitations |
|---|---|---|---|
| Mean | Numerical | Simple and computationally efficient | Sensitive to outliers |
| Median | Numerical | More robust to outliers | Can change distribution and reduce variability |
| Most Frequent | Numerical or Categorical | Simple and applicable to categorical features | Can increase the frequency of an existing value |

The most-frequent strategy can technically be applied to numerical as well as categorical data, although it is commonly used for categorical features.

No single strategy is guaranteed to be best for every dataset.

---

## Understanding Missingness Mechanisms

Missing values can occur for different reasons.

### MCAR — Missing Completely at Random

Missingness is independent of both observed and unobserved data.

### MAR — Missing at Random

Missingness depends on other observed variables.

### MNAR — Missing Not at Random

Missingness depends on the missing value itself or other unobserved information.

Understanding these mechanisms is important because simple mean, median, and mode imputation do not automatically remove bias caused by the missing-data process.

A rule-based imputation framework should therefore be treated as a preprocessing approach rather than a complete solution to every missing-data problem.

---

## Benefits of Rule-Based Automatic Imputation

- Reduces repetitive manual preprocessing.
- Supports different strategies for different feature types.
- Uses statistical properties to guide decisions.
- Makes preprocessing workflows more structured.
- Helps organize mixed-type dataset preparation.
- Provides a foundation for building reusable preprocessing pipelines.

---

## Limitations and Considerations

### 1. Rule-Based Selection

The framework depends on predefined statistical rules. Different datasets may require different thresholds and decision criteria.

### 2. No Guaranteed Optimal Strategy

Selecting a strategy based on skewness or data type does not guarantee that it will produce the best predictive performance.

### 3. High Missingness

Features with a large percentage of missing values may require further investigation, domain knowledge, or more advanced techniques.

### 4. Distribution Changes

Mean, median, and mode imputation can change the original distribution and reduce variability.

### 5. Missingness Mechanisms

Simple imputation does not automatically account for MCAR, MAR, or MNAR mechanisms.

### 6. Data Leakage

In predictive modelling, imputation statistics must be learned from training data only. Fitting an imputer on the complete dataset before splitting can introduce information leakage.

---

## Pipeline Integration

Scikit-learn provides tools for building reusable preprocessing workflows.

For example, numerical and categorical features can be handled separately using `ColumnTransformer`.

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="most_frequent"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])
```

This example demonstrates how separate imputation strategies can be integrated into a machine learning preprocessing pipeline.

The numerical strategy shown here is an example; a rule-based framework can be used to select a different strategy according to feature characteristics.

---

## Tech Stack and Dependencies

| Category | Technologies |
|---|---|
| Programming Language | Python 3.9+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Imputation | SimpleImputer |
| Visualization | Matplotlib, Seaborn |
| Development Environment | Jupyter Notebook / Python |

### Installation

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## Repository Structure

The following is an illustrative structure. Update the filenames if the actual repository uses different names.

```text
Auto_selected_imputation/
│
├── Auto_selected_imputation.py
├── Titanic-Dataset.csv
├── README.md
└── requirements.txt
```

---

## Key Learning Outcomes

After completing this project, you will understand:

- Why missing-value imputation is important in machine learning.
- The difference between mean, median, and mode imputation.
- How numerical and categorical features can require different strategies.
- How skewness and outliers influence imputation decisions.
- How to calculate missing-value percentages.
- How to analyze feature distributions before and after imputation.
- How rule-based logic can support preprocessing decisions.
- The limitations of simple imputation techniques.
- How to use Scikit-learn's `SimpleImputer`.
- How to integrate imputation into reusable ML pipelines.

---

## Conclusion

Auto Selected Imputation provides a structured way to approach missing-value handling in machine learning datasets.

Instead of applying the same strategy to every feature, it uses feature types and statistical characteristics to guide the selection of mean, median, or most-frequent imputation.

Using the Titanic Dataset, this project explores missing-value profiling, distribution analysis, statistical decision-making, and Scikit-learn imputation techniques.

The key takeaway is that imputation should be selected according to the characteristics of the data rather than applied as a one-size-fits-all preprocessing step.

---

## Future Improvements

- Integrate KNN Imputation.
- Explore Iterative Imputation.
- Investigate MICE-based approaches.
- Add missingness pattern analysis.
- Experiment with different skewness thresholds.
- Compare multiple imputation strategies using cross-validation.
- Evaluate downstream model performance after imputation.
- Integrate advanced preprocessing with `ColumnTransformer`.
- Develop a reusable automated preprocessing framework.

---

**If you find this project useful, consider giving the repository a star!**
