# E-Commerce Fraud Detection: Maximizing Profit with XGBoost

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Library](https://img.shields.io/badge/Library-Scikit--Learn%20%7C%20XGBoost-orange)
![Status](https://img.shields.io/badge/Status-Complete-success)

## Table of Contents
1. [Executive Summary](#-executive-summary)
2. [Business Problem](#-business-problem)
3. [Data Overview & Strategy](#-data-overview--strategy)
4. [Exploratory Data Analysis (EDA)](#-exploratory-data-analysis-eda)
5. [Feature Engineering & Preprocessing](#-feature-engineering--preprocessing)
6. [Modeling & Evaluation](#-modeling--evaluation)
7. [Business Impact Analysis](#-business-impact-analysis)
8. [Installation & Usage](#-installation--usage)

---

## Executive Summary
In the high-volume world of e-commerce, fraud detection is a balancing act between stopping criminals and allowing legitimate customers to shop without friction.

This project built an end-to-end machine learning pipeline to detect fraudulent transactions in a highly imbalanced dataset (2.21% fraud rate). Unlike traditional approaches that prioritize Accuracy, this project prioritized **Financial Impact Optimization**.

**Key Results:**
* **Net Savings:** ~$643,310 (on test data).
* **ROI:** 64.8% reduction in financial losses compared to a baseline "do nothing" strategy.
* **User Experience:** Achieved an ultra-low **Insult Rate of 0.28%** (blocking fewer than 3 in 1,000 legitimate users).

![Financial Impact](images/money_slide.png)

*(Figure 1: Financial Impact Analysis. The Hybrid System significantly reduces the losses compared to the baseline.)*

---

## Business Problem
**The Context:**
An e-commerce platform processes thousands of transactions daily. Fraudulent chargebacks cost the company money (lost goods + fees), but falsely blocking legitimate customers ("False Positives") damages brand reputation and lifetime value.

**The Constraints:**
* **Imbalance:** Fraud is rare (~2%), making standard model accuracy a useless metric.
* **Cost Asymmetry:** Missing a fraudster costs ~$500 (Chargeback), while annoying a customer costs ~$50 (Insult Cost).
* **Operational Limits:** Manual review is accurate but expensive ($10/case) and slow.

**The Goal:**
Build a **Hybrid Fraud System** that automates the easy decisions (Safe vs. Obvious Fraud) and only sends the "Gray Area" to human analysts, minimizing total cost.

---

## Data Overview & Strategy

**Dataset:**
The dataset contains transaction-level data including amounts, timestamps, locations, and device info.
* **Rows:** ~300,000 transactions
* **Columns:** 16 features (Numerical & Categorical)
* **Target:** `is_fraud` (Binary: 0=Legit, 1=Fraud)

**Data Strategy:**
1.  **Strict Separation:** We removed identifiers (`transaction_id`, `user_id`) to ensure the model learns *patterns*, not identities.
2.  **Imbalance Handling:** We utilized **SMOTE (Synthetic Minority Over-sampling Technique)**.
    * *Critical Detail:* SMOTE was applied **inside** the Cross-Validation pipeline. This prevents "Data Leakage" where synthetic examples of the validation set bleed into training, which would artificially inflate scores.

---

## Exploratory Data Analysis (EDA)
We moved beyond basic charts to test specific behavioral hypotheses.

### 1. The "Midnight" Hypothesis
* **Hypothesis:** Fraud happens randomly throughout the night.
* **Finding:** False. Fraud has a distinct "Risk Window" peaking between **11 PM and 2 AM**. Surprisingly, activity dips at exactly midnight, suggesting automated scripts or specific human behavioral patterns.
* **Action:** Engineered an `is_high_risk_hour` binary feature.

![Midnight Fraud](images/midnight_fraud.png)

### 2. Location Mismatch
* **Finding:** When the user's IP Country differed from the Bank's Country (`bin_country`), the fraud rate spiked from ~2% to **11.3%**.
* **Action:** Created a `location_mismatch` feature, which became a top predictor.

### 3. The "Web vs. App" Gap
* **Finding:** Web transactions carried a **3.56%** fraud risk, while App transactions were only **0.80%**.
* **Insight:** Web traffic is **4.4x riskier** than App traffic, likely due to the ease of scripting attacks on web browsers compared to mobile SDKs.

---

## Feature Engineering & Preprocessing
To improve model performance, raw data was transformed into behavioral indicators:

| Feature Category | Engineered Features | Purpose |
| :--- | :--- | :--- |
| **Behavioral** | `amount_vs_avg` | Detects spending spikes (Current Amount / User's Avg). |
| **Geospatial** | `location_mismatch` | Flags IP/Billing address discrepancies. |
| **Temporal** | `is_high_risk_hour`, `time_since_last_tx` | Captures velocity and risky time windows. |
| **Mathematical** | `log_amount` | Normalizes the skewed distribution of transaction amounts. |

---

## Modeling & Evaluation
We compared three models using **Stratified K-Fold Cross Validation** (k=3) to ensure stability.

### 1. Model Selection
* **Logistic Regression:** High Recall but terrible Precision. It flagged too many safe users.
* **Random Forest:** Strong performance, but prone to overfitting on the minority class.
* **XGBoost (Champion):** Achieved the best balance of Precision and Recall.

![Model Performance](images/model_comparison.png)

### 2. Hyperparameter Tuning
We optimized XGBoost using `GridSearchCV`.
* **Key Parameters:** `scale_pos_weight=1` (Relied on SMOTE for balance), `max_depth=6`, `learning_rate=0.1`.
* **Best F1 Score:** 0.63 (High for this level of imbalance).

### 3. Interpretability
Using Feature Importance, we validated that the model is learning logical patterns rather than noise.
* **Top Predictor:** `channel_web` (Payment Interface).
* **Secondary:** `day_of_week` and `amount_vs_avg`.

![Feature Importance](images/feature_importance.png)

---

## Business Impact Analysis
A raw model prediction (0 or 1) is not enough. We implemented a **Threshold Optimization** strategy using the Precision-Recall Curve.

**The Optimization:**
* Default Threshold: 0.50
* **Optimized Threshold: 0.64**
* *Why?* By raising the threshold, we increased Precision to 81%, ensuring that when we auto-block a user, we are almost certain they are a fraudster.

**The Hybrid System Simulation:**
We categorized transactions into three buckets:

1.  **Safe Zone (< 0.20):** Auto-Approve. Zero friction.
2.  **Review Zone (0.20 - 0.64):** Sent to human review ($10 cost).
3.  **Danger Zone (> 0.64):** Auto-Block.

**Final Financial Scorecard:**
| Metric | Value |
| :--- | :--- |
| **Baseline Loss (Do Nothing)** | $992,000 |
| **Model Projected Loss** | $348,690 |
| **Net Savings** | **$643,310** |
| **Insult Rate** | 0.28% |

---

## Installation & Usage

### Prerequisites
* Python 3.8+
* Pip (Python Package Installer)

### Steps
1.  **Clone the Repository**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/ecommerce-fraud-detection.git](https://github.com/YOUR_USERNAME/ecommerce-fraud-detection.git)
    cd ecommerce-fraud-detection
    ```

2.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Analysis**
    Open `notebooks/fraud_detection_analysis.ipynb` in Jupyter Notebook or VS Code to reproduce the training and evaluation pipeline.

---

### Author
* **Name:** Pham Thanh Dat
* **Contact:** datpham17102005@gmail.com
