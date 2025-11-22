# 🏦 Customer Churn Prediction: A Random Forest Approach

## 🎯 Project Objective

The core objective of this project is to develop and evaluate a machine learning model capable of **predicting customer attrition (churn)** within a banking institution. By accurately identifying customers likely to **Exit**, the bank can proactively intervene with retention campaigns, thereby safeguarding its revenue base and customer lifetime value.

***

## ⚙️ Data & Methodology

### Data Overview (Inferred from standard bank data)

The dataset used in this analysis comprises typical bank customer information, including:
* **Demographics:** `Geography`, `Gender`.
* **Financial Profile:** `Balance`, `EstimatedSalary`, `CreditScore`.
* **Customer History:** `Tenure` (how long they've been a customer), `NumOfProducts`, `HasCrCard`, `IsActiveMember`.
* **Target Variable:** `Exited` (1 if the customer churned, 0 otherwise).

### Preprocessing & Splitting

1.  **Feature and Target Definition:** The `Exited` column was designated as the target variable (`y`). All other relevant columns formed the feature matrix (`X`).
2.  **Train-Test Split:** The dataset was partitioned into training (80%) and testing (20%) sets to ensure the model's performance is evaluated on unseen data.
    * **Training Samples:** 8,000
    * **Testing Samples:** 2,000
    * *Note:* A `random_state=42` was applied for reproducibility.

### Model Selection

A **RandomForestClassifier** was selected for its robustness, ability to handle complex feature interactions, and its inherent resistance to overfitting compared to single decision trees. The model was trained using the default parameters to establish a strong baseline performance.

***

## 📊 Detailed Results and Business Analysis

The trained model was evaluated on the 2,000-sample test set.

### Performance Metrics

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **Accuracy** | **0.8650 (86.5%)** | The overall percentage of correct predictions (both churners and non-churners). |
| **Precision** | **0.7490 (74.9%)** | **Of all customers predicted to churn, 74.9% actually did.** (Few False Alarms). |
| **Recall** | **0.4707 (47.1%)** | **Of all customers who actually churned, the model only caught 47.1%.** (Many Missed Churners). |

### Key Business Implication (Precision vs. Recall)

The current result indicates a significant trade-off between Precision and Recall:

* **High Precision is Good:** When the bank flags a customer as a churn risk, it is likely correct. This means **minimal waste** on retention efforts (e.g., targeted discounts or calls) for customers who would have stayed anyway (low False Positives).
* **Low Recall is Critical:** The model **misses more than half (52.9%)** of the customers who are going to leave. From a business perspective, this is a major failure because these missed customers represent **lost revenue**. For a churn prediction model, **Recall is often the most important metric**, as the cost of losing a customer is typically higher than the cost of a few unnecessary retention campaigns.

***

## 🚀 Conclusion & Future Work

The **RandomForestClassifier** serves as a strong baseline, but its low recall necessitates immediate action to make it an effective tool for customer retention.

### Recommendations for Improvement

1.  **Address Class Imbalance:** Customer churn is typically a rare event. The imbalance likely biases the model against the minority (churn) class.
    * **Techniques to explore:** **SMOTE** (Synthetic Minority Over-sampling Technique) or adjusting the `class_weight` parameter within the `RandomForestClassifier`.
2.  **Hyperparameter Optimization:** Conduct a systematic search (e.g., using `GridSearchCV` or `RandomizedSearchCV`) to tune the `RandomForestClassifier`'s parameters (e.g., `n_estimators`, `max_depth`, `min_samples_leaf`).
3.  **Explore Other Algorithms:** Test other high-performance models known for handling imbalance, such as **XGBoost** or **LightGBM**, and compare their performance curves (e.g., Precision-Recall Curve).
4.  **Feature Importance:** Analyze the model's feature importance to gain actionable insights into *why* customers are churning (e.g., is it high `Balance` or low `CreditScore`?).

***

## 💻 Installation and Setup

To run the Jupyter Notebook (`Task 3.ipynb`) and replicate the analysis, follow these steps.

### Prerequisites

* **Python 3.x**
* A package manager (pip is standard)

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <your-repository-name>
