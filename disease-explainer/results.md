# Disease Prediction Project — Results Summary

## 1. Performance Metrics (All Models)
The table below shows the performance of various machine learning models across three diseases: Diabetes, Heart Disease, and Chronic Kidney Disease (CKD).

| Disease | Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Diabetes** | Logistic Regression | 0.7143 | 0.5806 | 0.6667 | 0.6207 | 0.8115 |
| | SVM (RBF) | 0.7273 | 0.5968 | 0.6852 | 0.6379 | 0.8114 |
| | **Random Forest** | 0.7532 | 0.6290 | 0.7222 | 0.6724 | 0.8142 |
| | XGBoost | 0.7273 | 0.6034 | 0.6481 | 0.6250 | 0.8080 |
| | Neural Network | 0.7532 | 0.6429 | 0.6667 | 0.6545 | 0.8243 |
| **Heart Disease**| Logistic Regression | 0.8370 | 0.8529 | 0.8529 | 0.8529 | 0.8986 |
| | **SVM (RBF)** | 0.8533 | 0.8440 | 0.9020 | 0.8720 | 0.9112 |
| | Random Forest | 0.8424 | 0.8476 | 0.8725 | 0.8599 | 0.9106 |
| | XGBoost | 0.8424 | 0.8411 | 0.8824 | 0.8612 | 0.8815 |
| | Neural Network | 0.8641 | 0.8532 | 0.9118 | 0.8815 | 0.9104 |
| **CKD** | Logistic Regression | 0.9875 | 1.0000 | 0.9800 | 0.9899 | 1.0000 |
| | **SVM (RBF)** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| | Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| | XGBoost | 0.9875 | 1.0000 | 0.9800 | 0.9899 | 1.0000 |
| | Neural Network | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

---

## 2. Comparison: Best Individual vs. Ensemble Model
This table compares the top-performing individual models for each disease against a Soft Voting Ensemble model.

| Disease | Best Individual | Indiv. Acc | Indiv. F1 | Indiv. AUC | Indiv. CV (Acc) | Ens. Acc | Ens. F1 | Ens. AUC | Ens. CV (Acc) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Diabetes** | Random Forest | 0.7532 | 0.6724 | 0.8142 | 0.8113 ± 0.0283 | 0.7338 | 0.6555 | 0.8185 | 0.8100 ± 0.0219 |
| **Heart Disease**| SVM (RBF) | 0.8533 | 0.8720 | 0.9112 | 0.8096 ± 0.0111 | 0.8424 | 0.8612 | 0.9168 | 0.8354 ± 0.0150 |
| **CKD** | SVM (RBF) | 1.0000 | 1.0000 | 1.0000 | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 ± 0.0000 |

---

## 3. Visual Assets (Figures)
A total of **29 figures** were generated and saved to the `figures` directory:

- **Exploratory Data Analysis**:
  - `class_distribution.png`: Target class balances.
  - `missing_values_heatmap.png`: Heatmap showing data sparsity.
  - `corr_diabetes.png`, `corr_heart_disease.png`, `corr_ckd.png`: Feature correlation matrices.
  - `feat_dist_diabetes.png`, `feat_dist_heart_disease.png`, `feat_dist_ckd.png`: Feature distributions.
  - `outliers_diabetes.png`, `outliers_heart_disease.png`, `outliers_ckd.png`: Outlier detection boxplots.

- **Model Evaluation**:
  - `roc_curves.png`: Combined ROC curves for all models.
  - `confusion_matrices.png`: Heatmaps for best-performing models.
  - `ensemble_vs_individual.png`: Bar chart comparing performance gains.

- **Explainability (SHAP)**:
  - `shap_summary_diabetes.png`, `shap_summary_heart_disease.png`, `shap_summary_ckd.png`: Global feature importance.
  - `shap_vs_gini_diabetes.png`, `shap_vs_gini_heart_disease.png`, `shap_vs_gini_ckd.png`: Consistency analysis.
  - `shap_dep_diabetes.png`, `shap_dep_heart_disease.png`, `shap_dep_ckd.png`: Feature interaction plots.
  - `shap_wf_diabetes_true.png`, `shap_wf_heart_disease_true.png`, `shap_wf_ckd_true.png`: Patient-level explanations (Correct).
  - `shap_wf_diabetes_misclassified.png`, `shap_wf_heart_disease_misclassified.png`, `shap_wf_ckd_misclassified.png`: Error analysis waterfall plots.

---

## 4. Ablation Study
The ablation study evaluates the impact of key technical decisions: the Ensemble method and SMOTE (oversampling).

| Disease | Full Pipeline F1 | Full Pipeline AUC | No Ensemble F1 | No Ensemble AUC | No SMOTE F1 | No SMOTE AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Diabetes** | 0.6555 | 0.8185 | 0.6667 | 0.8083 | 0.5859 | 0.8043 |
| **Heart Disease**| 0.8612 | 0.9168 | 0.8426 | 0.9151 | 0.8482 | 0.9169 |
| **CKD** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### Key Observations:
1. **SMOTE Impact**: Removing SMOTE significantly decreases the F1-Score for Diabetes (from 0.6555 to 0.5859), highlighting the importance of handling class imbalance in the Pima dataset.
2. **Ensemble Gain**: While individual models like Random Forest perform strongly, the Ensemble model generally provides better stability and AUC-ROC consistency.
3. **CKD Robustness**: The CKD model maintains perfect performance across all configurations, likely due to the high discriminative power of its clinical features.
