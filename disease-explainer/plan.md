Here's the complete end-to-end plan. I'll break it into phases first, then visualize the full pipeline.

---

## Phase 0 — Environment & Dataset Setup (Colab T4)

**Step 0.1 — Colab configuration**
Enable T4 GPU from Runtime → Change runtime type. Install all required libraries in one cell at the top: scikit-learn, xgboost, imbalanced-learn, shap, streamlit, pyngrok, matplotlib, seaborn, pandas, numpy, keras/tensorflow. Mount Google Drive for saving models persistently.

**Step 0.2 — Datasets (all Kaggle, all public)**
You'll use three datasets, one per disease. All three are downloadable directly into Colab via the Kaggle API (`kaggle datasets download`):

- Diabetes → "Pima Indians Diabetes Dataset" (kaggle.com/uciml/pima-indians-diabetes-database) — 768 rows, 8 features
- Heart Disease → "Heart Disease UCI" (kaggle.com/ronitf/heart-disease-uci) — 303 rows, 13 features
- Chronic Kidney Disease → "Chronic Kidney Disease Dataset" (kaggle.com/mansoordaku/ckdisease) — 400 rows, 24 features

Set up your Kaggle API key as a Colab secret (using `userdata.get`) so the download is one command and no manual file upload is needed.

---

## Phase 1 — Exploratory Data Analysis (Member 1's core work)

**Step 1.1 — Load all three datasets** into separate DataFrames. Print shape, dtypes, and `.info()` for each.

**Step 1.2 — Missing value analysis** — heatmap of nulls for each dataset (seaborn). CKD has significant missing data — document exact counts.

**Step 1.3 — Class distribution plots** — bar charts showing disease vs no-disease ratio. Diabetes and CKD are imbalanced; document this for the paper.

**Step 1.4 — Feature distribution** — histograms for all numerical features, split by class (positive vs negative). This visually shows which features separate the classes.

**Step 1.5 — Correlation heatmaps** — one per dataset. Identify top 5 correlated features with the target for each disease.

**Step 1.6 — Outlier detection** — boxplots for all numerical features. Flag medically impossible values (e.g., BMI = 0, glucose = 0 in Pima) — these are actually missing values coded as zero.

All EDA outputs should be saved as `.png` files — they go directly into the paper's figures.

---

## Phase 2 — Data Preprocessing (Member 1, continued)

**Step 2.1 — Handle zero-coded missing values** in Pima dataset (glucose, blood pressure, BMI, skin thickness, insulin — zeros are biologically impossible). Replace with NaN, then impute.

**Step 2.2 — Imputation strategy** — use `SimpleImputer(strategy='median')` for numerical columns, `SimpleImputer(strategy='most_frequent')` for categorical ones (CKD has categorical features like red blood cells, pus cell).

**Step 2.3 — Encode categoricals** in CKD — `LabelEncoder` or `OrdinalEncoder` for binary text columns (yes/no, normal/abnormal).

**Step 2.4 — Feature scaling** — `StandardScaler` on all numerical features. Fit on train, transform on train and test (no data leakage).

**Step 2.5 — Handle class imbalance** using SMOTE (`from imblearn.over_sampling import SMOTE`) — apply only on training data after the train-test split (80/20). This is a key technical decision to document in the paper.

**Step 2.6 — Train-test split** — stratified split to preserve class distribution. Set `random_state=42` across all experiments for reproducibility.

Save all three cleaned datasets as CSVs and the fitted scalers as `.pkl` files to Drive.

---

## Phase 3 — Baseline Model Training (Member 2's core work)

For each of the three diseases, train the following five models independently:

**Models to train:**
1. Logistic Regression
2. Support Vector Machine (RBF kernel)
3. Random Forest
4. XGBoost
5. Neural Network (Keras sequential — 3 layers: 64→32→1 with ReLU + sigmoid)

**Step 3.1 — Training loop** — write a reusable function `train_evaluate(model, X_train, X_test, y_train, y_test)` that returns accuracy, precision, recall, F1-score, and AUC-ROC for each model. This avoids repeating code 15 times.

**Step 3.2 — Results table** — build a pandas DataFrame comparing all 5 models × 3 diseases with all metrics. This is a key table in the paper.

**Step 3.3 — ROC curves** — plot all 5 models' ROC curves on one figure per disease (matplotlib). Save as `.png`.

**Step 3.4 — Confusion matrices** — heatmap for each model-disease combination for the best models.

**Step 3.5 — Hyperparameter tuning** using `GridSearchCV` with 5-fold cross-validation on the top 2 models per disease. Document the best parameters found — these go into the paper's methodology section.

Save all 15 trained models as `.pkl` files to Drive.

---

## Phase 4 — Ensemble Model (Member 3's core work)

**Step 4.1 — Select top 3 models per disease** based on Phase 3 results (typically XGBoost, Random Forest, and either SVM or the Neural Network).

**Step 4.2 — Soft Voting Ensemble** using sklearn's `VotingClassifier` with `voting='soft'` — this averages the predicted probabilities rather than doing a hard majority vote. This is a meaningful technical contribution over the base papers.

**Step 4.3 — Ensemble evaluation** — compare ensemble metrics against the best individual model for each disease. The ensemble should outperform individual models on AUC-ROC. This forms the core "results improved" narrative for the paper.

**Step 4.4 — Statistical significance** — run 5-fold cross-validation on both the best individual model and the ensemble. Report mean ± standard deviation of accuracy. This makes results scientifically rigorous.

**Step 4.5 — Final performance table** — one master comparison table: Individual best vs Ensemble, across all 3 diseases, all 5 metrics. This is the paper's Table 2.

Save the three ensemble models to Drive.

---

## Phase 5 — Explainability with SHAP (Member 3, continued — the novelty layer)

This is what separates your paper from the three base papers. None of them do multi-disease + SHAP together.

**Step 5.1 — SHAP explainer setup** — use `shap.TreeExplainer` for XGBoost/Random Forest (fast on T4), `shap.KernelExplainer` for the neural network (slower, sample 100 instances).

**Step 5.2 — Global SHAP analysis** — `shap.summary_plot()` for each disease showing which features matter most overall. Output: 3 summary plots → directly into the paper.

**Step 5.3 — Feature importance ranking** — extract mean absolute SHAP values per feature per disease. Compare with traditional feature importance (Random Forest gini) — they often differ, and that difference is worth discussing in the paper.

**Step 5.4 — Local SHAP analysis** — `shap.waterfall_plot()` for 2-3 specific patient examples. Show why a particular patient was predicted high-risk. This is your most visually compelling paper figure.

**Step 5.5 — SHAP interaction values** — `shap.dependence_plot()` for the top 2 features per disease. Shows how feature A's effect changes based on feature B's value (e.g., glucose effect changes based on BMI in diabetes).

Save all SHAP plots as `.png` files.

---

## Phase 6 — Web Application with Streamlit (Member 4's core work)

**Step 6.1 — App structure** — single `app.py` file with a sidebar for disease selection and a main panel for inputs + results.

**Step 6.2 — Input forms** — dynamic form per disease. Diabetes has 8 inputs, Heart has 13, CKD has 24. Use `st.slider()` with medically reasonable ranges, `st.selectbox()` for categoricals. Add tooltips explaining each feature (e.g., "Glucose: plasma glucose concentration after 2hr oral glucose tolerance test").

**Step 6.3 — Prediction display** — show risk probability as a gauge/progress bar, a clear HIGH/LOW/MEDIUM risk label with color coding, and a confidence percentage.

**Step 6.4 — SHAP visualization in app** — for every prediction, generate a SHAP waterfall plot in real-time showing the top 5 factors driving that specific prediction. This is the "explainable AI" part visible in the demo.

**Step 6.5 — Multi-disease simultaneous prediction** — a "Predict All Diseases" button that runs all three models and shows a summary dashboard comparing risk across all three diseases side by side.

**Step 6.6 — Colab deployment** — use pyngrok to expose the Streamlit app on a public URL from inside Colab. This gives you a live demo link for the viva.

---

## Phase 7 — Results Compilation & Paper Support

**Step 7.1 — Aggregate all metrics** into clean LaTeX-ready tables (pandas `.to_latex()` method).

**Step 7.2 — Final figures list** for the paper: EDA correlation heatmaps (×3), ROC curves (×3), confusion matrices (best model ×3), SHAP summary plots (×3), SHAP waterfall examples (×3), ensemble vs individual comparison bar chart (×1). Total: 16 production-ready figures.

**Step 7.3 — Ablation study** — systematically remove SMOTE, then remove ensemble, then remove SHAP-informed feature selection — show how each component contributes to the final accuracy. This is a standard technique to justify every design decision in the paper.

---

Here's the full pipeline visualized:---

![alt text](image.png)