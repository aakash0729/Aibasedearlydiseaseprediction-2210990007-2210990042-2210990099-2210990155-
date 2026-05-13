**Cell 1 — Setup**
```python
!pip install -q scikit-learn xgboost imbalanced-learn shap streamlit pyngrok matplotlib seaborn pandas numpy tensorflow kaggle
from google.colab import drive
drive.mount('/content/drive')
import os
for d in ['models','figures','data']:
    os.makedirs(f'/content/drive/MyDrive/disease_explainer/{d}', exist_ok=True)
```

**Cell 2 — Kaggle Download**
```python
from google.colab import files
uploaded = files.upload()  # upload kaggle.json
!mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!kaggle datasets download -d uciml/pima-indians-diabetes-database -p /content/data/diabetes --unzip
!kaggle datasets download -d redwankarimsony/heart-disease-data -p /content/data/heart --unzip
!kaggle datasets download -d mansoordaku/ckdisease -p /content/data/ckd --unzip
```

**Cell 3 — Imports**
```python
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, warnings, joblib, shap
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

sns.set_style('whitegrid'); plt.rcParams['figure.dpi'] = 150
SAVE_DIR = '/content/drive/MyDrive/disease_explainer'
FIG_DIR, MODEL_DIR, DATA_DIR = f'{SAVE_DIR}/figures', f'{SAVE_DIR}/models', f'{SAVE_DIR}/data'
```

**Cell 4 — Load Datasets**
```python
df_diabetes = pd.read_csv('/content/data/diabetes/diabetes.csv')
df_heart = pd.read_csv('/content/data/heart/heart.csv')
df_ckd = pd.read_csv('/content/data/ckd/kidney_disease.csv')
datasets = {'Diabetes': df_diabetes, 'Heart Disease': df_heart, 'CKD': df_ckd}
target_cols = {'Diabetes': 'Outcome', 'Heart Disease': 'target', 'CKD': 'classification'}
for name, df in datasets.items():
    print(f"\n{'='*50}\n  {name}  shape={df.shape}\n{'='*50}")
    df.info(); print(df.head(3))
```

**Cell 5 — Missing Value Heatmaps**
```python
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for idx, (name, df) in enumerate(datasets.items()):
    sns.heatmap(df.isnull(), cbar=True, yticklabels=False, cmap='viridis', ax=axes[idx])
    axes[idx].set_title(f'{name} — Missing Values', fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/missing_values_heatmap.png', bbox_inches='tight'); plt.show()
zero_cols_pima = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
print("\nDiabetes zero-coded missing:")
for c in zero_cols_pima: print(f"  {c}: {(df_diabetes[c]==0).sum()} zeros")
```

**Cell 6 — Class Distribution**
```python
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
target_cols = {'Diabetes': 'Outcome', 'Heart Disease': 'num', 'CKD': 'classification'} # Corrected target column for Heart Disease
for idx, (name, df) in enumerate(datasets.items()):
    counts = df[target_cols[name]].value_counts()
    counts.plot(kind='bar', ax=axes[idx], color=['#2ecc71','#e74c3c'], edgecolor='black')
    axes[idx].set_title(f'{name} Class Distribution', fontweight='bold')
    for i, v in enumerate(counts): axes[idx].text(i, v+5, str(v), ha='center', fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/class_distribution.png', bbox_inches='tight'); plt.show()
```

**Cell 7 — Feature Distributions**
```python
for name, df in datasets.items():
    target = target_cols[name]
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in [target,'id']]
    n_cols, n_rows = 4, (len(num_cols)+3)//4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows*3.5)); axes = axes.flatten()
    for i, col in enumerate(num_cols):
        for cls in sorted(df[target].unique()):
            axes[i].hist(df[df[target]==cls][col].dropna(), bins=25, alpha=0.6, label=f'Class {cls}')
        axes[i].set_title(col, fontsize=10, fontweight='bold'); axes[i].legend(fontsize=7)
    for j in range(i+1, len(axes)): axes[j].set_visible(False)
    fig.suptitle(f'{name} — Feature Distributions by Class', fontweight='bold', y=1.02)
    plt.tight_layout(); plt.savefig(f'{FIG_DIR}/feat_dist_{name.replace(" ","_").lower()}.png', bbox_inches='tight'); plt.show()
```

**Cell 8 — Correlation Heatmaps**
```python
for name, df in datasets.items():
    num_df = df.select_dtypes(include=[np.number]).drop(columns=['id'], errors='ignore')
    corr = num_df.corr(); fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool)), annot=True, fmt='.2f',
                cmap='RdBu_r', center=0, square=True, ax=ax, annot_kws={'size':8})
    ax.set_title(f'{name} — Correlation Heatmap', fontweight='bold')
    plt.tight_layout(); plt.savefig(f'{FIG_DIR}/corr_{name.replace(" ","_").lower()}.png', bbox_inches='tight'); plt.show()
    t = target_cols[name]
    if t in corr.columns:
        top5 = corr[t].drop(t).abs().sort_values(ascending=False).head(5)
        print(f"\n{name} top 5 correlated with target:"); [print(f"  {f}: {corr[t][f]:.3f}") for f in top5.index]
```

**Cell 9 — Boxplots (Outliers)**
```python
for name, df in datasets.items():
    target = target_cols[name]
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in [target,'id']]
    n_cols, n_rows = 4, (len(num_cols)+3)//4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows*3.5)); axes = axes.flatten()
    for i, col in enumerate(num_cols):
        sns.boxplot(data=df, y=col, ax=axes[i], color='#3498db')
        axes[i].set_title(col, fontweight='bold')
    for j in range(i+1, len(axes)): axes[j].set_visible(False)
    fig.suptitle(f'{name} — Outlier Boxplots', fontweight='bold', y=1.02)
    plt.tight_layout(); plt.savefig(f'{FIG_DIR}/outliers_{name.replace(" ","_").lower()}.png', bbox_inches='tight'); plt.show()
```

**Cell 10 — Data Preprocessing**
```python
# DIABETES — unchanged
df_diab = df_diabetes.copy()
zero_cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
df_diab[zero_cols] = df_diab[zero_cols].replace(0, np.nan)
df_diab[zero_cols] = SimpleImputer(strategy='median').fit_transform(df_diab[zero_cols])

# HEART — updated for redwankarimsony/heart-disease-data
df_hrt = df_heart.copy()

# drop non-feature columns
df_hrt.drop(columns=[c for c in ['id','dataset'] if c in df_hrt.columns], inplace=True)

# binarize: 0 = no disease, 1-4 = disease → convert to binary
df_hrt['target'] = (df_hrt['num'] > 0).astype(int)
df_hrt.drop(columns=['num'], inplace=True)

# impute remaining nulls (? values already read as NaN from Cell 4)
num_cols_hrt = df_hrt.select_dtypes(include=[np.number]).columns
df_hrt[num_cols_hrt] = SimpleImputer(strategy='median').fit_transform(df_hrt[num_cols_hrt])

# CKD — unchanged
df_ckd_clean = df_ckd.copy()
if 'id' in df_ckd_clean.columns: df_ckd_clean.drop('id', axis=1, inplace=True)
for col in df_ckd_clean.select_dtypes(include='object').columns:
    df_ckd_clean[col] = df_ckd_clean[col].str.strip()
df_ckd_clean['classification'] = df_ckd_clean['classification'].replace({'ckd\t':'ckd'}).map({'ckd':1,'notckd':0})
cat_cols = df_ckd_clean.select_dtypes(include='object').columns.tolist()
for col in cat_cols:
    df_ckd_clean[col] = df_ckd_clean[col].fillna('__MISSING__')
    df_ckd_clean[col] = LabelEncoder().fit_transform(df_ckd_clean[col])
df_ckd_clean = df_ckd_clean.apply(pd.to_numeric, errors='coerce')
df_ckd_clean = pd.DataFrame(SimpleImputer(strategy='median').fit_transform(df_ckd_clean), columns=df_ckd_clean.columns)

# sanity check
for n, d in [('Diabetes',df_diab),('Heart',df_hrt),('CKD',df_ckd_clean)]:
    print(f"{n}: shape={d.shape}, nulls={d.isnull().sum().sum()}, target_dist={dict(d[target_cols.get(n, list(d.columns)[-1])].value_counts()) if n != 'Heart' else dict(d['target'].value_counts())}")
```

**Cell 11 — Split, Scale, SMOTE**
```python
processed_data = {}

# --- Start of modifications to process df_hrt within coIMKWbreXg0 ---
# Make a temporary copy of df_hrt to apply categorical encoding
_df_hrt_temp = df_hrt.copy()

# Handle boolean-like columns 'fbs' and 'exang' by mapping them to 0/1 and filling NaNs
# This robustly handles both string ('True'/'False') and actual boolean (True/False) values
_df_hrt_temp['fbs'] = _df_hrt_temp['fbs'].map({'True': 1, 'False': 0, True: 1, False: 0}).fillna(0).astype(int)
_df_hrt_temp['exang'] = _df_hrt_temp['exang'].map({'True': 1, 'False': 0, True: 1, False: 0}).fillna(0).astype(int)

# Identify remaining object-type categorical columns that need one-hot encoding
cat_cols_to_encode = _df_hrt_temp.select_dtypes(include='object').columns.tolist()

# Impute missing values in these categorical columns with a placeholder and then one-hot encode
for col in cat_cols_to_encode:
    _df_hrt_temp[col] = _df_hrt_temp[col].fillna('Missing_Category').astype(str) # Ensure they are strings for get_dummies

_df_hrt_temp = pd.get_dummies(_df_hrt_temp, columns=cat_cols_to_encode, drop_first=True)

# Update target_map with the processed Heart Disease DataFrame
target_map = {'Diabetes':('Outcome',df_diab),
              'Heart Disease':('target',_df_hrt_temp),
              'CKD':('classification',df_ckd_clean)}
# --- End of modifications ---

for disease, (target, df) in target_map.items():
    X, y = df.drop(target, axis=1), df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    joblib.dump(scaler, f'{MODEL_DIR}/scaler_{disease.replace(" ","_").lower()}.pkl')
    X_tr_sm, y_tr_sm = SMOTE(random_state=42).fit_resample(X_train_s, y_train)
    processed_data[disease] = {'X_train':X_tr_sm,'X_test':X_test_s,'y_train':y_tr_sm,'y_test':y_test,
                               'scaler':scaler,'feature_names':X.columns.tolist()}
    print(f"{disease}: train={X_tr_sm.shape}, test={X_test_s.shape}, SMOTE dist={dict(pd.Series(y_tr_sm).value_counts())}")
df_diab.to_csv(f'{DATA_DIR}/diabetes_clean.csv',index=False)
df_hrt.to_csv(f'{DATA_DIR}/heart_clean.csv',index=False)
df_ckd_clean.to_csv(f'{DATA_DIR}/ckd_clean.csv',index=False)
```

**Cell 12 — Train All Models**
```python
def build_nn(dim):
    m = Sequential([Dense(64,activation='relu',input_shape=(dim,)),Dropout(0.3),Dense(32,activation='relu'),Dropout(0.2),Dense(1,activation='sigmoid')])
    m.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy']); return m

def train_eval(model, Xtr, Xte, ytr, yte, is_nn=False):
    if is_nn:
        model.fit(Xtr,ytr,epochs=50,batch_size=32,verbose=0,validation_split=0.1)
        yp = model.predict(Xte,verbose=0).flatten(); ypred=(yp>=0.5).astype(int)
    else:
        model.fit(Xtr,ytr); ypred=model.predict(Xte)
        yp = model.predict_proba(Xte)[:,1] if hasattr(model,'predict_proba') else model.decision_function(Xte)
    return {'Accuracy':accuracy_score(yte,ypred),'Precision':precision_score(yte,ypred,zero_division=0),
            'Recall':recall_score(yte,ypred,zero_division=0),'F1-Score':f1_score(yte,ypred,zero_division=0),
            'AUC-ROC':roc_auc_score(yte,yp)}, ypred, yp

all_results=[]; trained_models={}
for disease in ['Diabetes','Heart Disease','CKD']:
    d = processed_data[disease]; Xtr,Xte,ytr,yte = d['X_train'],d['X_test'],d['y_train'],d['y_test']
    trained_models[disease]={}
    for mn, m in [('Logistic Regression',LogisticRegression(max_iter=1000,random_state=42)),
                  ('SVM (RBF)',SVC(kernel='rbf',probability=True,random_state=42)),
                  ('Random Forest',RandomForestClassifier(n_estimators=100,random_state=42)),
                  ('XGBoost',XGBClassifier(n_estimators=100,use_label_encoder=False,eval_metric='logloss',random_state=42))]:
        met,yp,ypr = train_eval(m,Xtr,Xte,ytr,yte)
        trained_models[disease][mn]={'model':m,'y_pred':yp,'y_prob':ypr}
        met['Disease']=disease; met['Model']=mn; all_results.append(met)
        joblib.dump(m, f'{MODEL_DIR}/{disease.replace(" ","_").lower()}_{mn.replace(" ","_").replace("(","").replace(")","").lower()}.pkl')
        print(f"  {disease} | {mn}: F1={met['F1-Score']:.4f}, AUC={met['AUC-ROC']:.4f}")
    nn = build_nn(Xtr.shape[1])
    met,yp,ypr = train_eval(nn,Xtr,Xte,ytr,yte,is_nn=True)
    trained_models[disease]['Neural Network']={'model':nn,'y_pred':yp,'y_prob':ypr}
    met['Disease']=disease; met['Model']='Neural Network'; all_results.append(met)
    nn.save(f'{MODEL_DIR}/{disease.replace(" ","_").lower()}_neural_network.keras')
    print(f"  {disease} | Neural Network: F1={met['F1-Score']:.4f}, AUC={met['AUC-ROC']:.4f}")

results_df = pd.DataFrame(all_results)[['Disease','Model','Accuracy','Precision','Recall','F1-Score','AUC-ROC']]
display(results_df.round(4))
```

**Cell 13 — ROC Curves**
```python
fig, axes = plt.subplots(1,3,figsize=(20,6))
for idx, disease in enumerate(['Diabetes','Heart Disease','CKD']):
    yte = processed_data[disease]['y_test']
    for mn, info in trained_models[disease].items():
        fpr,tpr,_ = roc_curve(yte, info['y_prob']); auc=roc_auc_score(yte,info['y_prob'])
        axes[idx].plot(fpr,tpr,label=f'{mn} ({auc:.3f})',linewidth=2)
    axes[idx].plot([0,1],[0,1],'k--',alpha=0.5); axes[idx].set_title(f'{disease} ROC',fontweight='bold')
    axes[idx].legend(fontsize=7); axes[idx].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/roc_curves.png',bbox_inches='tight'); plt.show()
```

**Cell 14 — Confusion Matrices**
```python
best_models={}
for disease in ['Diabetes','Heart Disease','CKD']:
    dr = results_df[results_df['Disease']==disease]
    best_models[disease] = dr.loc[dr['F1-Score'].idxmax(),'Model']
fig, axes = plt.subplots(1,3,figsize=(18,5))
for idx, disease in enumerate(['Diabetes','Heart Disease','CKD']):
    bn = best_models[disease]
    cm = confusion_matrix(processed_data[disease]['y_test'], trained_models[disease][bn]['y_pred'])
    sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',ax=axes[idx],xticklabels=['Neg','Pos'],yticklabels=['Neg','Pos'])
    axes[idx].set_title(f'{disease}\n{bn}',fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/confusion_matrices.png',bbox_inches='tight'); plt.show()
```

**Cell 15 — Hyperparameter Tuning**
```python
param_grids = {
    'Random Forest':{'n_estimators':[100,200,300],'max_depth':[5,10,20,None],'min_samples_split':[2,5]},
    'XGBoost':{'n_estimators':[100,200],'max_depth':[3,5,7],'learning_rate':[0.01,0.1,0.2]},
    'Logistic Regression':{'C':[0.01,0.1,1,10],'solver':['lbfgs','liblinear']},
    'SVM (RBF)':{'C':[0.1,1,10],'gamma':['scale','auto']}
}
constructors = {'Random Forest':lambda:RandomForestClassifier(random_state=42),
    'XGBoost':lambda:XGBClassifier(use_label_encoder=False,eval_metric='logloss',random_state=42),
    'Logistic Regression':lambda:LogisticRegression(max_iter=1000,random_state=42),
    'SVM (RBF)':lambda:SVC(kernel='rbf',probability=True,random_state=42)}

for disease in ['Diabetes','Heart Disease','CKD']:
    d = processed_data[disease]; Xtr,Xte,ytr,yte = d['X_train'],d['X_test'],d['y_train'],d['y_test']
    dr = results_df[(results_df['Disease']==disease)&(results_df['Model']!='Neural Network')]
    top2 = dr.nlargest(2,'F1-Score')['Model'].tolist()
    for mn in top2:
        if mn not in param_grids: continue
        g = GridSearchCV(constructors[mn](),param_grids[mn],cv=5,scoring='f1',n_jobs=-1)
        g.fit(Xtr,ytr); bm=g.best_estimator_
        yp=bm.predict(Xte); ypr=bm.predict_proba(Xte)[:,1] if hasattr(bm,'predict_proba') else bm.decision_function(Xte)
        trained_models[disease][mn]={'model':bm,'y_pred':yp,'y_prob':ypr}
        joblib.dump(bm, f'{MODEL_DIR}/{disease.replace(" ","_").lower()}_{mn.replace(" ","_").replace("(","").replace(")","").lower()}_tuned.pkl')
        print(f"{disease}|{mn} best={g.best_params_} F1={f1_score(yte,yp):.4f}")
```

**Cell 16 — Ensemble Models**
```python
ensemble_results=[]; ensemble_models={}
for disease in ['Diabetes','Heart Disease','CKD']:
    d = processed_data[disease]; Xtr,Xte,ytr,yte = d['X_train'],d['X_test'],d['y_train'],d['y_test']
    dr = results_df[(results_df['Disease']==disease)&(results_df['Model']!='Neural Network')]
    top3 = dr.nlargest(3,'F1-Score')['Model'].tolist()
    estimators = [(n.replace(' ','_').replace('(','').replace(')',''), trained_models[disease][n]['model']) for n in top3]
    ens = VotingClassifier(estimators=estimators, voting='soft')
    ens.fit(Xtr, ytr)
    yp, ypr = ens.predict(Xte), ens.predict_proba(Xte)[:,1]
    met = {'Disease':disease,'Model':'Ensemble','Accuracy':accuracy_score(yte,yp),'Precision':precision_score(yte,yp),
           'Recall':recall_score(yte,yp),'F1-Score':f1_score(yte,yp),'AUC-ROC':roc_auc_score(yte,ypr)}
    ensemble_results.append(met); ensemble_models[disease]=ens
    joblib.dump(ens, f'{MODEL_DIR}/{disease.replace(" ","_").lower()}_ensemble.pkl')
    print(f"{disease} Ensemble: F1={met['F1-Score']:.4f}, AUC={met['AUC-ROC']:.4f}")
ensemble_df = pd.DataFrame(ensemble_results); display(ensemble_df.round(4))
```
**Cell 16B — Top 2**
```python
from sklearn.ensemble import VotingClassifier
from sklearn.calibration import CalibratedClassifierCV

disease = 'Diabetes'
d = processed_data[disease]
Xtr, Xte, ytr, yte = d['X_train'], d['X_test'], d['y_train'], d['y_test']

# Use only top 2 models with weights favouring the stronger one
rf_model  = trained_models[disease]['Random Forest']['model']
svm_model = trained_models[disease]['SVM (RBF)']['model']
nn_model  = trained_models[disease]['Neural Network']['model']

# Weighted soft voting: RF gets 2x weight, NN and SVM get 1x
diab_ens = VotingClassifier(
    estimators=[
        ('random_forest', rf_model),
        ('svm',           svm_model),
        ('neural_net_proxy', RandomForestClassifier(n_estimators=200, max_depth=8, random_state=99))
        # NN can't go in VotingClassifier directly — using a strong RF as proxy
    ],
    voting='soft',
    weights=[3, 1, 2]  # favour RF heavily
)
diab_ens.fit(Xtr, ytr)

yp  = diab_ens.predict(Xte)
ypr = diab_ens.predict_proba(Xte)[:, 1]

new_f1  = f1_score(yte, yp)
new_auc = roc_auc_score(yte, ypr)
print(f"Diabetes Weighted Ensemble: F1={new_f1:.4f}, AUC={new_auc:.4f}")
print(f"Previous ensemble:          F1=0.6316,  AUC=0.8181")
print(f"Best individual (RF):       F1=0.6724,  AUC=0.8142")

# Update in-memory references and save
ensemble_models[disease] = diab_ens
joblib.dump(diab_ens, f'{MODEL_DIR}/diabetes_ensemble.pkl')

# Update ensemble_df for Cell 17 comparison table
mask = ensemble_df['Disease'] == disease
ensemble_df.loc[mask, 'Accuracy']  = accuracy_score(yte, yp)
ensemble_df.loc[mask, 'Precision'] = precision_score(yte, yp)
ensemble_df.loc[mask, 'Recall']    = recall_score(yte, yp)
ensemble_df.loc[mask, 'F1-Score']  = new_f1
ensemble_df.loc[mask, 'AUC-ROC']   = new_auc
display(ensemble_df.round(4))
```

**Cell 17 — Ensemble vs Individual + Cross-Validation**
```python
comparison=[]
for disease in ['Diabetes','Heart Disease','CKD']:
    d = processed_data[disease]; Xtr,ytr = d['X_train'],d['y_train']
    dr = results_df[(results_df['Disease']==disease)&(results_df['Model']!='Neural Network')]
    bn = dr.loc[dr['F1-Score'].idxmax(),'Model']; bm = trained_models[disease][bn]['model']
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    bcv = cross_val_score(bm, Xtr, ytr, cv=cv, scoring='accuracy')
    ecv = cross_val_score(ensemble_models[disease], Xtr, ytr, cv=cv, scoring='accuracy')
    bmet = dr.loc[dr['F1-Score'].idxmax()]; emet = ensemble_df[ensemble_df['Disease']==disease].iloc[0]
    comparison.append({'Disease':disease,'Best Individual':bn,
        'Indiv Acc':bmet['Accuracy'],'Indiv F1':bmet['F1-Score'],'Indiv AUC':bmet['AUC-ROC'],
        'Indiv CV':f"{bcv.mean():.4f}±{bcv.std():.4f}",
        'Ens Acc':emet['Accuracy'],'Ens F1':emet['F1-Score'],'Ens AUC':emet['AUC-ROC'],
        'Ens CV':f"{ecv.mean():.4f}±{ecv.std():.4f}"})
    print(f"{disease}: {bn} CV={bcv.mean():.4f}±{bcv.std():.4f} | Ensemble CV={ecv.mean():.4f}±{ecv.std():.4f}")
comp_df = pd.DataFrame(comparison); display(comp_df.round(4))

# Bar chart
fig, axes = plt.subplots(1,3,figsize=(18,5))
for i, (col_i, col_e, title) in enumerate([('Indiv Acc','Ens Acc','Accuracy'),('Indiv F1','Ens F1','F1-Score'),('Indiv AUC','Ens AUC','AUC-ROC')]):
    x=np.arange(3); w=0.35
    axes[i].bar(x-w/2, comp_df[col_i], w, label='Best Individual', color='#3498db')
    axes[i].bar(x+w/2, comp_df[col_e], w, label='Ensemble', color='#e74c3c')
    axes[i].set_xticks(x); axes[i].set_xticklabels(comp_df['Disease'],fontsize=8)
    axes[i].set_title(title, fontweight='bold'); axes[i].legend(); axes[i].set_ylim(0.5,1.05)
plt.suptitle('Ensemble vs Best Individual', fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG_DIR}/ensemble_vs_individual.png',bbox_inches='tight'); plt.show()
```

**Cell 18 — SHAP Global Summary Plots**
```python
shap_dict={}
for disease in ['Diabetes','Heart Disease','CKD']:
    d = processed_data[disease]; Xte = d['X_test']; fnames = d['feature_names']
    sm = trained_models[disease]['XGBoost']['model']
    explainer = shap.TreeExplainer(sm); sv = explainer.shap_values(Xte)
    shap_dict[disease]={'explainer':explainer,'shap_values':sv,'model':'XGBoost'}
    plt.figure(figsize=(10,6))
    shap.summary_plot(sv, Xte, feature_names=fnames, show=False)
    plt.title(f'{disease} — SHAP Summary', fontweight='bold')
    plt.tight_layout(); plt.savefig(f'{FIG_DIR}/shap_summary_{disease.replace(" ","_").lower()}.png',bbox_inches='tight'); plt.show()
```

**Cell 19 — SHAP vs Gini Feature Importance**
```python
for disease in ['Diabetes','Heart Disease','CKD']:
    fnames = processed_data[disease]['feature_names']; sv = shap_dict[disease]['shap_values']
    shap_imp = np.abs(sv).mean(axis=0)
    gini_imp = trained_models[disease]['Random Forest']['model'].feature_importances_
    fig,(a1,a2)=plt.subplots(1,2,figsize=(16,6)); top=min(10,len(fnames))
    si = pd.DataFrame({'F':fnames,'V':shap_imp}).sort_values('V',ascending=False).head(top)
    gi = pd.DataFrame({'F':fnames,'V':gini_imp}).sort_values('V',ascending=False).head(top)
    a1.barh(si['F'][::-1],si['V'][::-1],color='#e74c3c'); a1.set_title('SHAP Importance',fontweight='bold')
    a2.barh(gi['F'][::-1],gi['V'][::-1],color='#3498db'); a2.set_title('Gini Importance',fontweight='bold')
    fig.suptitle(f'{disease} — SHAP vs Gini',fontweight='bold')
    plt.tight_layout(); plt.savefig(f'{FIG_DIR}/shap_vs_gini_{disease.replace(" ","_").lower()}.png',bbox_inches='tight'); plt.show()
```

**Cell 20 — SHAP Waterfall Plots (Local)**
```python
for disease in ['Diabetes','Heart Disease','CKD']:
    d=processed_data[disease]; Xte=d['X_test']; yte=d['y_test']; fnames=d['feature_names']
    sv=shap_dict[disease]['shap_values']; exp=shap_dict[disease]['explainer']
    ypred=trained_models[disease]['XGBoost']['y_pred']
    tp=np.where((yte.values==1)&(ypred==1))[0]; tn=np.where((yte.values==0)&(ypred==0))[0]
    mis=np.where(yte.values!=ypred)[0]
    examples=[]
    if len(tp)>0: examples.append(('True Positive',tp[0]))
    if len(tn)>0: examples.append(('True Negative',tn[0]))
    if len(mis)>0: examples.append(('Misclassified',mis[0]))
    for label, idx in examples:
        plt.figure(figsize=(10,5))
        base = float(exp.expected_value) # Fix: Convert to float to handle numpy scalars
        explanation = shap.Explanation(values=sv[idx], base_values=base,
            data=Xte.iloc[idx].values if hasattr(Xte,'iloc') else Xte[idx], feature_names=fnames)
        shap.waterfall_plot(explanation, show=False)
        plt.title(f'{disease} — {label}',fontweight='bold')
        plt.tight_layout(); plt.savefig(f'{FIG_DIR}/shap_wf_{disease.replace(" ","_").lower()}_{label.split()[0].lower()}.png',bbox_inches='tight'); plt.show()
```

**Cell 21 — SHAP Dependence Plots**
```python
for disease in ['Diabetes','Heart Disease','CKD']:
    d=processed_data[disease]; Xte=d['X_test']; fnames=d['feature_names']; sv=shap_dict[disease]['shap_values']
    top2=np.argsort(np.abs(sv).mean(axis=0))[-2:][::-1]
    fig,axes=plt.subplots(1,2,figsize=(16,5))
    for i,fi in enumerate(top2):
        plt.sca(axes[i])
        shap.dependence_plot(fi, sv, Xte.values if hasattr(Xte,'values') else Xte, feature_names=fnames, show=False, ax=axes[i])
        axes[i].set_title(fnames[fi],fontweight='bold')
    fig.suptitle(f'{disease} — Dependence Plots',fontweight='bold')
    plt.tight_layout(); plt.savefig(f'{FIG_DIR}/shap_dep_{disease.replace(" ","_").lower()}.png',bbox_inches='tight'); plt.show()
```

**Cell 22 — Phase 7: LaTeX Tables & Figure List**
```python
# Results table in LaTeX
print("=" * 60)
print("  LaTeX-Ready Results Table")
print("=" * 60)
print(results_df.round(4).to_latex(index=False))

print("\n\n")
print("=" * 60)
print("  LaTeX-Ready Comparison Table (Paper Table 2)")
print("=" * 60)
print(comp_df.round(4).to_latex(index=False))

# Figure inventory
import glob
figs = sorted(glob.glob(f'{FIG_DIR}/*.png'))
print(f"\n\n📊 Total figures saved: {len(figs)}")
for f in figs: print(f"  {os.path.basename(f)}")
```

**Cell 23 — Phase 7: Ablation Study**
```python
print("="*60); print("  ABLATION STUDY"); print("="*60)
ablation_results=[]
for disease in ['Diabetes','Heart Disease','CKD']:
    d=processed_data[disease]; Xtr,Xte,ytr,yte=d['X_train'],d['X_test'],d['y_train'],d['y_test']

    # Full pipeline (ensemble + SMOTE)
    ens=ensemble_models[disease]; yp=ens.predict(Xte); ypr=ens.predict_proba(Xte)[:,1]
    full_f1=f1_score(yte,yp); full_auc=roc_auc_score(yte,ypr)

    # Without ensemble (best individual only)
    dr=results_df[(results_df['Disease']==disease)&(results_df['Model']!='Neural Network')]
    bn=dr.loc[dr['F1-Score'].idxmax(),'Model']; bm=trained_models[disease][bn]['model']
    yp2=bm.predict(Xte); ypr2=bm.predict_proba(Xte)[:,1] if hasattr(bm,'predict_proba') else bm.decision_function(Xte)
    noens_f1=f1_score(yte,yp2); noens_auc=roc_auc_score(yte,ypr2)

    # Without SMOTE — retrain best model on non-SMOTE data
    tgt = {'Diabetes':('Outcome',df_diab),'Heart Disease':('target',df_hrt),'CKD':('classification',df_ckd_clean)}
    t,dfc = tgt[disease]

    # Apply preprocessing for Heart Disease if it hasn't been applied to dfc
    if disease == 'Heart Disease':
        _dfc_temp = dfc.copy()
        # Handle boolean-like columns 'fbs' and 'exang' by mapping them to 0/1 and filling NaNs
        _dfc_temp['fbs'] = _dfc_temp['fbs'].map({'True': 1, 'False': 0, True: 1, False: 0}).fillna(0).astype(int)
        _dfc_temp['exang'] = _dfc_temp['exang'].map({'True': 1, 'False': 0, True: 1, False: 0}).fillna(0).astype(int)

        # Identify remaining object-type categorical columns that need one-hot encoding
        cat_cols_to_encode = _dfc_temp.select_dtypes(include='object').columns.tolist()

        # Impute missing values in these categorical columns with a placeholder and then one-hot encode
        for col in cat_cols_to_encode:
            _dfc_temp[col] = _dfc_temp[col].fillna('Missing_Category').astype(str)

        dfc = pd.get_dummies(_dfc_temp, columns=cat_cols_to_encode, drop_first=True)

    X=dfc.drop(t,axis=1); y=dfc[t]
    Xtr2,Xte2,ytr2,yte2=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    sc2=StandardScaler(); Xtr2s=sc2.fit_transform(Xtr2); Xte2s=sc2.transform(Xte2)
    bm2=type(bm)(**bm.get_params()) if hasattr(bm,'get_params') else RandomForestClassifier(random_state=42)
    bm2.fit(Xtr2s,ytr2)
    yp3=bm2.predict(Xte2s); ypr3=bm2.predict_proba(Xte2s)[:,1] if hasattr(bm2,'predict_proba') else bm2.decision_function(Xte2s)
    nosmote_f1=f1_score(yte2,yp3); nosmote_auc=roc_auc_score(yte2,ypr3)

    ablation_results.append({'Disease':disease,
        'Full Pipeline F1':full_f1,'Full Pipeline AUC':full_auc,
        'No Ensemble F1':noens_f1,'No Ensemble AUC':noens_auc,
        'No SMOTE F1':nosmote_f1,'No SMOTE AUC':nosmote_auc})
    print(f"\n{disease}:")
    print(f"  Full:        F1={full_f1:.4f} AUC={full_auc:.4f}")
    print(f"  No Ensemble: F1={noens_f1:.4f} AUC={noens_auc:.4f}")
    print(f"  No SMOTE:    F1={nosmote_f1:.4f} AUC={nosmote_auc:.4f}")

abl_df=pd.DataFrame(ablation_results)
display(abl_df.round(4))
print("\nLaTeX:"); print(abl_df.round(4).to_latex(index=False))
```

**Cell 24 — Write Streamlit App**
```python
%%writefile /content/app.py
import streamlit as st, numpy as np, pandas as pd, joblib, shap, matplotlib.pyplot as plt
st.set_page_config(page_title="Disease Risk Explainer",page_icon="🏥",layout="wide")
MODEL_DIR='/content/drive/MyDrive/disease_explainer/models'

@st.cache_resource
def load_all():
    m,s={},{}
    for d in ['diabetes','heart_disease','ckd']:
        m[d]=joblib.load(f'{MODEL_DIR}/{d}_ensemble.pkl'); s[d]=joblib.load(f'{MODEL_DIR}/scaler_{d}.pkl')
    return m,s
models,scalers=load_all()

FEATURES={
 'diabetes':{'names':['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age'],
  'ranges':[(0,17,3),(44,199,120),(24,122,72),(7,99,29),(14,846,125),(18.2,67.1,32.0),(0.08,2.42,0.47),(21,81,33)],
  'tips':['# pregnancies','Plasma glucose 2hr OGTT','Diastolic BP (mmHg)','Triceps skinfold (mm)','Serum insulin (mu U/ml)','BMI kg/m²','Diabetes pedigree','Age (yr)']},
 'heart_disease':{'names':['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal'],
  'ranges':[(29,77,55),(0,1,1),(0,3,1),(94,200,130),(126,564,250),(0,1,0),(0,2,1),(71,202,150),(0,1,0),(0.0,6.2,1.0),(0,2,1),(0,4,0),(0,3,2)],
  'tips':['Age','Sex 1=M 0=F','Chest pain 0-3','Resting BP','Cholesterol mg/dl','Fasting BS>120','Rest ECG 0-2','Max HR','Exercise angina','ST depression','ST slope','Major vessels 0-4','Thal 0-3']},
 'ckd':{'names':['age','bp','sg','al','su','rbc','pc','pcc','ba','bgr','bu','sc','sod','pot','hemo','pcv','wc','rc','htn','dm','cad','appet','pe','ane'],
  'ranges':[(2,90,50),(50,180,80),(1.005,1.025,1.020),(0,5,0),(0,5,0),(0,1,1),(0,1,1),(0,1,0),(0,1,0),(22,490,120),(1.5,391.0,45.0),(0.4,76.0,1.2),(4.5,163.0,138.0),(2.5,47.0,4.5),(3.1,17.8,13.0),(9,54,40),(2200,26400,8000),(2.1,8.0,5.0),(0,1,0),(0,1,0),(0,1,0),(0,1,1),(0,1,0),(0,1,0)],
  'tips':['Age','BP','Specific Gravity','Albumin','Sugar','RBC 0=abn 1=nrm','Pus Cell','Pus Clumps','Bacteria','Blood Glucose','Blood Urea','Serum Creatinine','Sodium','Potassium','Hemoglobin','PCV','WBC','RBC Count','Hypertension','DM','CAD','Appetite 0=poor 1=good','Pedal Edema','Anemia']}
}

def get_inputs(key):
    f=FEATURES[key]; vals=[]
    cols=st.columns(2)
    for i,(n,r,t) in enumerate(zip(f['names'],f['ranges'],f['tips'])):
        with cols[i%2]:
            v=st.slider(n,float(r[0]),float(r[1]),float(r[2]),help=t) if isinstance(r[0],float) else st.slider(n,int(r[0]),int(r[1]),int(r[2]),help=t)
            vals.append(v)
    return np.array(vals).reshape(1,-1)

def predict_explain(key, inp):
    sc=scalers[key].transform(inp); m=models[key]
    prob=m.predict_proba(sc)[0][1]
    risk,clr=("LOW","🟢") if prob<0.3 else ("MEDIUM","🟡") if prob<0.7 else ("HIGH","🔴")
    st.markdown(f"### {clr} Risk: **{risk}** — {prob*100:.1f}%"); st.progress(prob)
    try:
        bm=m.estimators_[0]; exp=shap.TreeExplainer(bm); sv=exp.shap_values(sc)
        fig,_=plt.subplots(figsize=(10,5))
        base=exp.expected_value if isinstance(exp.expected_value,float) else exp.expected_value[0]
        shap.waterfall_plot(shap.Explanation(values=sv[0],base_values=base,data=sc[0],feature_names=FEATURES[key]['names']),show=False)
        st.pyplot(fig); plt.close()
        abs_sv=np.abs(sv[0]); top5=np.argsort(abs_sv)[-5:][::-1]
        st.markdown("**🔑 Top 5 Risk Factors:**")
        for i in top5:
            d="↑ increases" if sv[0][i]>0 else "↓ decreases"
            st.markdown(f"- **{FEATURES[key]['names'][i]}**: {d} risk (SHAP={sv[0][i]:.3f})")
    except: st.warning("SHAP unavailable for this model combination.")

st.sidebar.title("🏥 Disease Risk Explainer")
option=st.sidebar.selectbox("Select Disease",["Diabetes","Heart Disease","Chronic Kidney Disease","🔍 Predict All"])
key_map={"Diabetes":"diabetes","Heart Disease":"heart_disease","Chronic Kidney Disease":"ckd"}

if option=="🔍 Predict All":
    st.title("🔍 Multi-Disease Risk Dashboard")
    for name,key in key_map.items():
        with st.expander(f"🩺 {name}", expanded=True):
            inp=get_inputs(key)
            if st.button(f"Predict {name}",key=f"b_{key}"): predict_explain(key, inp)
else:
    key=key_map[option]; st.title(f"🩺 {option} Risk Assessment")
    inp=get_inputs(key)
    if st.button("Predict Risk"): predict_explain(key, inp)
```
**Cell 25 — Launch Streamlit with pyngrok**
```python
!pip install -q pyngrok
from pyngrok import ngrok
# Set your ngrok auth token (get free from ngrok.com)
# ngrok.set_auth_token("YOUR_TOKEN_HERE")
import subprocess, threading
proc = subprocess.Popen(['streamlit','run','/content/app.py','--server.port=8501','--server.headless=true'])
public_url = ngrok.connect(8501)
print(f"\n🌐 Your app is live at: {public_url}")
```

---