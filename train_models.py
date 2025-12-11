

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    precision_recall_curve, average_precision_score
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except (ImportError, Exception) as e:
    XGBOOST_AVAILABLE = False
    print(f" XGBoost not available: {type(e).__name__}")
    print("    Will train Logistic Regression and Random Forest only")

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)





X_train = pd.read_csv('data/X_train.csv')
X_val = pd.read_csv('data/X_val.csv')
X_test = pd.read_csv('data/X_test.csv')

y_train = pd.read_csv('data/y_train.csv')['became_allstar_5yr']
y_val = pd.read_csv('data/y_val.csv')['became_allstar_5yr']
y_test = pd.read_csv('data/y_test.csv')['became_allstar_5yr']

with open('data/feature_names.txt', 'r') as f:
    feature_names = [line.strip() for line in f]

print(f"✓ Loaded training data: {len(X_train)} samples")
print(f"  All-Stars: {y_train.sum()} ({y_train.sum()/len(y_train)*100:.1f}%)")
print(f"✓ Loaded validation data: {len(X_val)} samples")
print(f"  All-Stars: {y_val.sum()} ({y_val.sum()/len(y_val)*100:.1f}%)")
print(f"✓ Loaded test data: {len(X_test)} samples")
print(f"  All-Stars: {y_test.sum()} ({y_test.sum()/len(y_test)*100:.1f}%)")
print(f"✓ Features: {len(feature_names)}")



baseline_pred_train = np.zeros(len(y_train))
baseline_pred_val = np.zeros(len(y_val))

baseline_acc_train = accuracy_score(y_train, baseline_pred_train)
baseline_acc_val = accuracy_score(y_val, baseline_pred_val)

print(f"Baseline Strategy: Always predict 'No All-Star'")
print(f"  Training Accuracy: {baseline_acc_train:.3f}")
print(f"  Validation Accuracy: {baseline_acc_val:.3f}")
print(f"\n  Note: High accuracy but useless model (misses all All-Stars)")
print(f"  Our models must beat this baseline on meaningful metrics!")

baseline_results = {
    'Model': 'Baseline (Majority Class)',
    'Train_Acc': baseline_acc_train,
    'Val_Acc': baseline_acc_val,
    'Val_Precision': 0.0,
    'Val_Recall': 0.0,
    'Val_F1': 0.0,
    'Val_AUC': 0.5
}



print(f"Original training set:")
print(f"  All-Stars: {y_train.sum()}")
print(f"  Non-All-Stars: {len(y_train) - y_train.sum()}")

#applies SMOTE to training data
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f"\nAfter SMOTE oversampling:")
print(f"  All-Stars: {y_train_smote.sum()}")
print(f"  Non-All-Stars: {len(y_train_smote) - y_train_smote.sum()}")
print(f"  New training set size: {len(X_train_smote)}")
print(f"\n✓ Class balance achieved for training!")



#train w/ SMOTE data
lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight='balanced'  
)

lr_model.fit(X_train_smote, y_train_smote)

#predictions
lr_pred_train = lr_model.predict(X_train)
lr_pred_val = lr_model.predict(X_val)
lr_pred_proba_val = lr_model.predict_proba(X_val)[:, 1]

#metrics
lr_results = {
    'Model': 'Logistic Regression',
    'Train_Acc': accuracy_score(y_train, lr_pred_train),
    'Val_Acc': accuracy_score(y_val, lr_pred_val),
    'Val_Precision': precision_score(y_val, lr_pred_val, zero_division=0),
    'Val_Recall': recall_score(y_val, lr_pred_val, zero_division=0),
    'Val_F1': f1_score(y_val, lr_pred_val, zero_division=0),
    'Val_AUC': roc_auc_score(y_val, lr_pred_proba_val)
}

print(f"\n✓ Logistic Regression Results:")
print(f"  Training Accuracy: {lr_results['Train_Acc']:.3f}")
print(f"  Validation Accuracy: {lr_results['Val_Acc']:.3f}")
print(f"  Validation Precision: {lr_results['Val_Precision']:.3f}")
print(f"  Validation Recall: {lr_results['Val_Recall']:.3f}")
print(f"  Validation F1-Score: {lr_results['Val_F1']:.3f}")
print(f"  Validation ROC-AUC: {lr_results['Val_AUC']:.3f}")



rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_smote, y_train_smote)

#predictions
rf_pred_train = rf_model.predict(X_train)
rf_pred_val = rf_model.predict(X_val)
rf_pred_proba_val = rf_model.predict_proba(X_val)[:, 1]

#metrics
rf_results = {
    'Model': 'Random Forest',
    'Train_Acc': accuracy_score(y_train, rf_pred_train),
    'Val_Acc': accuracy_score(y_val, rf_pred_val),
    'Val_Precision': precision_score(y_val, rf_pred_val, zero_division=0),
    'Val_Recall': recall_score(y_val, rf_pred_val, zero_division=0),
    'Val_F1': f1_score(y_val, rf_pred_val, zero_division=0),
    'Val_AUC': roc_auc_score(y_val, rf_pred_proba_val)
}

print(f"\n✓ Random Forest Results:")
print(f"  Training Accuracy: {rf_results['Train_Acc']:.3f}")
print(f"  Validation Accuracy: {rf_results['Val_Acc']:.3f}")
print(f"  Validation Precision: {rf_results['Val_Precision']:.3f}")
print(f"  Validation Recall: {rf_results['Val_Recall']:.3f}")
print(f"  Validation F1-Score: {rf_results['Val_F1']:.3f}")
print(f"  Validation ROC-AUC: {rf_results['Val_AUC']:.3f}")


if XGBOOST_AVAILABLE:
    print("\n" + "=" * 80)
    print("STEP 6: Training XGBoost")
    print("=" * 80)
    
    # Calculate scale_pos_weight for imbalance
    scale_pos_weight = (len(y_train_smote) - y_train_smote.sum()) / y_train_smote.sum()
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss'
    )
    
    print("Training XGBoost (this may take a moment)...")
    xgb_model.fit(X_train_smote, y_train_smote)
    
    # Predictions
    xgb_pred_train = xgb_model.predict(X_train)
    xgb_pred_val = xgb_model.predict(X_val)
    xgb_pred_proba_val = xgb_model.predict_proba(X_val)[:, 1]
    
    # Metrics
    xgb_results = {
        'Model': 'XGBoost',
        'Train_Acc': accuracy_score(y_train, xgb_pred_train),
        'Val_Acc': accuracy_score(y_val, xgb_pred_val),
        'Val_Precision': precision_score(y_val, xgb_pred_val, zero_division=0),
        'Val_Recall': recall_score(y_val, xgb_pred_val, zero_division=0),
        'Val_F1': f1_score(y_val, xgb_pred_val, zero_division=0),
        'Val_AUC': roc_auc_score(y_val, xgb_pred_proba_val)
    }
    
    print(f"\n✓ XGBoost Results:")
    print(f"  Training Accuracy: {xgb_results['Train_Acc']:.3f}")
    print(f"  Validation Accuracy: {xgb_results['Val_Acc']:.3f}")
    print(f"  Validation Precision: {xgb_results['Val_Precision']:.3f}")
    print(f"  Validation Recall: {xgb_results['Val_Recall']:.3f}")
    print(f"  Validation F1-Score: {xgb_results['Val_F1']:.3f}")
    print(f"  Validation ROC-AUC: {xgb_results['Val_AUC']:.3f}")
else:
    xgb_results = None
    print("\n" + "=" * 80)
    print("STEP 6: XGBoost skipped (not installed)")
    print("=" * 80)


#results
results_list = [baseline_results, lr_results, rf_results]
if xgb_results:
    results_list.append(xgb_results)

results_df = pd.DataFrame(results_list)

print("\n Model Performance Comparison:")
print(results_df.to_string(index=False))

#determines best model by F1 score
best_model_idx = results_df['Val_F1'].iloc[1:].idxmax()  # Skip baseline
best_model_name = results_df.loc[best_model_idx, 'Model']
print(f"\n🏆 Best Model (by F1-Score): {best_model_name}")

#saves comparison table
results_df.to_csv('data/model_comparison.csv', index=False)
print(f"✓ Saved model comparison to data/model_comparison.csv")


#selects best model
if best_model_name == 'Logistic Regression':
    best_model = lr_model
    best_pred_val = lr_pred_val
    best_pred_proba_val = lr_pred_proba_val
elif best_model_name == 'Random Forest':
    best_model = rf_model
    best_pred_val = rf_pred_val
    best_pred_proba_val = rf_pred_proba_val
else:  
    best_model = xgb_model
    best_pred_val = xgb_pred_val
    best_pred_proba_val = xgb_pred_proba_val

#confusion Matrix
cm = confusion_matrix(y_val, best_pred_val)
print(f"\n Confusion Matrix ({best_model_name}):")
print(f"                 Predicted No  Predicted Yes")
print(f"Actual No        {cm[0,0]:6d}        {cm[0,1]:6d}")
print(f"Actual Yes       {cm[1,0]:6d}        {cm[1,1]:6d}")
print(f"\nInterpretation:")
print(f"  True Negatives (TN): {cm[0,0]} - Correctly predicted non-All-Stars")
print(f"  False Positives (FP): {cm[0,1]} - Incorrectly predicted as All-Stars")
print(f"  False Negatives (FN): {cm[1,0]} - Missed All-Stars")
print(f"  True Positives (TP): {cm[1,1]} - Correctly predicted All-Stars")

#classification Report
print(f"\n Classification Report ({best_model_name}):")
print(classification_report(y_val, best_pred_val, 
                          target_names=['Non-All-Star', 'All-Star']))



if best_model_name == 'Logistic Regression':
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': lr_model.coef_[0]
    }).sort_values('Coefficient', ascending=False)
    importance_values = lr_model.coef_[0]
    importance_label = 'Coefficient'
else:
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    importance_values = best_model.feature_importances_
    importance_label = 'Importance'

print(f"\n🔍 Top 10 Most Important Features ({best_model_name}):")
print(feature_importance.head(10).to_string(index=False))


fig = plt.figure(figsize=(16, 12))

#plot 1: Model Comparison
ax1 = plt.subplot(2, 2, 1)
metrics = ['Val_Acc', 'Val_Precision', 'Val_Recall', 'Val_F1', 'Val_AUC']
x_pos = np.arange(len(metrics))
width = 0.2

for i, (_, row) in enumerate(results_df.iloc[1:].iterrows()):  # Skip baseline
    values = [row[m] for m in metrics]
    ax1.bar(x_pos + i*width, values, width, label=row['Model'])

ax1.set_xlabel('Metrics', fontsize=11)
ax1.set_ylabel('Score', fontsize=11)
ax1.set_title('Model Performance Comparison on Validation Set', fontsize=12, fontweight='bold')
ax1.set_xticks(x_pos + width)
ax1.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1', 'AUC'])
ax1.legend()
ax1.grid(axis='y', alpha=0.3)
ax1.set_ylim([0, 1])

#plot 2: Confusion Matrix
ax2 = plt.subplot(2, 2, 2)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2, cbar=False)
ax2.set_xlabel('Predicted', fontsize=11)
ax2.set_ylabel('Actual', fontsize=11)
ax2.set_title(f'Confusion Matrix - {best_model_name}', fontsize=12, fontweight='bold')
ax2.set_xticklabels(['Non-All-Star', 'All-Star'])
ax2.set_yticklabels(['Non-All-Star', 'All-Star'])

#plot 3: ROC Curve
ax3 = plt.subplot(2, 2, 3)

#plot ROC for all models
if lr_results:
    lr_fpr, lr_tpr, _ = roc_curve(y_val, lr_pred_proba_val)
    ax3.plot(lr_fpr, lr_tpr, label=f"LR (AUC={lr_results['Val_AUC']:.3f})", linewidth=2)

if rf_results:
    rf_fpr, rf_tpr, _ = roc_curve(y_val, rf_pred_proba_val)
    ax3.plot(rf_fpr, rf_tpr, label=f"RF (AUC={rf_results['Val_AUC']:.3f})", linewidth=2)

if xgb_results:
    xgb_fpr, xgb_tpr, _ = roc_curve(y_val, xgb_pred_proba_val)
    ax3.plot(xgb_fpr, xgb_tpr, label=f"XGB (AUC={xgb_results['Val_AUC']:.3f})", linewidth=2)

ax3.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
ax3.set_xlabel('False Positive Rate', fontsize=11)
ax3.set_ylabel('True Positive Rate', fontsize=11)
ax3.set_title('ROC Curves - All Models', fontsize=12, fontweight='bold')
ax3.legend(loc='lower right')
ax3.grid(alpha=0.3)

#plot 4: Feature Importance
ax4 = plt.subplot(2, 2, 4)
top_n = 15
top_features = feature_importance.head(top_n)

#Sorts for plotting (ascending for horizontal bar)
top_features_sorted = top_features.sort_values(top_features.columns[1])

colors = plt.cm.viridis(np.linspace(0, 1, len(top_features_sorted)))
ax4.barh(range(len(top_features_sorted)), 
         top_features_sorted.iloc[:, 1].values,
         color=colors)
ax4.set_yticks(range(len(top_features_sorted)))
ax4.set_yticklabels(top_features_sorted['Feature'].values, fontsize=9)
ax4.set_xlabel(importance_label, fontsize=11)
ax4.set_title(f'Top {top_n} Feature Importance - {best_model_name}', 
              fontsize=12, fontweight='bold')
ax4.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('figures/model_evaluation.png', dpi=300, bbox_inches='tight')
print("✓ Saved: figures/model_evaluation.png")

fig2, ax = plt.subplots(figsize=(10, 6))

if lr_results:
    lr_precision, lr_recall, _ = precision_recall_curve(y_val, lr_pred_proba_val)
    lr_ap = average_precision_score(y_val, lr_pred_proba_val)
    ax.plot(lr_recall, lr_precision, label=f'LR (AP={lr_ap:.3f})', linewidth=2)

if rf_results:
    rf_precision, rf_recall, _ = precision_recall_curve(y_val, rf_pred_proba_val)
    rf_ap = average_precision_score(y_val, rf_pred_proba_val)
    ax.plot(rf_recall, rf_precision, label=f'RF (AP={rf_ap:.3f})', linewidth=2)

if xgb_results:
    xgb_precision, xgb_recall, _ = precision_recall_curve(y_val, xgb_pred_proba_val)
    xgb_ap = average_precision_score(y_val, xgb_pred_proba_val)
    ax.plot(xgb_recall, xgb_precision, label=f'XGB (AP={xgb_ap:.3f})', linewidth=2)

ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curves - All Models', fontsize=14, fontweight='bold')
ax.legend(loc='best')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('figures/precision_recall_curve.png', dpi=300, bbox_inches='tight')
print("✓ Saved: figures/precision_recall_curve.png")



joblib.dump(best_model, 'models/best_model.pkl')
print(f"✓ Saved best model ({best_model_name}) to models/best_model.pkl")

#save model metadata
model_info = {
    'model_name': best_model_name,
    'val_accuracy': results_df.loc[best_model_idx, 'Val_Acc'],
    'val_precision': results_df.loc[best_model_idx, 'Val_Precision'],
    'val_recall': results_df.loc[best_model_idx, 'Val_Recall'],
    'val_f1': results_df.loc[best_model_idx, 'Val_F1'],
    'val_auc': results_df.loc[best_model_idx, 'Val_AUC'],
    'features': feature_names,
    'n_features': len(feature_names)
}

import json
with open('models/model_info.json', 'w') as f:
    json.dump(model_info, f, indent=2)
print("✓ Saved model metadata to models/model_info.json")


#Load processed rookies to see names
processed_rookies = pd.read_csv('data/processed_rookies.csv')

#Get validation indices (need to map back)
val_indices = X_val.index if hasattr(X_val, 'index') else range(len(X_val))

#False Negatives (missed All-Stars)
fn_mask = (y_val == 1) & (best_pred_val == 0)
fn_count = fn_mask.sum()

print(f"\n False Negatives (Missed All-Stars): {fn_count}")
if fn_count > 0:
    print(f"  (See validation set for details)")

fp_mask = (y_val == 0) & (best_pred_val == 1)
fp_count = fp_mask.sum()

print(f"\n  False Positives (Predicted All-Star but weren't): {fp_count}")
if fp_count > 0:
    print("  These are rookies predicted to be All-Stars who didn't make it")

tp_mask = (y_val == 1) & (best_pred_val == 1)
tp_count = tp_mask.sum()

print(f"\n True Positives (Correctly identified All-Stars): {tp_count}")
print(f"  Caught {tp_count}/{y_val.sum()} All-Stars ({tp_count/y_val.sum()*100:.1f}%)")



print(f"\n Summary:")
print(f"  Best Model: {best_model_name}")
print(f"  Validation F1-Score: {results_df.loc[best_model_idx, 'Val_F1']:.3f}")
print(f"  Validation AUC: {results_df.loc[best_model_idx, 'Val_AUC']:.3f}")
print(f"  Validation Recall: {results_df.loc[best_model_idx, 'Val_Recall']:.3f}")
print(f"  Correctly identified: {tp_count}/{y_val.sum()} All-Stars")

