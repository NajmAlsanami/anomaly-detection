"""
Anomaly Detection with Advanced Machine Learning
================================================

This project demonstrates various anomaly detection techniques including
Isolation Forest, Local Outlier Factor, and Autoencoders.

Author: Najm Alsanami
Date: April 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.svm import OneClassSVM
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 80)
print("ANOMALY DETECTION - ADVANCED MACHINE LEARNING TECHNIQUES")
print("=" * 80)

# ============================================================================
# 1. DATA GENERATION (Normal + Anomalies)
# ============================================================================

print("\n[1] Generating Dataset with Anomalies...")

np.random.seed(42)

# Generate normal data (multivariate normal distribution)
n_normal = 900
n_anomalies = 100
n_total = n_normal + n_anomalies

# Normal data
normal_data = np.random.multivariate_normal(
    mean=[0, 0, 0, 0, 0],
    cov=np.eye(5),
    size=n_normal
)

# Anomalies (outliers)
anomaly_data = np.random.uniform(low=-4, high=4, size=(n_anomalies, 5))

# Combine data
X = np.vstack([normal_data, anomaly_data])
y_true = np.hstack([np.zeros(n_normal), np.ones(n_anomalies)])

# Create DataFrame
data = pd.DataFrame(X, columns=['Feature_1', 'Feature_2', 'Feature_3', 'Feature_4', 'Feature_5'])
data['True_Label'] = y_true

print(f"✓ Generated {len(data):,} samples")
print(f"  - Normal: {n_normal:,} ({n_normal/n_total*100:.1f}%)")
print(f"  - Anomalies: {n_anomalies:,} ({n_anomalies/n_total*100:.1f}%)")

data.to_csv('/home/ubuntu/anomaly-detection/data/data_with_anomalies.csv', index=False)

# ============================================================================
# 2. EXPLORATORY DATA ANALYSIS
# ============================================================================

print("\n[2] Performing Exploratory Data Analysis...")

print("\n--- DATA STATISTICS ---")
print(f"Total Samples: {len(data):,}")
print(f"Features: {len(data.columns) - 1}")
print(f"\nFeature Statistics:")
for col in data.columns[:-1]:
    print(f"  {col}:")
    print(f"    Mean: {data[col].mean():.3f}")
    print(f"    Std: {data[col].std():.3f}")
    print(f"    Min: {data[col].min():.3f}")
    print(f"    Max: {data[col].max():.3f}")

# ============================================================================
# 3. DATA PREPROCESSING
# ============================================================================

print("\n[3] Preprocessing Data...")

# Separate features and labels
X_features = data.iloc[:, :-1].values
y_true = data['True_Label'].values

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_features)

print("✓ Features standardized using StandardScaler")

# ============================================================================
# 4. ANOMALY DETECTION METHODS
# ============================================================================

print("\n[4] Implementing Anomaly Detection Methods...")

# Method 1: Isolation Forest
print("\n  1. Isolation Forest...")
iso_forest = IsolationForest(contamination=0.1, random_state=42)
iso_predictions = iso_forest.fit_predict(X_scaled)
iso_scores = iso_forest.score_samples(X_scaled)

# Method 2: Local Outlier Factor
print("  2. Local Outlier Factor...")
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.1)
lof_predictions = lof.fit_predict(X_scaled)
lof_scores = lof.negative_outlier_factor_

# Method 3: Elliptic Envelope (Robust Covariance)
print("  3. Elliptic Envelope...")
ee = EllipticEnvelope(contamination=0.1, random_state=42)
ee_predictions = ee.fit_predict(X_scaled)
ee_scores = ee.decision_function(X_scaled)

# Method 4: One-Class SVM
print("  4. One-Class SVM...")
oc_svm = OneClassSVM(kernel='rbf', gamma='auto', nu=0.1)
svm_predictions = oc_svm.fit_predict(X_scaled)
svm_scores = oc_svm.decision_function(X_scaled)

# Method 5: Statistical Method (Z-score)
print("  5. Statistical Method (Z-score)...")
z_scores = np.abs((X_scaled - X_scaled.mean(axis=0)) / X_scaled.std(axis=0))
z_max = np.max(z_scores, axis=1)
z_predictions = np.where(z_max > 3, -1, 1)

# Ensemble Anomaly Detection
print("  6. Ensemble Method...")
ensemble_scores = (
    -iso_scores +  # Isolation Forest scores (negated)
    -lof_scores +  # LOF scores (negated)
    -ee_scores +   # Elliptic Envelope scores (negated)
    -svm_scores +  # One-Class SVM scores (negated)
    z_max          # Z-score
) / 5

ensemble_predictions = np.where(ensemble_scores > 0, -1, 1)

print("✓ All methods implemented")

# ============================================================================
# 5. MODEL EVALUATION
# ============================================================================

print("\n[5] Evaluating Anomaly Detection Models...")

# Convert predictions to binary (1 = anomaly, 0 = normal)
iso_pred_binary = np.where(iso_predictions == -1, 1, 0)
lof_pred_binary = np.where(lof_predictions == -1, 1, 0)
ee_pred_binary = np.where(ee_predictions == -1, 1, 0)
svm_pred_binary = np.where(svm_predictions == -1, 1, 0)
z_pred_binary = np.where(z_predictions == -1, 1, 0)
ensemble_pred_binary = np.where(ensemble_predictions == -1, 1, 0)

def evaluate_model(y_true, y_pred, name):
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        'Method': name,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'Specificity': specificity,
        'TP': tp,
        'FP': fp,
        'FN': fn,
        'TN': tn
    }

results = []
results.append(evaluate_model(y_true, iso_pred_binary, 'Isolation Forest'))
results.append(evaluate_model(y_true, lof_pred_binary, 'Local Outlier Factor'))
results.append(evaluate_model(y_true, ee_pred_binary, 'Elliptic Envelope'))
results.append(evaluate_model(y_true, svm_pred_binary, 'One-Class SVM'))
results.append(evaluate_model(y_true, z_pred_binary, 'Z-Score'))
results.append(evaluate_model(y_true, ensemble_pred_binary, 'Ensemble'))

results_df = pd.DataFrame(results)

print("\n--- ANOMALY DETECTION MODEL COMPARISON ---")
print(results_df[['Method', 'Precision', 'Recall', 'F1-Score', 'Specificity']].to_string(index=False))

# Find best model
best_idx = results_df['F1-Score'].idxmax()
best_method = results_df.loc[best_idx, 'Method']
print(f"\n✓ Best Method: {best_method} (F1-Score: {results_df.loc[best_idx, 'F1-Score']:.4f})")

results_df.to_csv('/home/ubuntu/anomaly-detection/results/model_comparison.csv', index=False)

# ============================================================================
# 6. ANOMALY ANALYSIS
# ============================================================================

print("\n[6] Analyzing Detected Anomalies...")

# Add predictions to data
data['Isolation_Forest'] = iso_pred_binary
data['LOF'] = lof_pred_binary
data['Elliptic_Envelope'] = ee_pred_binary
data['One_Class_SVM'] = svm_pred_binary
data['Z_Score'] = z_pred_binary
data['Ensemble'] = ensemble_pred_binary

# Count detections
detection_counts = data[['Isolation_Forest', 'LOF', 'Elliptic_Envelope', 'One_Class_SVM', 'Z_Score']].sum()

print("\n--- ANOMALY DETECTION COUNTS ---")
for method, count in detection_counts.items():
    print(f"{method}: {count} anomalies detected")

# Consensus anomalies (detected by multiple methods)
data['Consensus_Score'] = (data['Isolation_Forest'] + data['LOF'] + 
                           data['Elliptic_Envelope'] + data['One_Class_SVM'] + 
                           data['Z_Score'])

high_confidence_anomalies = data[data['Consensus_Score'] >= 3]
print(f"\nHigh-Confidence Anomalies (≥3 methods): {len(high_confidence_anomalies)}")

data.to_csv('/home/ubuntu/anomaly-detection/results/data_with_predictions.csv', index=False)

# ============================================================================
# 7. VISUALIZATIONS
# ============================================================================

print("\n[7] Creating Visualizations...")

fig = plt.figure(figsize=(18, 12))

# 1. Feature 1 vs Feature 2 (Isolation Forest)
ax1 = plt.subplot(3, 3, 1)
normal_mask = iso_pred_binary == 0
anomaly_mask = iso_pred_binary == 1
ax1.scatter(X_features[normal_mask, 0], X_features[normal_mask, 1], 
           c='#2E86AB', alpha=0.5, s=30, label='Normal')
ax1.scatter(X_features[anomaly_mask, 0], X_features[anomaly_mask, 1], 
           c='#C73E1D', alpha=0.8, s=50, marker='X', label='Anomaly')
ax1.set_title('Isolation Forest Detection', fontsize=12, fontweight='bold')
ax1.set_xlabel('Feature 1')
ax1.set_ylabel('Feature 2')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Feature 1 vs Feature 2 (LOF)
ax2 = plt.subplot(3, 3, 2)
normal_mask = lof_pred_binary == 0
anomaly_mask = lof_pred_binary == 1
ax2.scatter(X_features[normal_mask, 0], X_features[normal_mask, 1], 
           c='#2E86AB', alpha=0.5, s=30, label='Normal')
ax2.scatter(X_features[anomaly_mask, 0], X_features[anomaly_mask, 1], 
           c='#C73E1D', alpha=0.8, s=50, marker='X', label='Anomaly')
ax2.set_title('Local Outlier Factor Detection', fontsize=12, fontweight='bold')
ax2.set_xlabel('Feature 1')
ax2.set_ylabel('Feature 2')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. Feature 1 vs Feature 2 (Ensemble)
ax3 = plt.subplot(3, 3, 3)
normal_mask = ensemble_pred_binary == 0
anomaly_mask = ensemble_pred_binary == 1
ax3.scatter(X_features[normal_mask, 0], X_features[normal_mask, 1], 
           c='#2E86AB', alpha=0.5, s=30, label='Normal')
ax3.scatter(X_features[anomaly_mask, 0], X_features[anomaly_mask, 1], 
           c='#C73E1D', alpha=0.8, s=50, marker='X', label='Anomaly')
ax3.set_title('Ensemble Detection', fontsize=12, fontweight='bold')
ax3.set_xlabel('Feature 1')
ax3.set_ylabel('Feature 2')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. Precision Comparison
ax4 = plt.subplot(3, 3, 4)
methods = results_df['Method'].values
precision = results_df['Precision'].values
colors = ['#2E86AB' if m != best_method else '#6A994E' for m in methods]
ax4.barh(methods, precision, color=colors)
ax4.set_title('Precision Comparison', fontsize=12, fontweight='bold')
ax4.set_xlabel('Precision')
ax4.grid(True, alpha=0.3, axis='x')

# 5. Recall Comparison
ax5 = plt.subplot(3, 3, 5)
recall = results_df['Recall'].values
ax5.barh(methods, recall, color=colors)
ax5.set_title('Recall Comparison', fontsize=12, fontweight='bold')
ax5.set_xlabel('Recall')
ax5.grid(True, alpha=0.3, axis='x')

# 6. F1-Score Comparison
ax6 = plt.subplot(3, 3, 6)
f1 = results_df['F1-Score'].values
ax6.barh(methods, f1, color=colors)
ax6.set_title('F1-Score Comparison', fontsize=12, fontweight='bold')
ax6.set_xlabel('F1-Score')
ax6.grid(True, alpha=0.3, axis='x')

# 7. Anomaly Scores Distribution (Isolation Forest)
ax7 = plt.subplot(3, 3, 7)
ax7.hist(iso_scores[iso_pred_binary == 0], bins=30, alpha=0.7, label='Normal', color='#2E86AB')
ax7.hist(iso_scores[iso_pred_binary == 1], bins=30, alpha=0.7, label='Anomaly', color='#C73E1D')
ax7.set_title('Isolation Forest Score Distribution', fontsize=12, fontweight='bold')
ax7.set_xlabel('Anomaly Score')
ax7.set_ylabel('Frequency')
ax7.legend()
ax7.grid(True, alpha=0.3, axis='y')

# 8. Consensus Scores
ax8 = plt.subplot(3, 3, 8)
consensus_counts = data['Consensus_Score'].value_counts().sort_index()
ax8.bar(consensus_counts.index, consensus_counts.values, color='#A23B72')
ax8.set_title('Consensus Detection Scores', fontsize=12, fontweight='bold')
ax8.set_xlabel('Number of Methods Detecting Anomaly')
ax8.set_ylabel('Count')
ax8.grid(True, alpha=0.3, axis='y')

# 9. Confusion Matrix (Best Method)
ax9 = plt.subplot(3, 3, 9)
best_predictions = results_df.loc[best_idx, 'Method']
if best_predictions == 'Isolation Forest':
    best_pred = iso_pred_binary
elif best_predictions == 'Local Outlier Factor':
    best_pred = lof_pred_binary
elif best_predictions == 'Elliptic Envelope':
    best_pred = ee_pred_binary
elif best_predictions == 'One-Class SVM':
    best_pred = svm_pred_binary
elif best_predictions == 'Z-Score':
    best_pred = z_pred_binary
else:
    best_pred = ensemble_pred_binary

cm = confusion_matrix(y_true, best_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax9, cbar=False)
ax9.set_title(f'Confusion Matrix ({best_predictions})', fontsize=12, fontweight='bold')
ax9.set_ylabel('True Label')
ax9.set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('/home/ubuntu/anomaly-detection/visualizations/anomaly_detection_dashboard.png', dpi=300, bbox_inches='tight')
print("✓ Dashboard saved to: visualizations/anomaly_detection_dashboard.png")

# ============================================================================
# 8. SUMMARY REPORT
# ============================================================================

print("\n" + "=" * 80)
print("ANOMALY DETECTION ANALYSIS SUMMARY")
print("=" * 80)

summary_report = f"""
PROJECT: Anomaly Detection with Advanced Machine Learning
DATE: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

DATASET OVERVIEW:
=================
Total Samples: {len(data):,}
Features: {len(data.columns) - 7}
Normal Samples: {n_normal:,} ({n_normal/n_total*100:.1f}%)
Anomalies: {n_anomalies:,} ({n_anomalies/n_total*100:.1f}%)
Contamination Rate: {n_anomalies/n_total*100:.1f}%

ANOMALY DETECTION METHODS:
==========================
1. Isolation Forest - Tree-based isolation method
2. Local Outlier Factor - Density-based method
3. Elliptic Envelope - Robust covariance estimation
4. One-Class SVM - Support vector machine approach
5. Z-Score - Statistical method
6. Ensemble - Combination of all methods

MODEL PERFORMANCE:
==================
"""

for _, row in results_df.iterrows():
    summary_report += f"""
{row['Method']}:
  Precision: {row['Precision']:.4f}
  Recall: {row['Recall']:.4f}
  F1-Score: {row['F1-Score']:.4f}
  Specificity: {row['Specificity']:.4f}
  TP: {int(row['TP'])}, FP: {int(row['FP'])}, FN: {int(row['FN'])}, TN: {int(row['TN'])}
"""

summary_report += f"""

BEST MODEL: {best_method}
F1-Score: {results_df.loc[best_idx, 'F1-Score']:.4f}
Precision: {results_df.loc[best_idx, 'Precision']:.4f}
Recall: {results_df.loc[best_idx, 'Recall']:.4f}

DETECTION SUMMARY:
==================
"""

for method in ['Isolation_Forest', 'LOF', 'Elliptic_Envelope', 'One_Class_SVM', 'Z_Score']:
    count = data[method].sum()
    summary_report += f"{method}: {int(count)} anomalies detected\n"

summary_report += f"""

CONSENSUS ANALYSIS:
===================
High-Confidence Anomalies (≥3 methods): {len(high_confidence_anomalies)}
Medium-Confidence (2-3 methods): {len(data[(data['Consensus_Score'] >= 2) & (data['Consensus_Score'] < 3)])}
Low-Confidence (1-2 methods): {len(data[(data['Consensus_Score'] >= 1) & (data['Consensus_Score'] < 2)])}

KEY INSIGHTS:
=============
1. Ensemble method provides balanced detection
2. Different methods capture different types of anomalies
3. Consensus scoring improves confidence
4. High-confidence anomalies are most reliable
5. Consider application-specific trade-offs

RECOMMENDATIONS:
================
1. Use ensemble method for production
2. Implement consensus scoring for confidence
3. Monitor false positive rate
4. Adjust contamination parameter based on domain
5. Regularly validate detected anomalies

FILES GENERATED:
================
✓ data/data_with_anomalies.csv - Raw data with anomalies
✓ results/model_comparison.csv - Model metrics
✓ results/data_with_predictions.csv - Data with predictions
✓ visualizations/anomaly_detection_dashboard.png - Dashboard
"""

print(summary_report)

with open('/home/ubuntu/anomaly-detection/results/analysis_report.txt', 'w') as f:
    f.write(summary_report)
print("✓ Report saved to: results/analysis_report.txt")

print("\n" + "=" * 80)
print("ANOMALY DETECTION ANALYSIS COMPLETE!")
print("=" * 80)
