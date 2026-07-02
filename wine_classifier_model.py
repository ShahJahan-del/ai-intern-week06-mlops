import pandas as pd
import matplotlib.pyplot as plt
#%pip install seaborn
import seaborn as sns

# Loading dataset from UCI
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
df = pd.read_csv(url, sep=';')

# Checking shape
print(df.shape)
#df.head()

# 1. Data types and presence of NAs
#df.info()

# 2. Number of NAs per column
print(df.isnull().sum())

# 3. Statistics
#df.describe()

# Binary classification
df['target'] = (df['quality'] >= 6).astype(int)

# Verify classification
print(df['target'].value_counts())

# Definition of features (X) and label (y)
X = df.drop(columns=['quality', 'target'])
y = df['target']

from sklearn.model_selection import train_test_split

# Splitting 80% Train / 20% Test
# random_state=42 to have the same splitting everytime
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training size : {X_train.shape}")
print(f"Test size : {X_test.shape}")

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score

# 1. LOGISTIC REGRESSION

print("LOGISTIC REGRESSION")
# max_iter=1000 (to ensure convergence)
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train, y_train)

# Prediction on test dataset
y_pred_log = log_reg.predict(X_test)

# Show evaluation metrics
print(classification_report(y_test, y_pred_log))
print("-" * 40)


# 2. DECISION TREE

print("\nDECISION TREE")
# random_state (to ensure reproduceability of the tree structure)
dec_tree = DecisionTreeClassifier(random_state=42)
dec_tree.fit(X_train, y_train)

# Prediction on test dataset
y_pred_tree = dec_tree.predict(X_test)

# Show evaluation metrics
print(classification_report(y_test, y_pred_tree))
print("-" * 40)

from sklearn.model_selection import cross_val_score
import numpy as np

# 1. Cross-Validation for Logistic Regression
log_reg_cv = cross_val_score(LogisticRegression(max_iter=1000, random_state=42), X, y, cv=5, scoring='f1')

print("CROSS-VALIDATION : LOGISTIC REGRESSION")
print(f"5-fold scores : {log_reg_cv}")
print(f"F1-scores mean : {log_reg_cv.mean():.3f}")
print(f"Variance : {log_reg_cv.std():.3f}")
print("-" * 45)

# 2. Cross-Validation for Decision Tree
tree_cv = cross_val_score(DecisionTreeClassifier(random_state=42), X, y, cv=5, scoring='f1')

print("\nCROSS-VALIDATION : DECISION TREE")
print(f"5-fold scores : {tree_cv}")
print(f"F1-scores mean : {tree_cv.mean():.3f}")
print(f"Variance : {tree_cv.std():.3f}")
print("-" * 45)

from sklearn.metrics import classification_report

# 1. Probability of being a "good wine" (class 1)
# .predict_proba() returns [probability_class_0, probability_class_1]
y_probabilities = log_reg.predict_proba(X_test)[:, 1]

# 2. Testing different thresholds
thresholds = [0.3, 0.5, 0.7]

for t in thresholds:
    print(f"Threshold : {t}")

    # Si la probabilité est >= t, on prédit 1, sinon 0
    y_pred_custom = (y_probabilities >= t).astype(int)

    # Affichage du rapport de classification
    print(classification_report(y_test, y_pred_custom, target_names=['Poor (0)', 'Good (1)']))

import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, roc_auc_score

# 1. Calculate AUC (Area Under the Curve)
y_probabilities = log_reg.predict_proba(X_test)[:, 1]
auc_score = roc_auc_score(y_test, y_probabilities)

# 2. Configuration of the drawing area (2 graphs side by side)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Graph 1 : ROC curve
RocCurveDisplay.from_estimator(log_reg, X_test, y_test, ax=ax1, color="darkorange")
ax1.plot([0, 1], [0, 1], color="navy", linestyle="--")  # random reference line
ax1.set_title(f"ROC curve (AUC = {auc_score:.3f})")
ax1.set_xlabel("FPR")
ax1.set_ylabel("TPR")
ax1.grid(True)

# Graph 2 : Precision-Recall curve
PrecisionRecallDisplay.from_estimator(log_reg, X_test, y_test, ax=ax2, color="green")
ax2.set_title("Precision-Recall curve")
ax2.set_xlabel("Recall")
ax2.set_ylabel("Precision")
ax2.grid(True)

plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, roc_auc_score

# 1. Calculate probabilities for both models
log_reg_probs = log_reg.predict_proba(X_test)[:, 1]
dec_tree_probs = dec_tree.predict_proba(X_test)[:, 1]

# 2. Calculate AUC scores
log_reg_auc = roc_auc_score(y_test, log_reg_probs)
dec_tree_auc = roc_auc_score(y_test, dec_tree_probs)

# 3. Configuration of the drawing area (2 graphs)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Graph 1 : Comparison of ROC curves
RocCurveDisplay.from_estimator(log_reg, X_test, y_test, ax=ax1, color="blue", name=f"Logistic Regression (AUC = {log_reg_auc:.3f})")
RocCurveDisplay.from_estimator(dec_tree, X_test, y_test, ax=ax1, color="red", name=f"Decision Tree (AUC = {dec_tree_auc:.3f})")
ax1.plot([0, 1], [0, 1], color="black", linestyle="--", label="Random")
ax1.set_title("Comparison of ROC curves")
ax1.set_xlabel("FPR")
ax1.set_ylabel("TPR")
ax1.legend()
ax1.grid(True)

# Graph 2 : Comparison of Precision-Recall curves
PrecisionRecallDisplay.from_estimator(log_reg, X_test, y_test, ax=ax2, color="blue", name="Logistic Regression")
PrecisionRecallDisplay.from_estimator(dec_tree, X_test, y_test, ax=ax2, color="red", name="Decision Tree")
ax2.set_title("Comparison of Precision-Recall curves")
ax2.set_xlabel("Recall")
ax2.set_ylabel("Precision")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
# Save file as png
plt.savefig("model_comparison.png", dpi=300)
print("SUCCESS: file saved as 'model_comparison.png'")
#plt.show()