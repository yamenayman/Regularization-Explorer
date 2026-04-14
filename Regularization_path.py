import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('telecom_churn.csv')

df = pd.get_dummies(df, drop_first=True)

target_col = [col for col in df.columns if 'churn' in col.lower()][0]
X = df.drop(target_col, axis=1)
y = df[target_col]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
feature_names = X.columns

C_values = np.logspace(-3, 2, 20)

coefs_l1 = []
coefs_l2 = []

print("Training models, please wait...")

for c in C_values:
    model_l1 = LogisticRegression(penalty='l1', C=c, solver='liblinear', random_state=42, max_iter=1000)
    model_l1.fit(X_scaled, y)
    coefs_l1.append(model_l1.coef_[0])
    
    model_l2 = LogisticRegression(penalty='l2', C=c, solver='liblinear', random_state=42, max_iter=1000)
    model_l2.fit(X_scaled, y)
    coefs_l2.append(model_l2.coef_[0])

coefs_l1 = np.array(coefs_l1)
coefs_l2 = np.array(coefs_l2)


fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
colors = plt.cm.tab20(np.linspace(0, 1, len(feature_names)))

for i, feature in enumerate(feature_names):
    axes[0].plot(C_values, coefs_l1[:, i], label=feature if i < 10 else "", color=colors[i])
axes[0].set_xscale('log')
axes[0].set_title('L1 Regularization (Lasso) Path')
axes[0].set_xlabel('C (Inverse of Regularization Strength)')
axes[0].set_ylabel('Coefficient Value')
axes[0].invert_xaxis()
axes[0].grid(True, which="both", ls="--", alpha=0.5)

for i, feature in enumerate(feature_names):
    axes[1].plot(C_values, coefs_l2[:, i], label=feature if i < 10 else "", color=colors[i])
axes[1].set_xscale('log')
axes[1].set_title('L2 Regularization (Ridge) Path')
axes[1].set_xlabel('C (Inverse of Regularization Strength)')
axes[1].invert_xaxis()
axes[1].grid(True, which="both", ls="--", alpha=0.5)

plt.tight_layout()
plt.show()