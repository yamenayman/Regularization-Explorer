import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# 1. Load Data
def load_data(path):
    df = pd.read_csv(path)
    return df


# 2. Preprocess Data
def preprocess_data(df):
    if df["churned"].dtype == "object":
        y = df["churned"].map({"Yes": 1, "No": 0})
    else:
        y = df["churned"]

    # Drop ID column
    df = df.drop(columns=["customer_id"])

    # Features
    X = df.drop(columns=["churned"])

    # One-hot encoding
    X = pd.get_dummies(X, drop_first=True)

    feature_names = X.columns

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, feature_names


# 3. Generate C values
def generate_C_values():
    return np.logspace(-3, 2, 20)


# 4. Train Models
def train_models(X, y, C_values):
    l1_coefs = []
    l2_coefs = []

    for C in C_values:
        #  L1
        l1_model = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=1.0,
            max_iter=5000,
            C=C,
            random_state=42
        )
        l1_model.fit(X, y)
        l1_coefs.append(l1_model.coef_[0])

        #  L2
        l2_model = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.0,
            max_iter=5000,
            C=C,
            random_state=42
        )
        l2_model.fit(X, y)
        l2_coefs.append(l2_model.coef_[0])

    return np.array(l1_coefs), np.array(l2_coefs)


# 5. Analyze L1 Sparsity
def find_zeroed_features(l1_coefs, C_values, feature_names):
    print("Features driven to zero under L1:\n")

    zero_threshold = 1e-4
    results = []

    for i, feature in enumerate(feature_names):
        coef_path = l1_coefs[:, i]
        zero_indices = np.where(np.abs(coef_path) < zero_threshold)[0]

        if len(zero_indices) > 0:
            first_zero_C = C_values[zero_indices[0]]
            results.append((feature, first_zero_C))
            print(f"{feature} → goes to ~0 at C ≈ {first_zero_C:.4f}")

    return results


# 6. Plot Results
def plot_regularization_paths(C_values, l1_coefs, l2_coefs, feature_names):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # L1 plot
    for i in range(len(feature_names)):
        axes[0].plot(C_values, l1_coefs[:, i], alpha=0.6)

    axes[0].set_xscale("log")
    axes[0].set_title("L1 Regularization Path")
    axes[0].set_xlabel("C")
    axes[0].set_ylabel("Coefficient")
    axes[0].axhline(0, linestyle="--")

    # L2 plot
    for i in range(len(feature_names)):
        axes[1].plot(C_values, l2_coefs[:, i], alpha=0.6)

    axes[1].set_xscale("log")
    axes[1].set_title("L2 Regularization Path")
    axes[1].set_xlabel("C")
    axes[1].set_ylabel("Coefficient")
    axes[1].axhline(0, linestyle="--")

    plt.tight_layout()
    plt.savefig("plot.png", dpi=300)
    plt.show()

    print("\nPlot saved as plot.png")



# 7. Top Features (Optional Insight)
def print_top_features(l2_coefs, feature_names):
    mean_abs = np.mean(np.abs(l2_coefs), axis=0)
    top_idx = np.argsort(mean_abs)[-5:]

    print("\nTop 5 important features (L2):")
    for idx in reversed(top_idx):
        print(f"- {feature_names[idx]}")


# 8. Main Function
def main():
    # Load
    df = load_data("data/telecom_churn.csv")

    # Preprocess
    X, y, feature_names = preprocess_data(df)

    # C values
    C_values = generate_C_values()

    # Train
    l1_coefs, l2_coefs = train_models(X, y, C_values)

    # Analyze
    find_zeroed_features(l1_coefs, C_values, feature_names)

    # Plot
    plot_regularization_paths(C_values, l1_coefs, l2_coefs, feature_names)

    # Insights
    print_top_features(l2_coefs, feature_names)


if __name__ == "__main__":
    main()