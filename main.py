import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "returns_sustainability_dataset.csv"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
DASHBOARD_PATH = BASE_DIR / "dashboard" / "dashboard_data.json"

TARGET = "Return_Status"
POSITIVE_LABEL = "Returned"
LEAKAGE_COLUMNS = [
    "Return_Reason",
    "Days_to_Return",
    "Return_Cost",
    "Profit_Loss",
    "CO2_Saved",
    "Waste_Avoided",
]
REDUNDANT_COLUMNS = ["CO2_Emissions", "Packaging_Waste"]
IDENTIFIER_COLUMNS = ["Order_ID", "Product_ID", "User_ID", "User_Location"]

CATEGORICAL_FEATURES = ["Product_Category", "Shipping_Method", "Payment_Method", "User_Gender"]
NUMERIC_FEATURES = [
    "Product_Price",
    "Order_Quantity",
    "Discount_Applied",
    "Order_Value",
    "Discount_Amount",
    "Price_vs_Category_Median",
    "User_Age",
    "Order_Month",
    "Order_DayOfWeek",
    "User_Prior_Orders",
    "User_Prior_Returns",
    "User_Prior_Return_Rate",
    "User_Avg_Prior_Spend",
    "User_Days_Since_Last_Order",
    "Order_Value_vs_User_Avg",
    "Product_Prior_Orders",
    "Product_Prior_Return_Rate",
]

MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 5,
    "min_samples_leaf": 40,
    "class_weight": "balanced_subsample",
    "random_state": 42,
    "n_jobs": -1,
}
TRAIN_FRACTION = 0.8
SMOOTHING_STRENGTH = 5
RANDOM_STATE = 42


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def load_data(path):
    return pd.read_csv(path)


def inspect_data(df):
    section("1. DATASET INSPECTION")

    print("\n--- Shape ---")
    print(f"Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")

    print("\n--- Info ---")
    df.info()

    print("\n--- Head (first 5 rows) ---")
    print(df.head().to_string())

    print("\n--- Missing values per column ---")
    missing = df.isna().sum()
    print(missing.to_string())
    print(f"Total missing values: {int(missing.sum())}")

    print("\n--- Duplicates ---")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")
    print(f"Duplicate Order_ID values: {int(df['Order_ID'].duplicated().sum())}")

    print("\n--- Class balance (Return_Status) ---")
    counts = df[TARGET].value_counts()
    shares = df[TARGET].value_counts(normalize=True).mul(100).round(2)
    print(pd.DataFrame({"count": counts, "percent": shares}).to_string())

    print("\n--- Return_Reason distribution ---")
    print(df["Return_Reason"].value_counts().to_string())

    print("\n--- Summary statistics (numeric) ---")
    print(df.describe().T.round(3).to_string())

    print("\n--- Summary statistics (categorical) ---")
    print(df.describe(include=["object", "string"]).T.to_string())


def validate_data(df):
    section("1b. ANOMALY CHECKS")
    expected_value = df["Product_Price"] * df["Order_Quantity"] * (1 - df["Discount_Applied"] / 100)
    returned = df[TARGET] == POSITIVE_LABEL
    checks = {
        "Non-positive Product_Price": int((df["Product_Price"] <= 0).sum()),
        "Non-positive Order_Quantity": int((df["Order_Quantity"] <= 0).sum()),
        "Discount_Applied outside 0-100": int((~df["Discount_Applied"].between(0, 100)).sum()),
        "User_Age outside 16-100": int((~df["User_Age"].between(16, 100)).sum()),
        "Order_Value inconsistent with price x qty x discount": int(((df["Order_Value"] - expected_value).abs() > 0.01).sum()),
        "Returned but Return_Reason is 'No Return'": int((returned & (df["Return_Reason"] == "No Return")).sum()),
        "Not returned but has a Return_Reason": int((~returned & (df["Return_Reason"] != "No Return")).sum()),
        "Not returned but Days_to_Return > 0": int((~returned & (df["Days_to_Return"] > 0)).sum()),
        "Rows with negative Profit_Loss (informational)": int((df["Profit_Loss"] < 0).sum()),
    }
    for name, count in checks.items():
        print(f"{name}: {count}")

    ages_per_user = df.groupby("User_ID")["User_Age"].nunique()
    categories_per_product = df.groupby("Product_ID")["Product_Category"].nunique()
    print(f"Users recorded with more than one age: {int((ages_per_user > 1).sum())}")
    print(f"Products recorded under more than one category: {int((categories_per_product > 1).sum())}")
    print("Handling: row-level age and category are used as recorded; IDs are only used to build history.")


def clean_data(df):
    df = df.drop_duplicates().copy()
    for column in df.select_dtypes(include=["object", "string"]).columns:
        df[column] = df[column].str.strip()
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    df = df.dropna(subset=["Order_Date", TARGET])
    df = df[(df["Product_Price"] > 0) & (df["Order_Quantity"] > 0)]
    df["Return_Flag"] = (df[TARGET] == POSITIVE_LABEL).astype(int)
    df = df.sort_values(["Order_Date", "Order_ID"]).reset_index(drop=True)
    return df


def add_history_features(df, key, prefix):
    daily = df.groupby([key, "Order_Date"]).agg(
        orders=("Return_Flag", "size"),
        returns=("Return_Flag", "sum"),
        spend=("Order_Value", "sum"),
    )
    prior = daily.groupby(level=0).cumsum() - daily
    prior.columns = [f"{prefix}_Prior_Orders", f"{prefix}_Prior_Returns", f"{prefix}_Prior_Spend"]
    return df.merge(prior.reset_index(), on=[key, "Order_Date"], how="left")


def smoothed_rate(returns, orders, prior_rate):
    return (returns + SMOOTHING_STRENGTH * prior_rate) / (orders + SMOOTHING_STRENGTH)


def engineer_features(df, prior_rate):
    df = add_history_features(df, "User_ID", "User")
    df = add_history_features(df, "Product_ID", "Product")

    df["User_Prior_Return_Rate"] = smoothed_rate(df["User_Prior_Returns"], df["User_Prior_Orders"], prior_rate)
    df["Product_Prior_Return_Rate"] = smoothed_rate(df["Product_Prior_Returns"], df["Product_Prior_Orders"], prior_rate)

    has_history = df["User_Prior_Orders"] > 0
    df["User_Avg_Prior_Spend"] = np.where(has_history, df["User_Prior_Spend"] / df["User_Prior_Orders"].clip(lower=1), 0.0)
    df["Order_Value_vs_User_Avg"] = np.where(has_history, df["Order_Value"] / df["User_Avg_Prior_Spend"].replace(0, np.nan), 1.0)
    df["Order_Value_vs_User_Avg"] = df["Order_Value_vs_User_Avg"].fillna(1.0)

    previous_order = df.groupby("User_ID")["Order_Date"].shift()
    df["User_Days_Since_Last_Order"] = (df["Order_Date"] - previous_order).dt.days.fillna(-1)

    df["Discount_Amount"] = df["Product_Price"] * df["Order_Quantity"] * df["Discount_Applied"] / 100
    category_median = df.groupby("Product_Category")["Product_Price"].transform("median")
    df["Price_vs_Category_Median"] = df["Product_Price"] / category_median
    df["Order_Month"] = df["Order_Date"].dt.month
    df["Order_DayOfWeek"] = df["Order_Date"].dt.dayofweek
    return df


def chronological_split(df):
    cutoff = int(len(df) * TRAIN_FRACTION)
    return df.iloc[:cutoff].copy(), df.iloc[cutoff:].copy()


def build_model():
    preprocessor = ColumnTransformer(
        transformers=[("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    classifier = RandomForestClassifier(**MODEL_PARAMS)
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "baseline_accuracy": 1 - y_test.mean(),
    }

    section("3. MODEL EVALUATION (hold-out: most recent 20% of orders)")
    labels = ["Not Returned", "Returned"]
    print("\n--- Confusion Matrix (rows = actual, columns = predicted) ---")
    print(pd.DataFrame(matrix, index=[f"Actual {l}" for l in labels], columns=[f"Pred {l}" for l in labels]).to_string())
    print(f"\nAccuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-Score : {metrics['f1']:.4f}")
    print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"Majority-class baseline accuracy: {metrics['baseline_accuracy']:.4f}")
    print("\n--- Classification report ---")
    print(classification_report(y_test, predictions, target_names=labels, zero_division=0))
    return metrics, matrix


def compute_importances(model, X_test, y_test):
    names = model.named_steps["preprocessor"].get_feature_names_out()
    impurity = pd.Series(model.named_steps["classifier"].feature_importances_, index=names).sort_values(ascending=False)

    result = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1
    )
    permutation = pd.DataFrame(
        {"feature": X_test.columns, "importance": result.importances_mean, "std": result.importances_std}
    ).sort_values("importance", ascending=False)

    print("\n--- Feature importance (Random Forest, impurity-based, top 15) ---")
    print(impurity.head(15).round(4).to_string())
    print("\n--- Permutation importance on test set (drop in ROC-AUC, top 10) ---")
    print(permutation.head(10).round(4).to_string(index=False))
    return impurity, permutation


def save_figures(df, matrix, impurity):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(data=df, x=TARGET, order=["Not Returned", "Returned"], ax=ax, color="#4C78A8")
    ax.set_title("Class Balance")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_balance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Returned", "Returned"],
        yticklabels=["Not Returned", "Returned"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    rates = df.groupby("Product_Category")["Return_Flag"].mean().sort_values(ascending=False).mul(100)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=rates.values, y=rates.index, ax=ax, color="#F58518")
    ax.set_xlabel("Return rate (%)")
    ax.set_ylabel("")
    ax.set_title("Return Rate by Product Category")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "return_rate_by_category.png", dpi=150)
    plt.close(fig)

    top = impurity.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values, color="#54A24B")
    ax.set_title("Top Feature Importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    print(f"\nFigures saved to: {FIGURES_DIR}")


def segment_table(df, column):
    grouped = df.groupby(column, observed=True)["Return_Flag"].agg(orders="size", returned="sum")
    grouped["return_rate"] = grouped["returned"] / grouped["orders"] * 100
    grouped = grouped.sort_values("return_rate", ascending=False)
    return [
        {
            "label": str(label),
            "orders": int(row.orders),
            "returned": int(row.returned),
            "return_rate": round(float(row.return_rate), 2),
        }
        for label, row in grouped.iterrows()
    ]


def ordered_segment_table(df, column, order):
    table = {row["label"]: row for row in segment_table(df, column)}
    return [table[label] for label in order if label in table]


def reason_counts(df):
    returned = df[df["Return_Flag"] == 1]
    reasons = sorted(returned["Return_Reason"].unique())
    payload = {}
    for scope in ["All"] + sorted(df["Product_Category"].unique()):
        subset = returned if scope == "All" else returned[returned["Product_Category"] == scope]
        counts = subset["Return_Reason"].value_counts().reindex(reasons, fill_value=0)
        total = int(counts.sum())
        payload[scope] = [
            {
                "reason": reason,
                "count": int(count),
                "share": round(float(count / total * 100), 2) if total else 0.0,
            }
            for reason, count in counts.sort_values(ascending=False).items()
        ]
    return payload


def build_methodology(df, train, test, metrics, feature_count):
    return [
        {
            "title": "Dataset",
            "points": [
                f"{len(df):,} orders, {df['User_ID'].nunique():,} customers, {df['Product_ID'].nunique()} products.",
                f"Orders span {df['Order_Date'].min().date()} to {df['Order_Date'].max().date()}.",
                f"Target Return_Status is imbalanced: {df['Return_Flag'].mean() * 100:.1f}% of orders were returned.",
                "No missing values or duplicate rows were found.",
            ],
        },
        {
            "title": "Preprocessing",
            "points": [
                "Dates parsed and orders sorted chronologically.",
                "Order_Value verified against price, quantity and discount.",
                "Categorical fields one-hot encoded inside the model pipeline.",
                "Scaling skipped because tree-based models do not need it.",
            ],
        },
        {
            "title": "Feature Engineering",
            "points": [
                "Customer history: prior orders, prior returns, smoothed return rate, average prior spend, days since last order.",
                "Product history: prior orders and smoothed return rate.",
                "Product attributes: price versus category median, discount amount.",
                "Order timing: month and day of week.",
            ],
        },
        {
            "title": "Leakage Control",
            "points": [
                "Excluded post-return fields: " + ", ".join(LEAKAGE_COLUMNS) + ".",
                "History features only use orders from strictly earlier dates.",
                "Training uses the oldest 80% of orders; testing uses the newest 20%.",
                "Identifiers are used only to build history, never as raw features.",
            ],
        },
        {
            "title": "Model",
            "points": [
                f"Random Forest with {MODEL_PARAMS['n_estimators']} trees, max depth {MODEL_PARAMS['max_depth']}, min leaf size {MODEL_PARAMS['min_samples_leaf']} and balanced class weights on {feature_count} encoded features.",
                f"Train size {len(train):,}; test size {len(test):,}.",
                f"Majority-class baseline accuracy is {metrics['baseline_accuracy'] * 100:.1f}%.",
                f"ROC-AUC of {metrics['roc_auc']:.3f} (0.5 is random guessing) shows how little signal the features carry.",
                "Balanced class weights trade overall accuracy for better recall on returned orders.",
            ],
        },
    ]


def build_dashboard_payload(df, raw_column_count, train, test, metrics, matrix, impurity, permutation, feature_count):
    age_bins = [17, 25, 35, 45, 55, 65]
    age_labels = ["18-25", "26-35", "36-45", "46-55", "56-65"]
    discount_bins = [-0.01, 10, 20, 30, 40, 50]
    discount_labels = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%"]

    working = df.copy()
    working["Age_Group"] = pd.cut(working["User_Age"], bins=age_bins, labels=age_labels)
    working["Discount_Band"] = pd.cut(working["Discount_Applied"], bins=discount_bins, labels=discount_labels)

    returned = working[working["Return_Flag"] == 1]
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())

    return {
        "overview": {
            "total_orders": int(len(df)),
            "total_columns": int(raw_column_count),
            "customers": int(df["User_ID"].nunique()),
            "products": int(df["Product_ID"].nunique()),
            "returned_orders": int(df["Return_Flag"].sum()),
            "not_returned_orders": int((1 - df["Return_Flag"]).sum()),
            "return_rate": round(float(df["Return_Flag"].mean() * 100), 2),
            "date_start": str(df["Order_Date"].min().date()),
            "date_end": str(df["Order_Date"].max().date()),
            "total_return_cost": float(returned["Return_Cost"].sum()),
            "avg_days_to_return": round(float(returned["Days_to_Return"].mean()), 1),
        },
        "model": {
            "name": "Random Forest Classifier",
            "accuracy": round(float(metrics["accuracy"]) * 100, 2),
            "precision": round(float(metrics["precision"]) * 100, 2),
            "recall": round(float(metrics["recall"]) * 100, 2),
            "f1": round(float(metrics["f1"]) * 100, 2),
            "roc_auc": round(float(metrics["roc_auc"]), 4),
            "baseline_accuracy": round(float(metrics["baseline_accuracy"]) * 100, 2),
            "train_size": int(len(train)),
            "test_size": int(len(test)),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        },
        "segments": {
            "Product_Category": segment_table(working, "Product_Category"),
            "Shipping_Method": segment_table(working, "Shipping_Method"),
            "Payment_Method": segment_table(working, "Payment_Method"),
            "Discount_Band": ordered_segment_table(working, "Discount_Band", discount_labels),
            "Age_Group": ordered_segment_table(working, "Age_Group", age_labels),
        },
        "return_reasons": reason_counts(working),
        "feature_importance": {
            "model": [
                {"feature": name, "importance": round(float(value), 5)}
                for name, value in impurity.head(15).items()
            ],
            "permutation": [
                {
                    "feature": row.feature,
                    "importance": round(float(row.importance), 5),
                    "std": round(float(row.std), 5),
                }
                for row in permutation.head(15).itertuples()
            ],
        },
        "methodology": build_methodology(df, train, test, metrics, feature_count),
    }


def export_dashboard(payload):
    DASHBOARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DASHBOARD_PATH, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"\nDashboard data saved to: {DASHBOARD_PATH}")


def main():
    raw = load_data(DATA_PATH)
    inspect_data(raw)
    validate_data(raw)

    df = clean_data(raw)

    section("2. PREPROCESSING & FEATURE ENGINEERING")
    train_rows, _ = chronological_split(df)
    prior_rate = train_rows["Return_Flag"].mean()
    df = engineer_features(df, prior_rate)
    train, test = chronological_split(df)

    print(f"Rows after cleaning: {len(df)}")
    print(f"Excluded as post-return leakage: {LEAKAGE_COLUMNS}")
    print(f"Excluded as redundant or identifier columns: {REDUNDANT_COLUMNS + IDENTIFIER_COLUMNS}")
    print(f"Categorical features ({len(CATEGORICAL_FEATURES)}): {CATEGORICAL_FEATURES}")
    print(f"Numeric features ({len(NUMERIC_FEATURES)}): {NUMERIC_FEATURES}")
    print(f"Train: {train['Order_Date'].min().date()} to {train['Order_Date'].max().date()} | return rate {train['Return_Flag'].mean():.3f}")
    print(f"Test : {test['Order_Date'].min().date()} to {test['Order_Date'].max().date()} | return rate {test['Return_Flag'].mean():.3f}")

    feature_columns = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    X_train, y_train = train[feature_columns], train["Return_Flag"]
    X_test, y_test = test[feature_columns], test["Return_Flag"]

    model = build_model()
    model.fit(X_train, y_train)
    feature_count = len(model.named_steps["preprocessor"].get_feature_names_out())

    metrics, matrix = evaluate_model(model, X_test, y_test)
    impurity, permutation = compute_importances(model, X_test, y_test)

    save_figures(df, matrix, impurity)
    payload = build_dashboard_payload(df, raw.shape[1], train, test, metrics, matrix, impurity, permutation, feature_count)
    export_dashboard(payload)


if __name__ == "__main__":
    main()
