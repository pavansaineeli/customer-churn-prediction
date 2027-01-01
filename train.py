"""Train and compare churn models, then save the best one."""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(path="data/telco.csv"):
    df = pd.read_csv(path)
    # New customers have a blank TotalCharges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    y = (df.pop("Churn") == "Yes").astype(int)
    return df.drop(columns="customerID"), y


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    num = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    cat = [c for c in X.columns if c not in num]
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=42),
    }
    pipes = {n: Pipeline([("prep", prep), ("model", m)]) for n, m in models.items()}
    # Choose the model by cross-validation on training data only
    scores = {n: cross_val_score(p, X_train, y_train, cv=5, scoring="roc_auc").mean()
              for n, p in pipes.items()}
    for name, score in scores.items():
        print(f"{name}: CV ROC-AUC = {score:.3f}")

    best_name = max(scores, key=scores.get)
    best = pipes[best_name].fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    print(f"\nBest: {best_name}\nTest ROC-AUC = {roc_auc_score(y_test, proba):.3f}")
    print(classification_report(y_test, best.predict(X_test), target_names=["Stay", "Churn"]))
    joblib.dump(best, "model.joblib")


if __name__ == "__main__":
    main()
