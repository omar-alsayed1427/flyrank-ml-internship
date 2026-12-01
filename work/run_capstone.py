"""Run the FlyRank refresh-priority experiment and export aggregate results."""

import argparse
import json
import os
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MIN_IMPRESSIONS = 100
DECLINE_FRACTION = 0.25
BUDGETS = (20, 50, 100, 250, 500)
WAREHOUSE = "hf://datasets/FlyRank/internship-warehouse"


def load_warehouse():
    import duckdb
    from huggingface_hub import get_token

    local_folder = os.getenv("FLYRANK_WAREHOUSE_DIR")
    if local_folder:
        data = Path(local_folder)
        fact_file = str(data / "april-2026.parquet")
        client_file = str(data / "dim_clients.parquet")
    else:
        fact_file = f"{WAREHOUSE}/fact_content_daily_performance/month=2026-04/data_0.parquet"
        client_file = f"{WAREHOUSE}/dim_clients.parquet"
    with duckdb.connect() as connection:
        if not local_folder:
            token = get_token()
            if not token:
                raise RuntimeError("Sign in with `hf auth login` or configure HF_TOKEN in Colab Secrets.")
            connection.execute("CREATE SECRET flyrank_hf (TYPE huggingface, TOKEN ?)", [token])
        connection.execute("SET VARIABLE fact_files = ?", [[fact_file]])
        connection.execute("SET VARIABLE client_files = ?", [[client_file]])
        return connection.execute(Path(__file__).with_name("capstone_warehouse.sql").read_text()).df()


def load_starter():
    columns = {
        "client_id": "client_id", "content_id": "content_id",
        "impressions_prev_30d": "prior_impressions", "clicks_prev_30d": "prior_clicks",
        "impressions_last_30d": "outcome_impressions",
    }
    frame = pd.read_csv(ROOT / "data/raw/content_refresh_anonymized.csv", usecols=list(columns))
    return frame.rename(columns=columns).assign(cohort="starter")


def split_and_features(raw, source):
    frame = raw.loc[raw.prior_impressions >= MIN_IMPRESSIONS].copy().reset_index(drop=True)
    if frame.duplicated(["cohort", "client_id", "content_id"]).any():
        raise ValueError("Expected one row per client, page and cohort.")
    frame["declined"] = (frame.outcome_impressions <= (1 - DECLINE_FRACTION) * frame.prior_impressions).astype(int)
    frame["log_impressions"] = np.log1p(frame.prior_impressions)
    frame["prior_ctr_pct"] = 100 * frame.prior_clicks / frame.prior_impressions
    features = ["log_impressions", "prior_ctr_pct"]
    if source == "warehouse":
        features.append("prior_position")
    target_cohort = "holdout" if source == "warehouse" else "starter"
    test_candidates = frame.loc[frame.cohort == target_cohort]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    _, test_rows = next(splitter.split(test_candidates, groups=test_candidates.client_id))
    test = test_candidates.iloc[test_rows].copy()
    development_cohort = "develop" if source == "warehouse" else "starter"
    train = frame.loc[(frame.cohort == development_cohort) & ~frame.client_id.isin(test.client_id)].copy()
    if set(train.client_id) & set(test.client_id):
        raise ValueError("Client overlap between development and evaluation.")
    smaller_split = min(train.declined.nunique(), test.declined.nunique())
    if smaller_split < 2 or len(test) < max(BUDGETS):
        raise ValueError("Both classes and enough eligible holdout pages are required.")
    return train, test, features


def score_rule(frame):
    volume = frame.log_impressions
    # One fixed sub-1% CTR threshold, tapering to zero above 1%.
    low_ctr = (1 - frame.prior_ctr_pct).clip(lower=0, upper=1)
    if "prior_position" in frame:
        visible = frame.prior_position.between(1, 20).astype(float)
        return volume * (1 + visible * low_ctr)
    return volume * (1 + low_ctr)


def ranked(frame, scores):
    return frame.assign(score=np.asarray(scores)).sort_values("score", ascending=False, kind="stable")


def measure(frame, scores):
    order = ranked(frame, scores)
    metrics = {
        "average_precision": float(average_precision_score(frame.declined, scores)),
        "roc_auc": float(roc_auc_score(frame.declined, scores)),
        "precision_at": {},
        "recall_at": {},
    }
    for budget in BUDGETS:
        hits = int(order.head(budget).declined.sum())
        metrics["precision_at"][str(budget)] = hits / budget
        metrics["recall_at"][str(budget)] = hits / int(frame.declined.sum())
    return metrics


def build_queue(frame, scores):
    order = ranked(frame, scores)
    near_top = order.get("prior_position", pd.Series(np.nan, index=order.index)).between(1, 20)
    low_ctr = order.prior_ctr_pct < 1
    high_volume = order.prior_impressions >= 1000
    order["reason_code"] = np.select(
        [low_ctr & near_top, high_volume, low_ctr],
        ["LOW_CTR_VISIBLE", "HIGH_EXPOSURE", "LOW_CTR"],
        default="MODEL_RISK",
    )
    order["action"] = order.reason_code.map({
        "LOW_CTR_VISIBLE": "Review title, snippet and intent",
        "HIGH_EXPOSURE": "Review ranking, demand and content freshness",
        "LOW_CTR": "Check query intent and result presentation",
        "MODEL_RISK": "Monitor and verify the search trend",
    })
    order["evidence"] = np.where(high_volume, "higher exposure", "moderate exposure")
    order.insert(0, "rank", np.arange(1, len(order) + 1))
    return order


def summarize_top20(queue):
    top = queue.head(20)
    return [
        {"reason": reason, "action": rows.action.iloc[0], "count": len(rows),
         "observed_declines": int(rows.declined.sum())}
        for reason, rows in top.groupby("reason_code", sort=False)
    ]


def plot_results(test, baseline, model, base_rate, results, destination):
    style = {"Rule baseline": "#64748b", "Selected model": "#0f766e"}
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    for label, scores in (("Rule baseline", baseline), ("Selected model", model)):
        precision, recall, _ = precision_recall_curve(test.declined, scores)
        ax.step(recall, precision, where="post", color=style[label], label=label, linewidth=2)
    ax.axhline(base_rate, linestyle="--", linewidth=1.4, color="#b45309", label="Holdout prevalence")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="best", frameon=False)
    ax.grid(alpha=0.18)
    fig.savefig(destination / "precision-recall.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    for label, key in (("Rule baseline", "baseline"), ("Selected model", "model")):
        values = [results[key]["precision_at"][str(k)] for k in BUDGETS]
        ax.plot(BUDGETS, values, marker="o", linewidth=2, label=label, color=style[label])
    ax.axhline(base_rate, linestyle="--", linewidth=1.4, color="#b45309", label="Holdout prevalence")
    ax.set(xlabel="Number of pages reviewed", ylabel="Precision at review budget", ylim=(0, 1))
    ax.set_xscale("log")
    ax.set_xticks(BUDGETS, labels=[str(k) for k in BUDGETS])
    ax.legend(loc="best", frameon=False)
    ax.grid(alpha=0.18)
    fig.savefig(destination / "review-budgets.png", dpi=150)
    plt.close(fig)


def run(source, output, private_queue=None):
    raw = load_warehouse() if source == "warehouse" else load_starter()
    train, test, features = split_and_features(raw, source)
    candidates = {
        "Logistic regression": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                             StandardScaler(), LogisticRegression(random_state=SEED)),
        "Histogram gradient boosting": HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, min_samples_leaf=40, early_stopping=False, random_state=SEED),
    }
    folds = GroupKFold(n_splits=5)
    validation = {
        name: float(cross_val_score(estimator, train[features], train.declined,
                                   groups=train.client_id, cv=folds, scoring="average_precision").mean())
        for name, estimator in candidates.items()
    }
    selected = max(validation, key=validation.get)
    estimator = candidates[selected].fit(train[features], train.declined)
    model = estimator.predict_proba(test[features])[:, 1]
    baseline = score_rule(test)
    model_queue = build_queue(test, model)
    baseline_metrics, model_metrics = measure(test, baseline), measure(test, model)
    scored = test.assign(rule_score=baseline.to_numpy(), model_score=model)
    client_checks = [rows for _, rows in scored.groupby("client_id") if rows.declined.nunique() == 2]
    macro_ap = {
        label: float(np.mean([average_precision_score(rows.declined, rows[column]) for rows in client_checks]))
        for label, column in (("baseline", "rule_score"), ("model", "model_score"))
    } if client_checks else {}
    chosen_queue = model_queue if model_metrics["precision_at"]["50"] > baseline_metrics["precision_at"]["50"] else build_queue(test, baseline)
    reviewed = chosen_queue.head(20)
    review_context = {
        name: {"pages": len(rows), "median_prior_impressions": float(rows.prior_impressions.median()),
               "median_prior_ctr_pct": float(rows.prior_ctr_pct.median())}
        for name, rows in (("declined", reviewed.loc[reviewed.declined == 1]),
                           ("did_not_decline", reviewed.loc[reviewed.declined == 0])) if len(rows)
    }
    results = {
        "source": source, "seed": SEED, "raw_rows": len(raw), "features": features,
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "scikit-learn": sklearn.__version__},
        "train_rows": len(train), "train_clients": int(train.client_id.nunique()),
        "train_base_rate": float(train.declined.mean()),
        "test_rows": len(test), "test_clients": int(test.client_id.nunique()),
        "test_positive": int(test.declined.sum()), "base_rate": float(test.declined.mean()),
        "largest_client_page_share": float(test.client_id.value_counts(normalize=True).iloc[0]),
        "macro_ap_clients": len(client_checks), "macro_average_precision": macro_ap,
        "validation_average_precision": validation, "selected_model": selected,
        "baseline": baseline_metrics, "model": model_metrics,
        "review_queue": "Model" if chosen_queue is model_queue else "Rule baseline",
        "model_top20": summarize_top20(model_queue), "recommended_top20": summarize_top20(chosen_queue),
        "review_context": review_context,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    plot_results(test, baseline, model, results["base_rate"], results, output)
    if private_queue:
        private_queue.parent.mkdir(parents=True, exist_ok=True)
        fields = ["rank", "client_id", "content_id", "score", "reason_code", "action", "evidence"]
        chosen_queue[fields].to_csv(private_queue, index=False)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("warehouse", "starter"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="Folder for aggregate results and figures")
    parser.add_argument("--private-queue", type=Path, help="Optional local CSV of pseudonymous ranked review candidates")
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.output, args.private_queue), indent=2))
