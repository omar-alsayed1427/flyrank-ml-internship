"""Render the capstone Markdown and GitHub Pages research paper from one run."""

import argparse
import json
from pathlib import Path
from shutil import copy2

import markdown


ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/omar-alsayed1427/flyrank-ml-internship"
TITLE = "Which pages should editors review for search visibility loss?"
FIGURES = ("precision-recall.png", "review-budgets.png")


def percent(value):
    return f"{value:.1%}"


def render(results_dir):
    values = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    baseline, model = values["baseline"], values["model"]
    prevalence = percent(values["base_rate"])
    rule50, model50 = (percent(item["precision_at"]["50"]) for item in (baseline, model))
    queue = values["review_queue"]
    warehouse = values["source"] == "warehouse"
    source = "FlyRank Warehouse v20260703" if warehouse else "FlyRank's anonymized Starter Dataset"
    windows = (
        "I used `dim_clients` and the April 2026 partition of `fact_content_daily_performance` from the July 3 snapshot. "
        "The April partition contains 10,424,730 daily records. Development uses April 1–7 observations "
        "and April 8–14 outcomes. The holdout uses April 15–21 observations and April 22–28 outcomes. "
        "Each window covers the same seven weekdays. A client needs recorded GSC history from the start of the feature window "
        "and positive aggregate search activity in the outcome window. Within that eligible client set, "
        "a page with no recorded outcomes gets zero impressions."
        if warehouse else
        "I used the 30,000-row bundled `content_refresh_anonymized.csv`, one row per pseudonymous page. "
        "The feature window is days 31–60 before export and the outcome window is the most recent 30 days. "
        "The CSV does not expose a calendar export date or daily history, so the evaluation tests new "
        "clients within this snapshot."
    )
    scope = (
        "The evaluation combines a later time window with clients entirely absent from development."
        if warehouse else
        "The evaluation holds out clients. Its evidence is limited to one retrospective snapshot."
    )
    rule = (
        "The rule multiplies `log1p(impressions)` by `1 + clip(1 − CTR%, 0, 1)` when prior mean position "
        "is 1–20. For other pages, including those with missing position, it keeps the volume score."
        if warehouse else
        "The rule multiplies `log1p(impressions)` by `1 + clip(1 − CTR%, 0, 1)`. Unlike the ML‑07 notebook, "
        "this sample has no independent prior-window position field, so the rule uses CTR and volume."
    )
    feature_explanation = (
        "Mean position is the sum of observed GSC position numerators divided by the corresponding impressions. "
        "Missing position stays null until handled by the estimator."
        if warehouse else
        "Prior-window clicks divided by prior-window impressions gives CTR in percentage points. "
        "I excluded the 90-day position and traffic aggregates because those windows overlap the outcome."
    )
    validation = "\n".join(f"| {name} | {metric:.3f} |" for name, metric in values["validation_average_precision"].items())
    review_budgets = "\n".join(
        f"| {k} | {percent(baseline['precision_at'][k])} | {percent(model['precision_at'][k])} | {percent(model['recall_at'][k])} |"
        for k in model["precision_at"]
    )
    top20 = "\n".join(
        f"| `{item['reason']}` | {item['action']} | {item['count']} | {item['observed_declines']} |"
        for item in values["recommended_top20"]
    )
    error_profile = "\n".join(
        f"| {'Observed decline' if name == 'declined' else 'No qualifying decline'} | {item['pages']} | "
        f"{item['median_prior_impressions']:,.0f} | {item['median_prior_ctr_pct']:.2f}% |"
        for name, item in values["review_context"].items()
    )
    versions = ", ".join(f"{name} {version}" for name, version in values["versions"].items())
    macro = values["macro_average_precision"]
    client_sensitivity = (
        f"Across the {values['macro_ap_clients']} holdout clients with both outcome classes, "
        f"equal-weight client average precision was {macro['baseline']:.3f} for the rule and "
        f"{macro['model']:.3f} for the model. " if macro else ""
    )
    source_argument = values["source"]
    source_setup = (
        "Use the approved warehouse account and `hf auth login` before running. With approved local copies, "
        "set `FLYRANK_WAREHOUSE_DIR` to the folder containing `april-2026.parquet` and `dim_clients.parquet`. "
        if warehouse else ""
    )
    report = f"""# {TITLE}

Omar Alsayed · FlyRank Machine Learning Capstone · Refresh / Content Opportunity Scoring

## Abstract

This study asks whether search signals can help editors prioritize visible pages at risk of losing search impressions. I used {source} and only scored pages with at least 100 impressions in the feature window. I selected a classifier using grouped cross-validation and compared it with a transparent rule on the same held-out pages. At a budget of 50 reviews, the classifier reached {model50} precision, the rule reached {rule50}, and the holdout prevalence was {prevalence}. The resulting queue supports a human review of search demand, result presentation and content freshness.

## Introduction

An editor with time to review 50 pages needs to know which existing pages deserve a closer look first. Reviewing a false positive uses time that could go to another page. Missing a true decline can delay a diagnosis while impressions continue to fall. I rank individual pages by risk of an observed decrease and attach a reason code that points to the next check.

## Data

{windows}

The input features are {', '.join(f'`{value}`' for value in values['features'])}. {feature_explanation} I used client IDs for grouping and page IDs for joining or identifying records in a local queue. I excluded future observations, label derivatives, product flags, raw search queries, and page or client identities from model inputs and public outputs.

## Methodology

**Label.** A page is positive if its outcome impressions fell by at least 25% from the feature window. The feature window must contain at least 100 impressions. This threshold limits the effect of small absolute changes on the label.

**Baseline.** {rule} This fixed rule follows the exposure-and-CTR logic of the earlier [ML‑07 notebook]({REPO}/blob/main/work/notebooks/w04_baseline_score.ipynb).

**Model selection.** I compared logistic regression with histogram gradient boosting. Candidate selection uses mean average precision across five client-grouped folds within development. Imputation and scaling for logistic regression are fit inside each training fold. The model is then fit on the entire development set and applied to the client holdout. {scope}

| Development candidate | Mean fold average precision |
| --- | ---: |
{validation}

**Leakage checks.** The script asserts that client groups are disjoint and that there is one row per client, page and cohort. Scoring uses an explicit allowlist of prior-window signals. The outcome is used only for making the target and evaluating rankings. Stable row ordering resolves tied scores.

## Results

**{values['test_rows']:,} held-out pages across {values['test_clients']} clients.** The development set contained {values['train_rows']:,} eligible pages across {values['train_clients']} clients. The selected model was **{values['selected_model']}**. The holdout contained {values['test_positive']:,} qualifying declines, a base rate of **{prevalence}**.

Development prevalence was {percent(values['train_base_rate'])}. The later holdout and different client mix limit comparisons between development and holdout scores. The largest holdout client supplied {percent(values['largest_client_page_share'])} of pages. {client_sensitivity}The main table pools pages to match the shared review budget.

| Holdout metric | Rule baseline | Selected model |
| --- | ---: | ---: |
| Average precision | {baseline['average_precision']:.3f} | {model['average_precision']:.3f} |
| ROC AUC | {baseline['roc_auc']:.3f} | {model['roc_auc']:.3f} |
| Precision at 50 | {rule50} | {model50} |

![Holdout precision and recall across score thresholds](../docs/ml-capstone/precision-recall.png)

*The dashed line shows holdout prevalence. Average precision summarizes the ranked retrieval of observed declines.*

| Review budget | Rule precision | Model precision | Model recall |
| ---: | ---: | ---: | ---: |
{review_budgets}

![Holdout precision for review budgets of 20 through 500 pages](../docs/ml-capstone/review-budgets.png)

*Precision varies with review budget. The 50-page operating point reflects the editorial decision in this study.*

### Where the queue missed

The table compares the first 20 recommendations from the **{queue}** queue by their eventually observed outcomes. Prior volume and CTR describe the review candidates. They cannot identify the mechanism behind an individual decline.

| Outcome in top 20 | Pages | Median prior impressions | Median prior CTR |
| --- | ---: | ---: | ---: |
{error_profile}

## Limitations

The outcome measures recorded impression loss. Search demand, indexing, content retirement, seasonality or missing page-level records may all affect it. This study covers short windows within one partition and the pooled metrics give larger clients more weight. Client-level coverage checks cannot prove uninterrupted reporting for each page. The results are directional decision support. A prospective editorial pilot is needed to evaluate whether the process saves review time and whether any specific intervention improves outcomes.

## Ranked recommendations

1. Start with the **{queue}** queue at 50 pages. Sort in descending score and check the earliest entries first. The queue is retrospective evidence for a pilot and should be regenerated from current observations for operational use.
2. Use each reason code to guide the first diagnostic. Review title, snippet and intent when a visible page has low CTR. For high exposure, check changes in query demand, ranking and content freshness. For low CTR without reliable position, confirm search intent before suggesting edits. Monitor candidates with model risk and no stronger diagnostic.
3. Log the editor's decision and evidence. Keep pages with an unresolved monitoring or indexing issue under review. Change page content only when the review identifies a concrete issue.

| Reason code in the first 20 | First diagnostic | Pages | Observed declines |
| --- | --- | ---: | ---: |
{top20}

The optional local queue includes rank, score, reason, suggested action, and an evidence label based on prior exposure. Absolute model scores are uncalibrated. Public figures and tables are aggregated.

## Reproducibility

Start from the [repository]({REPO}) or the [executed capstone notebook]({REPO}/blob/main/work/notebooks/capstone.ipynb). {source_setup}Use Python and the dependencies listed in `requirements.txt`. The checked run used {versions}. The random seed is {values['seed']}.

```bash
pip install -r requirements.txt
python work/run_capstone.py --source {source_argument} --output work/outputs/ml-capstone --private-queue work/outputs/ml-capstone/queue.csv
```

The [aggregate metrics]({REPO}/blob/main/work/outputs/ml-capstone/metrics.json) are generated by the same script as the charts. The private CSV is optional and ignored by Git. To regenerate the Markdown and static page, install `Markdown` and run `python work/render_capstone.py work/outputs/ml-capstone`.

## Acknowledgments & data credit

[Built on the FlyRank ML Internship dataset](https://flyrank.ai).

AI assisted with implementation and writing. The reported results come from the executed notebook and its generated metrics.
"""
    (ROOT / "work/capstone_report.md").write_text(report, encoding="utf-8")
    site = ROOT / "docs/ml-capstone"
    site.mkdir(parents=True, exist_ok=True)
    for name in FIGURES:
        if (results_dir / name).resolve() != (site / name).resolve():
            copy2(results_dir / name, site / name)
    body = markdown.markdown(report.replace("../docs/ml-capstone/", ""), extensions=["tables", "fenced_code"])
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="A FlyRank research capstone on prioritizing editorial reviews using observed search signals and held-out evaluation.">
<title>{TITLE} | Omar Alsayed</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; color: #172b32; background: #f8faf9; font: 17px/1.7 system-ui, sans-serif; }}
main {{ margin: 0 auto; max-width: 880px; padding: clamp(28px, 7vw, 92px) clamp(18px, 5vw, 70px); }}
h1, h2, h3 {{ line-height: 1.15; text-wrap: balance; }}
h1 {{ font: 700 clamp(2.35rem, 7.5vw, 4.1rem)/1.04 Georgia, serif; color: #123837; margin: 0 0 20px; }}
h1 + p {{ color: #0f625e; font-size: 0.94rem; margin-bottom: 48px; }}
h2 {{ font: 700 clamp(1.55rem, 5vw, 2rem)/1.15 Georgia, serif; color: #123837; padding-top: 20px; margin: 48px 0 12px; border-top: 1px solid #bdcdc9; }}
a {{ color: #0d625d; text-underline-offset: 0.18em; overflow-wrap: anywhere; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; background: #fff; }}
th, td {{ padding: 11px; border-bottom: 1px solid #dce6e3; overflow-wrap: anywhere; }}
th {{ background: #e4eeeb; text-align: left; }}
img {{ width: 100%; height: auto; display: block; background: #fff; border: 1px solid #dce6e3; border-radius: 8px; }}
pre {{ background: #e4eeeb; padding: 14px; overflow: auto; font-size: 0.85rem; }}
p code, td code {{ font-size: 0.85em; overflow-wrap: anywhere; }}
@media(max-width: 460px) {{ th, td {{ padding: 7px 5px; }} table {{ font-size: 0.77rem; }} }}
</style>
</head>
<body><main>{body}</main></body>
</html>
"""
    (site / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    render(parser.parse_args().results_dir)
