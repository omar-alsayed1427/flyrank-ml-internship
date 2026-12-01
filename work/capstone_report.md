# Which pages should editors review for search visibility loss?

Omar Alsayed · FlyRank Machine Learning Capstone · Refresh / Content Opportunity Scoring

## Abstract

This study asks whether search signals can help editors prioritize visible pages at risk of losing search impressions. I used FlyRank Warehouse v20260703 and only scored pages with at least 100 impressions in the feature window. I selected a classifier using grouped cross-validation and compared it with a transparent rule on the same held-out pages. At a budget of 50 reviews, the classifier reached 92.0% precision, the rule reached 40.0%, and the holdout prevalence was 66.8%. The resulting queue supports a human review of search demand, result presentation and content freshness.

## Introduction

An editor with time to review 50 pages needs to know which existing pages deserve a closer look first. Reviewing a false positive uses time that could go to another page. Missing a true decline can delay a diagnosis while impressions continue to fall. I rank individual pages by risk of an observed decrease and attach a reason code that points to the next check.

## Data

I used `dim_clients` and the April 2026 partition of `fact_content_daily_performance` from the July 3 snapshot. The April partition contains 10,424,730 daily records. Development uses April 1–7 observations and April 8–14 outcomes. The holdout uses April 15–21 observations and April 22–28 outcomes. Each window covers the same seven weekdays. A client needs recorded GSC history from the start of the feature window and positive aggregate search activity in the outcome window. Within that eligible client set, a page with no recorded outcomes gets zero impressions.

The input features are `log_impressions`, `prior_ctr_pct`, `prior_position`. Mean position is the sum of observed GSC position numerators divided by the corresponding impressions. Missing position stays null until handled by the estimator. I used client IDs for grouping and page IDs for joining or identifying records in a local queue. I excluded future observations, label derivatives, product flags, raw search queries, and page or client identities from model inputs and public outputs.

## Methodology

**Label.** A page is positive if its outcome impressions fell by at least 25% from the feature window. The feature window must contain at least 100 impressions. This threshold limits the effect of small absolute changes on the label.

**Baseline.** The rule multiplies `log1p(impressions)` by `1 + clip(1 − CTR%, 0, 1)` when prior mean position is 1–20. For other pages, including those with missing position, it keeps the volume score. This fixed rule follows the exposure-and-CTR logic of the earlier [ML‑07 notebook](https://github.com/omar-alsayed1427/flyrank-ml-internship/blob/main/work/notebooks/w04_baseline_score.ipynb).

**Model selection.** I compared logistic regression with histogram gradient boosting. Candidate selection uses mean average precision across five client-grouped folds within development. Imputation and scaling for logistic regression are fit inside each training fold. The model is then fit on the entire development set and applied to the client holdout. The evaluation combines a later time window with clients entirely absent from development.

| Development candidate | Mean fold average precision |
| --- | ---: |
| Logistic regression | 0.463 |
| Histogram gradient boosting | 0.512 |

**Leakage checks.** The script asserts that client groups are disjoint and that there is one row per client, page and cohort. Scoring uses an explicit allowlist of prior-window signals. The outcome is used only for making the target and evaluating rankings. Stable row ordering resolves tied scores.

## Results

**7,089 held-out pages across 11 clients.** The development set contained 57,431 eligible pages across 29 clients. The selected model was **Histogram gradient boosting**. The holdout contained 4,736 qualifying declines, a base rate of **66.8%**.

Development prevalence was 29.5%. The later holdout and different client mix limit comparisons between development and holdout scores. The largest holdout client supplied 48.9% of pages. Across the 11 holdout clients with both outcome classes, equal-weight client average precision was 0.549 for the rule and 0.506 for the model. The main table pools pages to match the shared review budget.

| Holdout metric | Rule baseline | Selected model |
| --- | ---: | ---: |
| Average precision | 0.669 | 0.767 |
| ROC AUC | 0.515 | 0.625 |
| Precision at 50 | 40.0% | 92.0% |

![Holdout precision and recall across score thresholds](../docs/ml-capstone/precision-recall.png)

*The dashed line shows holdout prevalence. Average precision summarizes the ranked retrieval of observed declines.*

| Review budget | Rule precision | Model precision | Model recall |
| ---: | ---: | ---: | ---: |
| 20 | 45.0% | 85.0% | 0.4% |
| 50 | 40.0% | 92.0% | 1.0% |
| 100 | 54.0% | 92.0% | 1.9% |
| 250 | 64.8% | 89.6% | 4.7% |
| 500 | 66.8% | 85.8% | 9.1% |

![Holdout precision for review budgets of 20 through 500 pages](../docs/ml-capstone/review-budgets.png)

*Precision varies with review budget. The 50-page operating point reflects the editorial decision in this study.*

### Where the queue missed

The table compares the first 20 recommendations from the **Model** queue by their eventually observed outcomes. Prior volume and CTR describe the review candidates. They cannot identify the mechanism behind an individual decline.

| Outcome in top 20 | Pages | Median prior impressions | Median prior CTR |
| --- | ---: | ---: | ---: |
| Observed decline | 17 | 5,484 | 0.00% |
| No qualifying decline | 3 | 3,450 | 0.00% |

## Limitations

The outcome measures recorded impression loss. Search demand, indexing, content retirement, seasonality or missing page-level records may all affect it. This study covers short windows within one partition and the pooled metrics give larger clients more weight. Client-level coverage checks cannot prove uninterrupted reporting for each page. The results are directional decision support. A prospective editorial pilot is needed to evaluate whether the process saves review time and whether any specific intervention improves outcomes.

## Ranked recommendations

1. Start with the **Model** queue at 50 pages. Sort in descending score and check the earliest entries first. The queue is retrospective evidence for a pilot and should be regenerated from current observations for operational use.
2. Use each reason code to guide the first diagnostic. Review title, snippet and intent when a visible page has low CTR. For high exposure, check changes in query demand, ranking and content freshness. For low CTR without reliable position, confirm search intent before suggesting edits. Monitor candidates with model risk and no stronger diagnostic.
3. Log the editor's decision and evidence. Keep pages with an unresolved monitoring or indexing issue under review. Change page content only when the review identifies a concrete issue.

| Reason code in the first 20 | First diagnostic | Pages | Observed declines |
| --- | --- | ---: | ---: |
| `HIGH_EXPOSURE` | Review ranking, demand and content freshness | 20 | 17 |

The optional local queue includes rank, score, reason, suggested action, and an evidence label based on prior exposure. Absolute model scores are uncalibrated. Public figures and tables are aggregated.

## Reproducibility

Start from the [repository](https://github.com/omar-alsayed1427/flyrank-ml-internship) or the [executed capstone notebook](https://github.com/omar-alsayed1427/flyrank-ml-internship/blob/main/work/notebooks/capstone.ipynb). Use the approved warehouse account and `hf auth login` before running. With approved local copies, set `FLYRANK_WAREHOUSE_DIR` to the folder containing `april-2026.parquet` and `dim_clients.parquet`. Use Python and the dependencies listed in `requirements.txt`. The checked run used python 3.13.5, pandas 3.0.2, numpy 2.4.4, scikit-learn 1.8.0. The random seed is 42.

```bash
pip install -r requirements.txt
python work/run_capstone.py --source warehouse --output work/outputs/ml-capstone --private-queue work/outputs/ml-capstone/queue.csv
```

The [aggregate metrics](https://github.com/omar-alsayed1427/flyrank-ml-internship/blob/main/work/outputs/ml-capstone/metrics.json) are generated by the same script as the charts. The private CSV is optional and ignored by Git. To regenerate the Markdown and static page, install `Markdown` and run `python work/render_capstone.py work/outputs/ml-capstone`.

## Acknowledgments & data credit

[Built on the FlyRank ML Internship dataset](https://flyrank.ai).

AI assisted with implementation and writing. The reported results come from the executed notebook and its generated metrics.
