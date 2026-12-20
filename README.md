# MOOC urgency project

| Notebook | What it is |
|---|---|
| MOOC_Urgency_Project_short.ipynb | Main project: short version, with saved tables and charts |
| MOOC_Urgency_Project_full.ipynb | Detailed reference: every experiment behind the decisions (made for Google Colab) |
| MOOC_Urgency_Project_seif.ipynb | Seif's version: not run yet, needs a CSV copy of the dataset and the imbalanced-learn package |

PLAN.md records the decisions and PROJECT_JOURNEY.md records what we tried. Run_Grid_Search.ipynb and the run_grid files repeat the Grid Search of the full version.

Each person edits only their own notebook. Pull before you start and push when you finish.

The rest of this page is about the short version. Open MOOC_Urgency_Project_short.ipynb. The tables and charts are saved, so you can present the results immediately.

## Run in VS Code

1. Clone this repository or extract its ZIP. Open the folder containing the notebook in VS Code.
2. Select the Python kernel from the existing data-analytics-project environment. This copy was tested with Python 3.15.3 and scikit-learn 1.10.0. For a new virtual environment run python -m pip install -r requirements.txt in its terminal.
3. Use Run All. Keep the workbook and grid_results folder beside the notebook. The model comparisons take longer than the charts. No Drive connection or separate grid run is needed.

## Short presentation

- Sections 1 to 3. Start with 29,604 posts. Explain why identical texts stay together and why conflicting texts are set aside. Keep real long posts.
- Sections 4 and 5. Show the four saved searches. Explain one TF-IDF example and why missing a request costs more than reviewing an extra flag. The five helpers predict features without giving the model the real annotations as inputs.
- Section 6. Show the confusion matrix. Of 1,103 urgent test posts, 983 were found. Of 1,454 alerts, 471 were false alarms.
- Section 7. Show the category chart. These are training alerts. The 14 clusters are descriptive. Several groups are about subjects, and the phrases guide K-Means. Cluster IDs may change.
- Sections 8 and 9. Explain one mistake and the limits of a random split. The final paragraph records the tested run.

## Scope

The workbook is the original Stanford MOOC forum dataset supplied by the team. The four CSVs contain earlier five-fold searches, including the older penalty parameter name as a description. The notebook reads scores without passing those strings to the current estimator. It trains the selected models from scratch. The earlier version contains the complete parameter sweeps, optional experiments, grid scripts and earlier manual reviews.  The previous manual match rates apply only to those earlier samples.

The test split has now been evaluated. Avoid tuning on that score. If you change the model, report that the split has already been seen.
