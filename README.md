# Detecting Urgent Posts in MOOC Forums

**ECE3403 – Data Analytics and Optimization using Python (AAST, Term 5)**

We apply the course lectures, one notebook section per lecture, to the **Stanford MOOCPosts** dataset: 29,604 forum posts from 11 Stanford online courses, each scored by humans for urgency, confusion, sentiment and more.

**Goal:** predict whether a student's forum post is **urgent** (Urgency > 4), meaning the instructor should reply soon. The model reads the post text and its metadata.

## Files
| File | What it is |
|---|---|
| `MOOC_Urgency_Project.ipynb` | The Colab notebook: one section per lecture |
| `stanfordMOOCForumPostsSet.xlsx` | The dataset (Sheet1) |
| `Run_Grid_Search.ipynb` | Reruns the slow KNN, random forest and SVM grids in Colab (about 2 hours). `run_grid.sh` / `run_grid.bat` do the same on a Mac / Windows laptop |
| `grid_results/` | Saved Grid Search results |
| `PROJECT_JOURNEY.md` | Everything we tried, what worked, what failed and why (for the report) |
| `PLAN.md` | The full plan and the **decision log**, with every choice made and why |

## How to run (Google Colab)
1. In Google Drive → **My Drive**, create a folder called **`Data Analytics`**.
2. Put `stanfordMOOCForumPostsSet.xlsx` and `MOOC_Urgency_Project.ipynb` in it.
3. Double-click the notebook → it opens in Colab → **Runtime → Run all**.
4. Allow access to Google Drive when asked.

If your folder is somewhere else, change `PROJECT_DIR` in the setup cell.

## Progress
| Section | Lecture | Status |
|---|---|---|
| §0 Setup | – | ✅ |
| §1 Loading and inspection | 1 | ✅ |
| §2 Missing values + duplicates | 2 | ✅ |
| §3 Outliers | 3 | ✅ |
| §4 Encoding (TF-IDF, Word2Vec comparison, one-hot) | 4 | ✅ |
| Train/test split (section 4.5) | 6 | ✅ |
| §5 Feature selection | 5 | ✅ |
| Visualization (charts used in every section) | 7 | ✅ |
| §8 Logistic regression: baseline + parameter study | 8 | ✅ |
| §9 Grid Search: logistic regression, KNN, random forest, SVM | 8, 10, 11 | ✅ |
| §10 Helper models (stacking) | 10 | ✅ |
| §11 Clustering: types of urgent posts | 13 | ✅ |

## Key decisions so far (details in `PLAN.md`)
- **Target:** urgent yes/no (Urgency > 4) → logistic regression, plus a small linear-regression comparison.
- **Inputs:** text + metadata. The other human labels (Question, Confusion, …) are **not** used, because that would be data leakage. `reads`/`up_count` are used under an *instructor-triage* scenario, and the notebook shows the score with and without them.
- **Cleaning:** 20 unusable rows removed. Duplicate texts are reduced to one row per text (average urgency). 6 texts whose copies disagree on the label are kept out of training.
- **Outliers:** they are real posts, so every row is kept and `log1p` is applied.

## Working together
- `git pull` before you start and commit small, clear changes.
- Colab: **File → Save a copy in GitHub**, or download the `.ipynb` and commit it.
- Notebooks merge badly. Agree who edits which section, or work on a branch.
