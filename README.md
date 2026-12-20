# MOOC urgency project

Finds the urgent posts in online course forums, then sorts them by the kind of help the student needs. Course: ECE3403, Data Analytics and Optimization using Python.

| File | What it is |
|---|---|
| `MOOC_Urgency_Project_final.ipynb` | **Main project** (the rebuilt short version), with saved tables and charts |
| `MOOC_Urgency_Project_full.ipynb` | Detailed reference: the experiments behind the decisions |
| `MOOC_Urgency_Project_seif.ipynb` | Seif's version: not run yet, needs a CSV copy of the dataset and the imbalanced-learn package |
| `PLAN.md`, `PROJECT_JOURNEY.md` | The decisions, and what we tried |
| `Run_Grid_Search.ipynb`, `run_grid*`, `grid_results/` | The long Grid Search and its saved results |

Each person edits only their own notebook. Pull before you start and push when you finish.

## Run the main notebook

You do not need to run it to present it: the results are saved inside. Every number in the saved copy comes from one complete run.

**VS Code** (Python 3.12 or newer)
1. Clone or download this repository and open the folder in VS Code. Install the Python and Jupyter extensions.
2. Create an environment in the terminal:
   - Mac: `python3 -m venv .venv` then `.venv/bin/python -m pip install -r requirements.txt`
   - Windows: `py -m venv .venv` then `.venv\Scripts\python -m pip install -r requirements.txt`
3. Open the notebook, select the `.venv` kernel and press **Run All**. It took about 7 minutes on an 8 GB M1 Mac.

The saved results come from scikit-learn 1.10.0. It also runs with 1.7.2, and the final test result is the same in both. Random forest scores a little higher in 1.7.2 (F1 0.756 instead of 0.739), and the groups differ by a few posts.

**Google Colab** (prepared, but not tested yet): put `stanfordMOOCForumPostsSet.xlsx` and the `grid_results` folder in a Drive folder called `Data Analytics`, then run all cells.

Always use Run All. Some cells change the data, so running one cell twice can give different output.

## Present it

| Step | What to say |
|---|---|
| Intro, 1 to 3 | The problem, the data, and why accuracy is misleading when only 19% of posts are urgent |
| 4 and 5 | Why we keep a test set, and how text becomes numbers |
| 6 | Four classifiers compared, then why we prefer recall |
| 7 | Helper models predict labels that a new post does not have |
| 8 | The final test, where it fails, and what happens on a new course |
| 9 and 10 | The kinds of urgent posts, which team should answer them, and what each team sees |

The test set has been used. Do not change the model because of its test score.
