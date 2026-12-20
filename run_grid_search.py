"""Grid Search for the four models (Lectures 8, 10, 11), with F1 of the urgent class.

Start it with:  bash run_grid.sh            (all models)
           or:  bash run_grid.sh KNN SVM    (only these)
Stop it with Ctrl + C. Every result is saved, so starting it again continues where it stopped.
"""
import contextlib, io, json, os, sys, time
import matplotlib
matplotlib.use("Agg")                      # no chart windows
display = print

N_JOBS = int(os.environ.get("CORES", 4))   # the M1 has 4 fast cores; the other 4 keep the Mac responsive
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ---------- 1. Same data, split and folds as the main notebook: run its preparation cells ----------
NEEDED = ["import sys, os, re, warnings", 'IN_COLAB = "google', "sheets = pd.read_excel", "LABEL_COLS = [", "fill_mask = ",
          "def clean_text(t)", "keep = df[label_kinds == 1]", 'df = df.rename(columns={"reads"', 'df["text_len"] = df[',
          'df[f"log_{col}"]', 'df["course_week"] =', 'df["is_thread"] =', "train_df, test_df =", "def make_model(",
          "vt = VarianceThreshold", "text_final = ", "folds = Parallel"]
with open("MOOC_Urgency_Project_full.ipynb", encoding="utf-8") as f:
    cells = ["".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code"]
print("Preparing the data ...", flush=True)
for key in NEEDED:
    found = [c for c in cells if key in c]
    assert len(found) == 1, f"expected one notebook cell containing: {key}"
    code = "\n".join(line.replace(line.strip(), "pass") if line.strip().startswith("!") else line for line in found[0].split("\n"))
    with contextlib.redirect_stdout(io.StringIO()):
        exec(code.replace("n_jobs=-1", f"n_jobs={N_JOBS}"), globals())

# ---------- 2. Models and grids ----------
from scipy.sparse import vstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

W2 = {0: 1, 1: 2}                          # a mistake on an urgent post counts twice
models = {"Logistic regression": LogisticRegression(solver="liblinear", max_iter=1000, random_state=RANDOM_STATE),
          "KNN": KNeighborsClassifier(algorithm="brute"),
          "Random forest": RandomForestClassifier(random_state=RANDOM_STATE),
          "SVM": SVC(cache_size=200, random_state=RANDOM_STATE)}      # MB of memory per worker
grids = {
    "Logistic regression": {"C": [0.1, 1, 3, 10], "class_weight": [None, W2, "balanced"], "penalty": ["l1", "l2"]},
    "KNN": {"n_neighbors": [3, 5, 7, 9, 11, 13], "weights": ["uniform", "distance"], "metric": ["euclidean", "cosine"]},
    "Random forest": {"n_estimators": [100], "max_depth": [None, 50], "min_samples_leaf": [1, 3, 5],
                      "max_features": ["sqrt", "log2"], "class_weight": [None, "balanced"]},
    "SVM": [{"kernel": ["linear"], "C": [0.1, 1, 10], "class_weight": [None, "balanced"]},
            {"kernel": ["rbf"], "C": [1, 10], "gamma": ["scale", 0.01], "class_weight": [None, "balanced"]}]}

# Stack the encoded folds and tell GridSearchCV which rows are training and validation in each fold
X_stack = vstack([m for X_tr, _, X_va, _ in folds for m in (X_tr, X_va)]).tocsr()
y_stack = np.concatenate([y for _, y_tr, _, va in folds for y in (y_tr, y_train.iloc[va].values)])
fold_rows, start = [], 0
for X_tr, _, X_va, _ in folds:
    mid, end = start + X_tr.shape[0], start + X_tr.shape[0] + X_va.shape[0]
    fold_rows.append((np.arange(start, mid), np.arange(mid, end))); start = end

# ---------- 3. Grid Search: one combination at a time, saved after each one ----------
SCORES = ["f1", "precision", "recall", "accuracy"]
os.makedirs("grid_results", exist_ok=True)

def run_grid(name):
    path = os.path.join("grid_results", name.replace(" ", "_").lower() + ".csv")
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {r["settings"] for r in rows}
    combos = list(ParameterGrid(grids[name]))
    todo = [p for p in combos if str(p) not in done]
    print(f"\n=== {name}: {len(combos)} combinations, {len(combos) - len(todo)} already done ===", flush=True)
    t0 = time.time()
    for i, params in enumerate(todo, 1):
        gs = GridSearchCV(models[name], {k: [v] for k, v in params.items()}, cv=fold_rows, scoring=SCORES, refit=False, n_jobs=N_JOBS)
        r = gs.fit(X_stack, y_stack).cv_results_
        rows.append({"settings": str(params), "CV std": r["std_test_f1"][0], **{s: r[f"mean_test_{s}"][0] for s in SCORES}})
        pd.DataFrame(rows).to_csv(path, index=False)
        left = (time.time() - t0) / i * (len(todo) - i) / 60
        print(f"{i}/{len(todo)}  F1 = {rows[-1]['f1']:.3f}  (about {left:.0f} min left)  {params}", flush=True)
    best = max(rows, key=lambda r: r["f1"])
    print(f"BEST {name}: F1 = {best['f1']:.3f}  {best['settings']}", flush=True)

chosen = sys.argv[1:] or list(models)
assert set(chosen) <= set(models), f"choose from {list(models)}"
for name in chosen: run_grid(name)
print("\nAll done. Results are in the grid_results folder.")
