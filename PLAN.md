# Plan: Applying Lectures 1–8 to the Stanford MOOC Forum Posts Dataset (Google Colab)

**Status (2026-12-20):** the short version is rebuilt, approved by the user and renamed `MOOC_Urgency_Project_final.ipynb` (D25).
**Rule:** You make every decision. Each one is marked `[D#]` with a recommendation and a status.
**Rule (2026-12-20): one method per lecture is enough.** The course asks for something from each lecture, not every method or model.
**Versions (2026-12-20):** `MOOC_Urgency_Project_final.ipynb` = main project (the rebuilt short version), `_full` = detailed reference, `_seif` = Seif's version. The test set has been used in the short version, so no more tuning on it.
**Principle:** Use only what the lectures teach **and** what this dataset needs.
**Rule (2026-12-19): evidence in code.** Every fact behind a decision must be computed in the notebook, not stated from outside analysis. Any detected property of the data that we use (distribution, structure, duplicates, leakage links, etc.) must also be shown in a graph. Anything else is left out, with the reason written down.

---

## 1. What we have

### Lectures (ECE3403, Dr. Ahmed Farouk)
| # | Topic | What we will apply |
|---|---|---|
| 1 | Intro to data analytics and Python | Load, inspect, pandas basics |
| 2 | Missing values | Detect, classify (MCAR/MAR/MNAR), delete or impute (mean/median/mode/KNN) |
| 3 | Outliers | IQR, Z-score, Modified Z (MAD), percentile, Isolation Forest, DBSCAN; keep, correct, remove, cap, log transform, RobustScaler |
| 4 | Encoding | Binary, label, ordinal, one-hot, binary encoder, BoW, TF-IDF, (embeddings) |
| 5 | Feature selection | Variance threshold, correlation (CFS), Chi-square, ANOVA F, Mutual Information, RFE |
| 6 | Intro to ML | Supervised vs. unsupervised, train/test split (stratify, random_state), overfitting, cross-validation |
| 7 | Visualization | Line, bar, histogram, pie, scatter, box, violin, pairplot, heatmap |
| 8.1 | Supervised evaluation and tuning | MAE/MSE/R², confusion matrix, precision/recall/F1, macro vs. weighted avg, GridSearchCV, RandomizedSearchCV, default vs. tuned |
| 8.2 | Logistic regression | penalty, C, solver, class_weight, tol, max_iter, fit_intercept, intercept_scaling, dual, l1_ratio, random_state, warm_start, n_jobs |

### Dataset: `stanfordMOOCForumPostsSet.xlsx` (Sheet1; Sheet2 and Sheet3 are empty)
29,604 forum posts × 18 columns from 11 Stanford online courses.

| Column group | Columns | Notes from profiling |
|---|---|---|
| Text | `Text` | 1 missing; 479 duplicate texts; median 40 words, max 497 |
| Human labels | `Opinion`, `Question`, `Answer` (0/1); `Sentiment`, `Confusion`, `Urgency` (1–7, in steps of 0.5) | No missing values |
| Course | `CourseType` (3 values), `course_display_name` (11 values) | 2 and 13 missing |
| Metadata | `post_type` (Comment/CommentThread), `anonymous`, `anonymous_to_peers`, `up_count`, `reads`, `created_at` | The same 19 rows are missing all metadata |
| IDs | `forum_post_id`, `forum_uid`, `comment_thread_id` | `comment_thread_id` is empty for all 12,287 CommentThread posts. This is **by design** (a new thread has no parent), not real missing data |

Facts that drive the decisions:
- `anonymous_to_peers` is always 0 → a constant column (Lecture 5's variance threshold will remove it).
- `up_count` and `reads` are very right-skewed (up_count median 0, max 191; reads median 65, max 9,452).
- `Urgency` correlates with `Question` (0.67) and `Confusion` (0.48). These are **other human labels**, so using them as inputs could leak the answer (see D2).
- `Urgency ≥ 4` → about 6,418 posts (≈22%) → the classes are imbalanced. This is exactly the case Lecture 8.2's `class_weight` covers.

### Research context (found online, 2026-12-02)
- This is the **Stanford MOOCPosts dataset** (Agrawal & Leonard, CS229 2014): 29,604 posts, 11 courses. It is the most widely used public MOOC forum dataset.
- **Main research goal: urgency detection**, i.e. flag posts where an instructor needs to step in quickly. A second goal is confusion detection. Its creators used the sentiment and urgency classifiers as inputs to a confusion classifier.
- Standard setup: binary urgent / not urgent. The usual cut-off is **non-urgent = 1–4, urgent > 4** (in our data: ≥4.5 → ≈5,606 posts, 19%; the plan's earlier ≥4 option → ≈6,418, 22%).
- Text features used in the literature: BoW, **TF-IDF (slightly better than BoW)**, sentence embeddings. Models: logistic regression as the baseline; Random Forest/AdaBoost and BERT do best.
- Scores to compare against: **urgent-class F1 ≈ 0.70–0.74** and weighted F1 ≈ 0.88–0.92 for classic models; BERT reaches urgent F1 ≈ 0.80–0.84.

---

## 2. Decisions for you (blocking: needed before any code)

**[D1] What is the prediction task?** *(drives Lectures 5, 6 and 8)*
- **A (recommended):** Binary classification: *is the post urgent?* (`Urgency > 4` → 1, see the cut-off below). This fits Lecture 8.2 (logistic regression), class_weight, Chi-square, ANOVA, and the classification metrics. It is also the standard research task for this dataset.
- B: Regression on the raw `Urgency` score (1–7). This uses the MAE/MSE/R² from Lecture 8.1, but the lectures don't teach a regression model in detail yet.
- C: Both A (main) and B (short, using the same features). This covers all of Lecture 8.1, but the notebook gets longer.
- D: A different target (`Question`, `Confusion`, or `Sentiment`).
- Sub-decision: the urgency cut-off. **> 4 (i.e. ≥ 4.5) is recommended**, because it matches the published papers and lets us compare against them; ≥ 4 is the alternative.
- Status: ✅ **DECIDED: classification (logistic regression, urgent = Urgency > 4) as the main task + a small comparison: linear regression predicts the urgency number, cut at 4, compared on the same F1. Regression part reports MAE/MSE/R².**

**[D2] Can the other human labels be used as features?**
- **A (recommended):** No. Use only `Text` + course + metadata. In real use, a new post doesn't come with Question or Confusion labels, so they would leak the answer.
- B: Yes. The scores will look much higher but less honest.
- C: Train both versions and show the difference as a finding.
- Status: ✅ **DECIDED: text + metadata only.** *Updated 2026-12-02:* `reads` and `up_count` are **kept** as inputs. Scenario stated in the notebook: the model is for **instructor triage of existing posts** (so reads and up-votes exist). Note: `reads` is a thread-level value (identical for every post in a thread), so it is renamed `thread_reads` in the notebook; in ~36% of multi-comment threads urgent and non-urgent comments share the same value (shown in §3). The notebook includes a with/without comparison; a pre-test gave F1 0.715 without vs 0.717 with (5-fold CV), so no unfair inflation. The 5 human-label columns stay in the cleaned table but are excluded from `X`. They are used for: Lecture 7 EDA (heatmap, urgent rate by Question, etc.), error analysis after Lecture 8, and as possible targets in future lectures (e.g. Confusion).

**[D3] Which models?**
- **A (recommended):** Logistic regression only (the model Lectures 8.2 and 8.1 teach), with a full parameter study. This keeps the work minimal.
- B: Logistic regression + Random Forest (Lecture 8.1 uses RF in its Grid/Random Search examples) for comparison.
- Status: ✅ **DECIDED: logistic regression only** (+ the linear-regression comparison from D1). GridSearchCV and RandomizedSearchCV are applied to logistic regression (C, penalty, class_weight, solver…). Random Forest is deferred until a lecture teaches trees; the Pipeline makes it a one-line addition.

**[D4] Notebook layout**
- **A (recommended):** One Colab notebook with one section per lecture, in lecture order. It uses a shared `Pipeline`, and a `results_log` table that each model run adds a row to. New lectures (9, 10, …) become new sections at the end.
- B: A separate notebook per lecture, with the cleaned data saved between them.
- Status: ✅ **DECIDED: one notebook, one section per lecture**, with a shared Pipeline and `results_log`. The cleaned data is also saved to Drive as a backup for future sections.

---

## 3. Notebook structure (one section per lecture)

### §0 Setup (Colab)
- Installs: none needed. pandas, sklearn, seaborn, scipy and matplotlib are already in Colab. `category_encoders` is installed only if D9 picks the binary encoder.
- Data loading → **[D5]** upload the file each session (`files.upload()`), or **mount Google Drive** (recommended: you upload once).
- `RANDOM_STATE = 42` set once, used everywhere.

### §1 Lecture 1: Loading and first inspection
`shape`, `info()`, `head()`, `describe()`, `dtypes`, `value_counts()` on the categorical columns, and a check of the 3 sheets.

### §2 Lecture 2: Missing values
- Count missing values per column and in total; show a missing-value heatmap (also Lecture 7).
- Classify each case and choose an action. **[D6]** (each sub-item needs your OK):
  | Column(s) | Type | Recommended action | Alternative |
  |---|---|---|---|
  | `Text` (1 row) | MCAR | Delete the row (the target can't be built without text) | none |
  | `CourseType` (2) | MAR, recoverable | **Correct** it from the `course_display_name` prefix (Lecture 3, strategy "correct > delete") | Mode imputation |
  | The 19 rows missing all metadata | MCAR (0.06%) | Listwise deletion | Median for numbers, mode for categories |
  | `comment_thread_id` | Structural, not missing | Drop the column (it's an ID; the information is already in `post_type`) | Keep it as an `is_reply` flag |
- Mean/median/KNN imputation: show it only if one of the rows above uses it. Otherwise write one line saying why it wasn't needed. This follows "no unnecessary things".
- Text cleaning: convert all `Text` to string (5 posts are bare numbers stored as numbers); remove Excel-export junk such as `_x0007_` and stray `\` / quote characters before TF-IDF.
- Duplicates: 479 duplicate texts. **[D7]** Recommended: drop exact duplicates of (Text + label), keeping the first, so the same post can't appear in both train and test.

### §3 Lecture 3: Outliers
- Columns checked: `up_count`, `reads`, and the derived `text_len` (word count).
- Detection: **IQR** and **Modified Z-score** (both suit skewed data; the lecture says plain Z-score assumes a normal distribution). Plain Z-score is shown once next to them to show why it's the wrong choice here.
- **[D8]** How to handle them. Recommended: **keep** them (popular posts are real, not errors) + **log1p transform** + boxplots before and after. Alternatives: capping at the 1st/99th percentile (winsorization), or RobustScaler.
- Isolation Forest / DBSCAN (multivariate): **[D8b]** recommended: skip. We only have 3 numeric features, and the lecture presents these for more complicated datasets. Alternative: one short Isolation Forest demo, used for detection only.

### §4 Lecture 4: Encoding
**[D9]** Per column:
| Column | Kind | Recommended | Why |
|---|---|---|---|
| `post_type` | Binary | 0/1 | 2 categories |
| `anonymous` | Binary | Already 0/1 | none |
| `CourseType` | Nominal, 3 values | One-hot | Low cardinality; label encoding would imply a false order |
| `course_display_name` | Nominal, 11 values | One-hot **or** drop (it's nested inside CourseType) | Decide whether course-level detail is worth 11 columns |
| Target `urgent` | Binary label | LabelEncoder / 0-1 | Lecture: label encoding is for the target |
| `Text` | Free text | **TF-IDF** (compare with BoW once) | The lecture's main text method |
| `created_at` | Datetime | Optional: hour/weekday features, or drop | **[D10]** recommended: drop for the model, use only for a Lecture 7 line plot |
- TF-IDF parameters to decide, compared with cross-validation in §8 (**[D11]**): `max_features` (5k / 10k / 20k), `ngram_range` (1,1) vs (1,2), `stop_words='english'` vs none, `min_df` (2 or 5), `sublinear_tf`.
- Word embeddings (Word2Vec/GloVe): **recommended skip for now**. They need large downloads and add little over TF-IDF + logistic regression at this stage. They can be added later as a separate experiment.
- Binary encoder / frequency encoding: not needed (no high-cardinality column remains once IDs are dropped).

### §5 Lecture 6: Train/test split *(placed here so every fitted step, including the encoders, is fitted on train only and there is no leakage)*
- `train_test_split(test_size=0.2, stratify=y, random_state=42)` **[D12]**: 80/20 recommended; alternatives 70/30, or adding a separate validation set. (Grid/Random Search uses CV on the training set, so 80/20 is enough.)
- Note: everything from §4 onward is wrapped in a `Pipeline` + `ColumnTransformer`, so CV folds don't leak.

### §6 Lecture 5: Feature selection (fitted on train only)
| Method | Applied to | Purpose |
|---|---|---|
| VarianceThreshold(0) | Numeric/binary columns | Removes `anonymous_to_peers` (constant); look at the binary variances (max 0.25) |
| Correlation heatmap + CFS reasoning | Numeric features | Check redundancy (e.g. reads vs. up_count) |
| **Chi-square + SelectKBest** | TF-IDF terms (non-negative) | Main text selection; show the top urgent words |
| ANOVA F-test | Numeric features vs. the binary target | Rank the numeric features |
| Mutual Information | **[D13]** optional | Catches non-linear relationships; one comparison table vs. ANOVA |
| RFE (logistic regression as the estimator) | **[D13]** only on the small non-text set | Wrapper method demo; running it on 10k+ TF-IDF columns is too slow and not needed |
- **[D14]** How to choose `k` for SelectKBest: tune it inside GridSearchCV (recommended), or fix it (e.g. 2,000).

### §7 Lecture 7: Visualization (used throughout, plus a short EDA block after cleaning)
Each chart only where it answers a question:
- Bar: posts per course; urgent rate per course
- Pie: post_type share (2 slices, so a pie is acceptable here)
- Histogram + KDE: Urgency distribution; text length
- Box/violin: Urgency by CourseType; up_count/reads before and after log
- Line: posts per month over time (`created_at`)
- Scatter / pairplot: the 6 human-label scores (exploration only)
- Heatmap: correlation matrix, missing values, confusion matrices
- **[D15]** Libraries: matplotlib + seaborn only (recommended); Plotly is skipped as unnecessary.

### §8 Lecture 8: Model, evaluation, tuning
**8.1 Baseline:** `LogisticRegression()` with default parameters → classification report, confusion matrix heatmap, macro vs. weighted average explained.
**Main metric [D16]:** recommended **F1 of the urgent class** (or macro-F1). Accuracy is misleading at 78/22 class balance; the lecture's class_weight example makes the same point.

**8.2 One-parameter-at-a-time study** (each run is a row in `results_log`, each with a short "what changed and why" note):
| Parameter | Values tried | What it shows |
|---|---|---|
| `class_weight` | None vs `'balanced'` | Recall on the urgent class |
| `C` | 0.01, 0.1, 1, 10, 100 | Regularization strength, overfitting (train vs. test score) |
| `penalty` | l2, l1, elasticnet (+`l1_ratio` 0.2/0.5/0.8), None | Sparsity: how many TF-IDF weights become 0 |
| `solver` | liblinear, lbfgs, saga | Compatibility table + speed on sparse data |
| `tol` / `max_iter` | 1e-2 vs 1e-6; 100 vs 1000 | Convergence warnings, speed vs. precision |
| `fit_intercept` / `intercept_scaling` | True/False; 1 vs 100 (liblinear) | Effect on an imbalanced target |
| `dual` | True vs False (liblinear, l2) | The lecture's "features > samples" case. TF-IDF fits it |
| `random_state` | 0 vs 150 with saga | Reproducibility |
| `warm_start`, `n_jobs`, `verbose` | Explained in text only | No effect on results; not worth runs |
| `multi_class` | Skipped | Binary target, so not relevant (deprecated anyway) |

**8.3 Tuning:** GridSearchCV (small grid built from what 8.2 showed) **vs** RandomizedSearchCV (`n_iter=20`), both `cv=5`, `scoring` = the D16 metric. Compare **default vs. grid vs. random** on the test set (as the lecture says: always justify the tuning).
**8.4 Regression comparison (D1):** LinearRegression on the raw Urgency score with the same features → MAE, MSE, R² → cut predictions at 4 → F1/confusion matrix next to logistic regression. Goal: show with numbers why classification fits the yes/no question better (or not).
**8.5 Interpretation:** the top positive/negative TF-IDF coefficients (the words that signal urgency).
**8.6 Error analysis (D2):** use the held-back human labels to check where the model fails (e.g. urgent non-questions it misses, curiosity questions it wrongly flags).

### §9 Summary
The `results_log` table + a final comparison chart + 5–8 bullet findings.

---

## 4. Planned now for future lectures
- `Pipeline` + `ColumnTransformer` → a new model (KNN, SVM, Naive Bayes, trees, …) is one line: swap the `clf` step.
- `results_log` DataFrame → each future model adds a row; the comparison is ready automatically.
- The cleaned dataset is saved to Drive (`clean_posts.parquet`), so later sections and notebooks skip §1–§3.
- A fixed train/test split (saved indices), so all models across all lectures are compared on the same test set.
- An empty `§10+ Future lectures` heading at the end.

## 5. Left out on purpose (with reasons)
- Word embeddings / transformers: heavy, and not needed yet.
- Binary/frequency/target encoding: no high-cardinality feature remains.
- Plotly: matplotlib + seaborn cover all of Lecture 7.
- DBSCAN/Isolation Forest outlier removal: few numeric features; outliers are real (pending D8b).
- `warm_start`/`n_jobs`/`verbose` runs: they change speed or logging, not results.

## 6. Remaining steps (updated 2026-12-20)
**Now, in the short version:**
- [x] Train KNN (Lecture 10.1) and SVM (Lecture 11) in the notebook.
- [x] Linear regression with fewer words (1,000), then removed from the final version (D26).
- [x] Second grouping of the flagged posts by topic, into teams (D27).
- [x] Replace the phrase-guided clusters with the four helper-based types (D25).
- [x] Code for Google Colab (Drive folder). Not tested in Colab yet.
- [x] The user reviewed the new version. It is now `MOOC_Urgency_Project_final.ipynb`.

**Earlier list for the full version (no longer required):**
Done: §0–§5, §8 (logistic regression), §9 (Grid Search on four models, recall-first choice), §10 (helper models), §11 (clustering).

1. [ ] **Linear-regression comparison (D1):** predict the 1–7 urgency score, call a predicted score above 4 urgent, and compare with the main model on the same folds (MAE, MSE, R² and F1).
2. [ ] **Error analysis (D2, D7):** which urgent posts are missed, what causes the false alarms, and the 6 texts with conflicting labels.
3. [ ] **Final test:** the main model (with helpers: recommended, ⏳ user to confirm) on the untouched 20% test set, used **once**, after every decision is final.
4. [ ] **Full run and wrap-up:** run the whole notebook from top to bottom, write the final summary, finish `PROJECT_JOURNEY.md`.

**Optional, not decided yet (before step 3):**
- [ ] Overlapping clustering (Gaussian Mixture or Fuzzy C-Means, Week 13), because the four types overlap (Silhouette 0.29). A friend of the user is also reviewing the clusters.
- [ ] Decision tree and boosting (Lecture 10.2).

## 6b. Stacking with the human labels (Lecture 10.2: ensemble learning / stacking). D17 decided 2026-12-19
**Idea (user's request):** the leaky human labels are **predicted from the post** (text + metadata) by helper ("base") models. Their predictions become extra inputs to the urgency ("meta") model.
- **Labels (①):** all 5: Question, Answer, Opinion, Confusion, Sentiment.
- **Helper models (②):**
  - Question / Answer / Opinion (yes/no) → logistic regression → probability.
  - Confusion / Sentiment (1–7) → **test both**:
    (a) linear regression on the score + SelectKBest (Lecture 5); the number of words is chosen from a train-vs-CV table, reported with MAE/MSE/R² (Lecture 8.1);
    (b) 3-class logistic regression (< 4 / = 4 / > 4, as in YouEDU, EDM 2015) → class probabilities (Lecture 8.2 `multi_class`).
    The urgency model's final F1 picks the winner. Pre-check on our data: plain linear regression overfit (train R² 1.00 / test 0.09); top-500 words gave test R² 0.27 vs 0.25 for 3-class logistic. This evidence is to be reproduced in the notebook.
- **No leakage through the helpers:** on the training set the helper predictions are made **out-of-fold** with k-fold CV (Lecture 6), i.e. "each base learner makes predictions on an unseen dataset" (Lecture 10.2). For the test set, the helpers are trained on the full training set.
- **Comparison (③):** urgency model **without** labels vs **with predicted** labels vs **with real** labels (ceiling, leaky, never the final model).
- **Overfitting detection (lecture-only):** for every model, training score vs cross-validation score and the gap (Lecture 6 symptom, Lecture 8.2 code); train-vs-CV tables over settings (words kept, C), as in Lecture 10.2's decision-tree table, drawn as line charts (Lecture 7). No validation or learning curves (not in the lectures).

## 6c. Lecture 10 (new PDFs, 2026-12-19)
- 10.1 **KNN** → a future section (one more model in the results_log).
- 10.2 **Ensembles** (bagging, boosting, stacking, decision tree / random forest) → stacking is used in 6b; the rest will be planned when we reach it.

## 6d. Models and clustering (user's decisions, 2026-12-19)
- **Models:** logistic regression (Lecture 8.2), random forest (Lecture 10.2), SVM (`SVC`, Lecture 11) and KNN (Lecture 10.1).
- **Method:** list every hyperparameter in the lectures → mark which ones can change the predictions → test those one at a time → put only the most important ones in the grid.
- **Order:** tune the models without helper labels first (the baseline), then build the helper models (6b) and compare without / with predicted / with real labels.
- **Tuning:** Grid Search only (Lecture 8.1), 5-fold CV on the training set. Each model is compared default vs tuned. Random Search is dropped.
- **Clustering (Week 13), last section:** K-Means on the posts without using the urgency label; K from the elbow method and Silhouette score. Each cluster is then named urgent / not urgent from the **training** posts and scored on unseen posts with the same F1, plus the Adjusted Rand Index (the lecture's external metric). It is unsupervised, so it is expected to score below the three trained models.

## 7. Decision log
| ID | Decision | Choice | Date |
|---|---|---|---|
| D1 | Task / target | Logistic regression (urgent > 4) + linear-regression comparison | 2026-12-02 |
| D2 | Model inputs | Text + all metadata (post_type, course, anonymous, text_len, reads, up_count). Human labels excluded. Triage scenario + with/without reads/up_count comparison | 2026-12-02 |
| D3 | Models | Logistic regression only (Grid + Random Search on it); RF later | 2026-12-02 |
| D4 | Notebook layout | One notebook, section per lecture | 2026-12-02 |
| D5 | Data loading in Colab | Google Drive (`drive.mount`), path set in one `DATA_PATH` variable | 2026-12-02 |
| D6 | Missing-value actions | Drop comment_thread_id; delete the 19 metadata-less rows + 1 empty text; correct CourseType (2) from the course-name lookup; no imputation needed | 2026-12-02 |
| D7 | Duplicates | Option 1: normalize text → one row per text group (urgency = group mean); the 6 label-conflicting groups (17 rows) are excluded from training and analysed in the report; the 2 split-post IDs are left as is; then a normal stratified split | 2026-12-02 |
| D8 / D8b | Outlier handling / ML detectors | Keep all rows + log1p on up_count, reads, text_len (scaling in pipeline) / Isolation Forest & DBSCAN skipped | 2026-12-02 |
| D9 | Encoding per column | Course name one-hot (CourseType dropped); binary 0/1; text = TF-IDF. 5-fold CV F1: TF-IDF 0.756, BoW 0.755, Word2Vec 0.657 (notebook 4.6) | 2026-12-19 |
| D10 | created_at usage | `course_week` (weeks since the course's first post, 10+ merged), one-hot. Urgency rises mid-course then falls; gain in F1 is only about +0.001, within fold variation (4.3, 4.7) | 2026-12-19 |
| D11 | TF-IDF parameters | Words + word pairs, min_df=2, sublinear, `?`/`!` kept, no stop-word removal. Every tested change lowered CV F1 (notebook 5.5) | 2026-12-19 |
| D12 | Split ratio | 80/20 stratified, seed 42 (lecture default; set early because 4.6 needs it, user can still change it) | 2026-12-19 |
| D13 | MI / RFE inclusion | Both shown on the metadata, next to ANOVA. All metadata kept except the constant `anonymous_to_peers` (5.3, 5.7) | 2026-12-19 |
| D14 | k for SelectKBest | 10,000 words by Chi-square. CV F1 0.752 vs 0.757 with all words, gap 0.130 vs 0.218 (5.6) | 2026-12-19 |
| D15 | Viz libraries | ⏳ | |
| D16 | Main metric | F1 of the urgent class (evidence in notebook 8.2; used for the Grid Search, user raised no objection) | 2026-12-19 |
| D23 | Recall-first rule | Second Grid Search on logistic regression (C × urgent weight, 30 combinations, notebook 9.7): highest recall among settings within 0.015 of the best F1. Gives C=3, urgent × 5: recall 0.852, precision 0.659, F1 0.743. | 2026-12-19 |
| D26 | Linear regression in the final version | Removed (user's decision): urgency is treated as a classification problem. Lecture 8.1 is still covered by the confusion matrix, precision, recall, F1 and Grid Search. The comparison stays in the full notebook and the journey | 2026-12-21 |
| D27 | Teams for flagged posts | Keep the 4 kinds and add teams (user's decision). K-Means on TF-IDF of the flagged posts, without tone words and without words used in fewer than 3 courses. No seed words: a seeded test turned one group into a word search. K = 5 because it is stable across random starts (K = 4 was not); Silhouette is about 0.01 for every K, so it cannot choose K. Teams: general course questions, statistics help, admin and submissions, grading and peer review, technical support | 2026-12-21 |
| D25 | Rebuild of the short version | Approved by the user and renamed `_final`. One story from problem to lecturer's list; five models trained on the same folds; four helper-based types replace the 14 phrase-guided groups; check on courses left out. Final model unchanged | 2026-12-20 |
| D24 | Clustering goal (replaces the goal in D20) | Group the posts *predicted as urgent* into types, choose K by elbow/Silhouette, and judge if the groups make sense (the lecturer's idea, as the user understood it). Result: 4 types, notebook §11 | 2026-12-20 |
| D17 result | Stacking | Helpers kept, `C=3` for all of them, option B (3 classes) for Confusion/Sentiment. Main model F1 0.743 → 0.752 (strict check 0.754), ceiling with real labels 0.812 (notebook §10) | 2026-12-19 |
| D22 | Main model after tuning | Logistic regression, l2, C=3, urgent × 5. CV: recall 0.852, precision 0.659, F1 0.743, gap 0.100. C=10 memorises more (gap 0.130); weight 6 costs too many false alarms (notebook 9.8). User asked me to take the decision | 2026-12-19 |
| – | SMOTE / undersampling | Not used: `class_weight` covers the imbalance, and Lecture 8.2 presents it as the way to avoid resampling | 2026-12-19 |
| – | scikit-learn version | 1.7.2 in Colab, because newer versions deprecate or remove the Lecture 8 parameters (`penalty`, `C`, `dual`) | 2026-12-19 |
| D18 | Models to tune | Logistic regression, random forest, SVM, KNN (replaces D3's logistic-only choice) | 2026-12-19 |
| D19 | Tuning method | Grid Search only; Random Search dropped | 2026-12-19 |
| D21 | Grid ranges | LR: C 0.1/1/3/10, weight none/2×/balanced, l1/l2 (24). KNN: k 3–13 odd, uniform/distance, euclidean/cosine (24; Manhattan dropped, slow). RF: 100 trees, depth none/50, leaf 1/3/5, sqrt/log2, weight none/balanced (24). SVM: linear C 0.1/1/10, rbf C 1/10 with gamma scale/0.01, weight none/balanced (14). Reduced to run on an 8 GB M1 Mac with `run_grid.sh` | 2026-12-19 |
| D20 | Clustering | Last section: K-Means, clusters compared with urgency (6d) | 2026-12-19 |
| D17 | Stacking design | All 5 labels; yes/no → logistic; Confusion/Sentiment → test linear regression + SelectKBest vs 3-class logistic; out-of-fold; compare without / predicted / real; lecture-only overfitting checks | 2026-12-19 |
