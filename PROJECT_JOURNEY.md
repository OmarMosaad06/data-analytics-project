# Project Journey: how we got from raw posts to the final model

This file records what we tried, what happened, what we decided and why, including the ideas that failed. It is the raw material for the final report.

**How to read it**
- Scores are for **unseen posts** in 5-fold cross-validation on the training set, unless stated otherwise. The full notebook has not used the test set, but the short version has (see section 4).
- "F1", "recall" and "precision" always refer to the **urgent** class.
- **(notebook 5.6)** = the section of `MOOC_Urgency_Project_full.ipynb` with the code and charts.
- **(side test)** = a quick check outside the notebook. Rerun it in the notebook before quoting it as a result in the report.
- Decision codes such as D7 refer to the log in `PLAN.md`.

---

## 1. Summary

**Goal:** predict whether a student's forum post is urgent (Urgency > 4 on a 1–7 scale), so the instructor can answer it first.

| Step | Model | Recall | Precision | F1 |
|---|---|---|---|---|
| Always answer "not urgent" | – | 0 | – | 0 (but 81% accuracy) |
| Starting point | Default logistic regression | 0.61 | 0.83 | 0.702 |
| Best F1 after Grid Search | Logistic regression, `C=3`, urgent × 2 | 0.766 | 0.750 | 0.758 |
| **Chosen model (recall first)** | **Logistic regression, `C=3`, urgent × 5** | **0.852** | **0.659** | **0.743** |
| **With helper models** | **Same model + 5 predicted labels** | **0.855** | **0.671** | **0.752** |

The chosen model finds 85% of urgent posts. The default model found 61%.

---

## 2. The iterations

### Iteration 1: What exactly are we predicting? (D1, D2)
- **Options:** yes/no classification, or predicting the 1–7 score with regression.
- **Decision:** classification with the cut-off "Urgency > 4", as in published work on this dataset. A small linear-regression comparison came later (iteration 13).
- **Problem found:** the dataset also has human labels (Question, Confusion, Sentiment, …) that are strongly linked to urgency (Question: correlation 0.67). A new post would not have them, so using them would be **data leakage**.
- **Decision:** inputs are the text and its metadata only. The human labels come back later, *predicted* by helper models (section 4).

### Iteration 2: Cleaning (D6, D7; notebook 2)
- **Missing values:** 19 rows had no metadata and 1 had no text → removed. 2 missing course types were recovered from the course name. No imputation was needed.
- **Duplicates, first idea:** delete rows with the same text and the same label.
- **Why it was not enough:** copies with slightly different scores or formatting would remain, and the same text could land in both training and test sets.
- **Final rule:** one row per cleaned text, with the average urgency. 6 texts (17 rows) whose copies disagreed on urgent / not urgent were set aside for error analysis.
- **Rows:** 29,604 → 29,584 → 29,045.

### Iteration 3: Outliers (D8; notebook 3)
- **Finding:** up-votes, reads and text length are very right-skewed, but the extreme posts are real, popular posts and not errors.
- **Decision:** keep every row and apply a `log1p` transform.
- **Finding:** `reads` has the same value for every post in a thread, so it describes the thread. We renamed it `thread_reads`.
- **Changed our mind:** we first considered dropping `reads` and up-votes, because they are only known some time after posting. A test showed they do not inflate the score, so we kept them and stated the use case: helping an instructor sort *existing* posts.

### Iteration 4: Turning text into numbers (D9, D10; notebook 4)

| Method | Best F1 | What we learned |
|---|---|---|
| **TF-IDF** | **0.757** | Chosen |
| Bag of Words | 0.755 | Practically tied |
| Word2Vec | 0.657 | Averaging the word vectors hides the few words that signal urgency |

- **Time of posting:** urgency rises towards the middle of a course and then falls. Adding the course week, month or hour changed F1 by less than 0.002, so time is a weak clue. We kept the course week because it is easy to interpret.
- **Pretrained models (side test):** sentence embeddings (MiniLM) scored 0.642 alone and 0.762 together with TF-IDF. The gain was tiny and the method is outside the lectures, so we left it out.

### Iteration 5: Which features to keep? (D11, D13, D14; notebook 5)

| Words kept | F1, studied posts | F1, unseen posts | Gap |
|---|---|---|---|
| 500 | 0.737 | 0.712 | 0.025 |
| **10,000 (chosen)** | 0.882 | 0.752 | 0.130 |
| All 133,650 | 0.975 | 0.757 | 0.218 |

- **Decision:** keep the top 10,000 words by Chi-square. This does **not** improve F1; it gives almost the same score with 93% fewer columns and much less memorising.
- **TF-IDF settings:** every change we tried lowered F1. Removing stop words cost 0.027, and so did dropping `?` and `!`. The question mark is the strongest urgency signal.
- **Metadata:** only the constant column `anonymous_to_peers` was removed. Course name and "new thread or reply" help most.

### Iteration 6: Which score should we trust? (D16; notebook 8.2)
- A model that always says "not urgent" has **81% accuracy** and finds nothing.
- **Decision:** judge models by F1 of the urgent class, not by accuracy.

### Iteration 7: Understanding logistic regression (notebook 8.3–8.7)
Changing one setting at a time:
- **`class_weight` and `C` matter most.** `C` = 0.01 learns too little (F1 0.53). `C` = 100 memorises (0.975 on studied posts, 0.723 on unseen).
- **`penalty`:** `l2` is best. With no penalty the model memorises (0.998 studied, 0.667 unseen).
- **Solver, `tol`, `dual` and similar settings** change F1 by 0.002 or less, as long as training is allowed to finish.
- **SMOTE / undersampling:** considered and not used. `class_weight` already handles the imbalance, and Lecture 8 presents it as the way to avoid resampling. We did not measure SMOTE.

### Iteration 8: Four models, one Grid Search (D18, D19, D21; notebook 9.1–9.6)
- **Plan changes:** we started with logistic regression only, then added random forest, SVM and KNN as the lectures covered them. Random Search was dropped in favour of Grid Search.
- **Choosing the ranges:** values came from the lecture examples, spread around each default. We reduced them twice, by preference (KNN neighbours, `C`) and because of running time.
- **Running it:** the first version used all 8 cores of an 8 GB laptop and was too heavy. We cut the grids from 180 to 86 combinations, saved every result as it finished, and ran the slow models on Google Colab.

| Model | Default F1 | Tuned F1 | Recall | Precision | Best settings |
|---|---|---|---|---|---|
| **Logistic regression** | 0.702 | **0.758** | 0.766 | 0.750 | `C=3`, urgent × 2, `l2` |
| Random forest | 0.625 | 0.757 | 0.794 | 0.723 | 100 trees, `min_samples_leaf=3`, `sqrt`, balanced, no depth limit |
| SVM | 0.565 | 0.744 | 0.842 | 0.667 | `linear`, `C=1`, balanced |
| KNN | 0.462 | 0.496 | 0.367 | 0.766 | 13 neighbours, `distance`, `euclidean` |

- **Tuning mattered more than the choice of model:** random forest went from 0.625 to 0.757.
- **Logistic regression and random forest are tied.** They agree on 94% of posts.
- **Why KNN failed (notebook 9.4):** 96% of the distance between posts comes from the metadata, so it hardly reads the text. It also has no `class_weight`. Giving the metadata less influence made it even worse (side test).

### Iteration 9: Precision or recall? (D23; notebook 9.7)
- **Observation:** SVM found the most urgent posts (84%).
- **Checking why:** it was mostly the class weight, not the model. Logistic regression with the same `"balanced"` weight and `C=3` gave almost identical results (recall 0.848, F1 0.744).
- **Literature:** earlier studies on this dataset put recall first, because missing an urgent post is the worse mistake (Yu et al., 2021; Alrajhi, 2024).
- **A useful comparison:** in cancer screening, a missed patient is far worse than a false alarm, so recall comes first and doctors check the alarms. Our case is similar with lower stakes.
- **Rule:** take the highest recall among settings that lose at most 0.015 of the best F1. Recall alone is not enough, because calling every post urgent gives 100% recall. The 0.015 is our judgement, not a fact from the data.

### Iteration 10: The final choice (D22; notebook 9.8–9.9)

| Candidate | F1, studied | F1, unseen | Gap | Recall | Precision | Extra false alarms per extra urgent post |
|---|---|---|---|---|---|---|
| `C=3`, urgent × 2 | 0.853 | 0.758 | 0.095 | 0.766 | 0.750 | – |
| `C=10`, balanced | 0.882 | 0.752 | 0.130 | 0.823 | 0.693 | 1.9 |
| **`C=3`, urgent × 5** | 0.843 | 0.743 | 0.100 | **0.852** | 0.659 | 2.6 |
| `C=2`, urgent × 6 | 0.813 | 0.731 | 0.081 | 0.875 | 0.629 | 3.3 |

- `C=10` memorises the most. Weight 6 memorises the least, but its extra alarms cost too much.
- **Chosen:** `C=3`, urgent × 5. Out of 4,410 urgent posts it finds 3,758 and misses 652, with 1,947 false alarms. Recall stays between 0.828 and 0.881 in all 5 folds.

### Iteration 11: Helper models / stacking (D17; notebook 10)
- **Idea:** we cannot use the human labels directly (leakage), so five helper models predict them and the main model uses the predictions.
- **Yes/no helpers** (logistic regression, F1 on unseen posts): Question 0.849, Opinion 0.848, Answer 0.678.
- **Changed our mind on `C`:** the Question helper scored best with `C=10` (F1 0.853, gap 0.078), but we use `C=3` (0.849, gap 0.052). It memorises less and the main model's F1 is the same. `C=30` clearly overfits (gap 0.112).
- **Accuracy against guessing:** Question 94% (guessing 80%), Answer 84% (80%), Opinion 83% (57%), Confusion 74% (51%), Sentiment 73% (55%).
- **Confusion and Sentiment, two options:** linear regression on the score (R² 0.36 and 0.44), or three classes with logistic regression (macro F1 0.73 and 0.69).
- **What failed:** linear regression with 10,000 words reached R² 0.88–0.91 on studied posts but about −1.5 on unseen ones, a textbook case of overfitting. Limiting it to 300–500 words fixed it.

| Main model | Recall | Precision | F1 | False alarms | Urgent missed |
|---|---|---|---|---|---|
| Without labels | 0.852 | 0.659 | 0.743 | 1,948 | 652 |
| Predicted labels, scores | 0.851 | 0.670 | 0.749 | 1,853 | 658 |
| **Predicted labels, 3 classes (kept)** | **0.855** | **0.671** | **0.752** | 1,853 | 639 |
| Real labels (ceiling, leaky) | 0.900 | 0.740 | 0.812 | 1,398 | 439 |

- **Result:** a small gain, but F1 improved in all 5 folds. A stricter check, where the helpers never see any label of the scored posts, gave F1 0.754, so the gain is not caused by leakage.
- **Weakest point:** when the Sentiment helper says "negative", it is right only 49% of the time (negative posts are 15% of all posts). Leaving any one helper out changes the main model's F1 by 0.004 or less, so we keep all five.
- **Why only a small gain:** the helpers read the same text as the main model, so much of what they add is already there.

### Iteration 12: Clustering, from finding urgent posts to describing them (D20, D24; notebook 11)
- **First idea:** use K-Means to *find* urgent posts without labels. **(side test)** Clustering the text gave F1 0.48, because posts group by topic and not by urgency. Clustering the helper predictions gave 0.71, still below the main model's 0.75.
- **Changed direction:** the main model already finds urgent posts, so we used clustering to answer a new question: *what types* of urgent posts are there?
- **Number of groups:** the Silhouette score is highest at K = 4 (0.292).

| Type | Posts | Really urgent | What stands out |
|---|---|---|---|
| Confused question | 2,762 (49%) | 78% | asks for an explanation |
| Complaint or problem | 1,473 (26%) | 69% | negative; essays, peer grading, submitting |
| Discussion | 967 (17%) | 40% | opinions and answers; many of our false alarms |
| Friendly feedback | 422 (8%) | 53% | positive, thankful |

- **Are the groups accidental?** No: with five other random starts the types are almost identical (Adjusted Rand Index 0.99 to 1.00). They do overlap, so the borders are not sharp.
- **Topics from the words:** 11 readable topics (homework, peer grading, statistics, videos, certificates, …), but weaker: Silhouette 0.05 and Adjusted Rand Index 0.60 to 0.75. Several simply follow one course.

### Iteration 13: Rebuilding the short version (D25)
- **Why:** four separate reviews (examiner, code, methods, running it) found that the model was sound but the story and the clustering were weak.
- **Clustering problem:** the 14 topic groups were guided by word lists we wrote by hand. With the phrase matches shuffled at random, the Silhouette score stayed almost the same (0.195 against 0.201), so the score did not show real groups. The groups and their names also changed when the notebook was run on another computer.
- **Decision:** use the four types from iteration 12, which come from the helper predictions. With 50 starts instead of 10, five other seeds agree by at least 0.99.
- **Models:** linear regression, logistic regression, KNN, random forest and SVM are now trained in the notebook on the same folds. Linear regression uses 1,000 words, because 10,000 overfitted (F1 0.51 before, 0.67 now).
- **New check, whole courses left out:** F1 falls from 0.743 to 0.616. Recall stays near 0.85, but precision falls from 0.659 to 0.533. On a new course, some posts should be labelled first.
- **Two versions tested:** scikit-learn 1.7.2 and 1.10.0 give the same final test result. Random forest falls from 0.756 to 0.739 in 1.10.0, so logistic regression stays the best choice in both.
- **Renamed:** the rebuilt short version is now `MOOC_Urgency_Project_final.ipynb`.
- **Final model unchanged:** test recall 0.891, precision 0.676, F1 0.769. The test set was scored again during the rebuild, but nothing was chosen from it.

### Iteration 14: Teams instead of only kinds (D26, D27)
- **Linear regression removed** from the final notebook. Urgency is a yes/no decision, so the regression detour was dropped there; it stays in the full notebook.
- **Problem:** the 4 kinds (question, complaint, discussion, friendly) say how to answer a post, not who should answer it. "Friendly message" says nothing about which team needs the post.
- **First idea, seed words:** start K-Means from a few words per team. Rejected: the "technical" group only held posts that contained its seed words, so it was a word search, not a group found in the data.
- **Second idea, plain K-Means on topic words:** remove tone words and words used in fewer than 3 courses (otherwise the groups follow the courses). It found team-like groups on its own.
- **Choosing K:** Silhouette is about 0.01 for every K, so it could not decide. K = 4 changed with the random start (agreement as low as 0.36) and once named the big general group "technical". K = 5 found the same five groups from every start, so we used it.
- **Result (flagged training posts):** general course questions 55%, statistics help 14%, admin and submissions 13%, grading and peer review 12%, technical support 6%. The lecturer's list now shows both the team and the kind of each post.
- **Chart:** a chart of Silhouette and stability for each K, and a 2D map of the teams.
- **Run:** the saved outputs come from one Run All in VS Code (Python 3.14.2, scikit-learn 1.7.2). The test result did not change. On 1.7.2, K = 4 and K = 5 were about equally stable (0.75 and 0.77); on 1.10, K = 4 was not (0.36 against 0.84).

### Consistency check: the same seed everywhere
- **What:** `random_state=42` is now set on every model that accepts it, as well as the train/test split and the folds. KNN has no random step, so it has no such setting.
- **Result:** we reran the logistic regression experiments and every score matched the earlier ones. KNN, random forest and SVM were not rerun: random forest already used 42, and our SVM setup does not use the seed.
- **One deliberate exception (notebook 8.6):** the `saga` solver is also run with seed 150, to show how little the seed matters. Only 1 of 23,236 predictions changed.

---

## 3. Lessons learned
1. **Accuracy can mislead.** 81% is possible without finding a single urgent post.
2. **A high training score is not success.** It must be compared with the score on unseen posts.
3. **Everything that learns from data is fitted on training posts only**, including the word list and the word selection.
4. **More complex is not always better.** Logistic regression matched random forest and beat SVM, KNN and Word2Vec.
5. **Failed experiments are results too.** KNN and Word2Vec showed *why* a method does not suit this data.
6. **The best setting depends on the goal.** Changing the goal from F1 to recall changed the chosen model.
7. **Plan for computing time:** small grids first, save results as you go, never repeat a slow run.

## 4. Still to do
- [x] **Helper models (stacking, D17):** done, see iteration 11
- [x] **Linear-regression comparison (D1):** done in iteration 13, then removed from the final notebook (iteration 14)
- [x] **Clustering (D24):** done, see iteration 12
- [x] **Error analysis:** done in the short version (mistakes by urgency score, with examples). The 6 texts with conflicting labels are listed but not scored
- [x] **Final result on the test set:** done in the short version (now `MOOC_Urgency_Project_final.ipynb`), with the same main model and helpers: recall 0.891, precision 0.676, F1 0.769. The test set has now been seen, so the model must not be tuned on this score.

**Update 2026-12-20: three versions.** The course asks for something from each lecture, not every method. The short version is now the main project, the full version is the detailed reference, and Seif's version is a source of ideas. The short version was then rebuilt, see iteration 13.

## 5. Limits to mention in the report
- Urgency was scored by people, so some labels are debatable, especially around the cut-off of 4.
- The same training posts were used to compare many settings, so the cross-validation scores may be slightly optimistic. The test result (F1 0.769) was not lower.
- All posts come from 11 Stanford courses. On courses it has never seen, F1 falls to about 0.62 (iteration 13).
- `reads` and up-votes were recorded some time after posting, so the model fits sorting existing posts, not brand-new ones.

## 6. References
- Agrawal, A. & Leonard, S. (2014). The Stanford MOOCPosts dataset (CS229 project).
- Yu, J., Alrajhi, L., Harit, A., Sun, Z., Cristea, A. I. & Shi, L. (2021). *Exploring Bayesian Deep Learning for Urgent Instructor Intervention Need in MOOC Forums.* https://arxiv.org/abs/2104.12643
- Alrajhi, L. M. (2024). *Predicting the Need for Urgent Instructor Intervention in MOOC Environments.* PhD thesis, Durham University. https://etheses.durham.ac.uk/id/eprint/15422
- YouEDU (EDM 2015): the dataset creators' confusion classifier, which inspired the helper models.
- Course lectures 1–8, 10, 11 and Week 13, ECE3403, Dr. Ahmed Farouk.
