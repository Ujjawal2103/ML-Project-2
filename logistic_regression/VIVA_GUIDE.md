# Viva guide — Logistic Regression (L1/L2) part

## 0. The 60-second story (memorise this)
> "We predict whether an online shopping session ends in a purchase, using the UCI Online Shoppers dataset (12,330 sessions, 15.6% buyers). I trained **logistic regression with L1 and L2 regularisation**. Data is imbalanced, so I used **stratified splits and PR-AUC** instead of accuracy. Preprocessing (log transform, scaling, one-hot) is in a pipeline so nothing leaks. I tuned **C** and **class weight** with 5-fold CV on the training set. L1 and L2 are equally good — CV PR-AUC 0.685 vs 0.687, test ROC-AUC ≈ 0.92 — but L1 keeps only 21 of 76 features. I also tuned the **decision threshold**, which lifts recall on buyers from 0.58 to 0.74. The biggest finding: the model depends heavily on `PageValues`; without it PR-AUC falls from 0.69 to 0.34. Everything is wrapped in a Streamlit app."

## 1. Walk through the files in this order
1. **`common.py`** – the contract shared by the whole team: how data is loaded, de-duplicated, split (stratified 80/20, seed 42), preprocessed, and evaluated. Same split for everyone ⇒ fair comparison.
2. **Notebook** – sections 1→9: formulation → EDA → preprocessing → experiments → test evaluation → coefficients → extra experiments → final model & saving.
3. **`models/`** – the trained *pipelines* (preprocessing + model in one object) saved with joblib.
4. **`app.py`** – loads the pipeline, builds a one-row DataFrame from user inputs, calls `predict_proba`, shows probability, threshold decision, per-feature contributions, performance and coefficients.
5. **`results/` and `figures/`** – everything the report needs (tables and plots).

## 2. How logistic regression works (be able to write this on a board)
* Linear score `z = b + w·x`, probability `p = 1/(1+e^-z)`. Trained by minimising the **log-loss** (cross-entropy).
* `exp(w_j)` is the **odds ratio**: how the odds of purchase multiply when feature j increases by one unit (one standard deviation here because features are standardised).
* **Regularisation** adds a penalty so that weights don't blow up with correlated/noisy features:
  * **L2 (Ridge):** penalty Σw² → shrinks all weights smoothly, never exactly zero, shares weight among correlated features.
  * **L1 (Lasso):** penalty Σ|w| → the corner geometry of the L1 ball pushes weights to **exactly zero** → automatic feature selection.
  * scikit-learn's **C = 1/λ** → *small C = strong regularisation*. We saw underfitting at C = 0.001 and a plateau from C ≈ 0.03.
* Solver `liblinear` handles both penalties for binary problems. Features must be **scaled**, because the penalty is not scale-invariant.

## 3. Why each decision was made
| Decision | Reason |
|---|---|
| Removed 125 duplicates before splitting | A duplicate could land in train and test → optimistic score. |
| `log(1+x)` on counts/durations/PageValues | Skew 2–7.6, spike at zero; outliers are real customers so we transform instead of deleting. |
| `StandardScaler` | Penalty and optimisation depend on scale. |
| One-hot for `Browser`, `Region`, `OperatingSystems`, `TrafficType` | They're integer *codes*, not quantities. |
| `TotalPages`, `TotalDuration` | Simple overall-engagement features (stateless, no leakage). |
| Pipeline + CV | Scaler/encoder fitted on training folds only → no leakage. |
| Stratified split/CV | Keep the 15.6% purchase rate in every fold. |
| PR-AUC as primary metric | Imbalance: accuracy of 84% is achievable by predicting "no" always; PR-AUC focuses on the minority class. |
| Threshold tuning on **out-of-fold train predictions** | Choosing it on the test set would leak; 0.5 is arbitrary for 15% positives. |
| Test set touched once | It's the unbiased final estimate. |

## 4. Results you should know by heart
* CV PR-AUC: L1 0.685 (C=0.1) · L2 0.687 (C≈0.032). Std across folds ≈ 0.02 → **tie**.
* Test: ROC-AUC 0.923 / 0.925, PR-AUC 0.698 / 0.699 (≈ same as CV ⇒ no overfitting).
* Threshold 0.5: precision ≈ 0.71–0.72, recall ≈ 0.58–0.60. Tuned (≈0.22–0.25): recall ≈ 0.74–0.75, precision ≈ 0.62, F1 ≈ 0.67–0.68.
* L1 keeps 21/76 features. Biggest effects: PageValues (×3.8), November (↑), returning visitor (↓), May/Dec/Mar (↓), ExitRates (↓).
* PCA doesn't help (best = no PCA); K-Means gives 3 segments (bounce ≈0.5% buy, casual ≈10%, engaged ≈26.5%).
* **Ablation:** without `PageValues`: PR-AUC 0.69 → 0.34.

## 5. Questions the TAs are likely to ask (with answers)
**Why not accuracy?** 84.4% of sessions are non-buyers; always predicting "no purchase" gets 84% accuracy but finds zero buyers. Our accuracy of ≈ 0.90 is a small gain over that baseline, so we rely on PR-AUC, recall, precision, F1.

**Difference between ROC-AUC and PR-AUC?** ROC-AUC uses the false-positive *rate* (divides by the many negatives), so it looks good even when there are many false alarms. PR-AUC uses precision, which is hurt directly by false positives → more informative for imbalanced data.

**Difference between L1 and L2? Which is better here?** See §2. Predictive power is identical (difference far below fold noise). L2 is the "final" by a hair on CV PR-AUC; L1 is simpler (21 features) — if interpretability matters, prefer L1. Both are in the app.

**Why does L1 give exact zeros?** The L1 constraint region has corners on the axes; the loss contours typically touch the region at a corner, where some weights are 0. L2's region is round, so contours touch away from the axes.

**What does C mean?** Inverse regularisation strength. Small C = strong penalty = simpler model (can underfit); large C ≈ no penalty.

**Why `class_weight=None`?** Balanced weighting gave lower PR-AUC (≈0.67 vs 0.687; ROC-AUC was slightly higher). We prefer calibrated probabilities and control the trade-off with the threshold instead.

**How did you avoid data leakage?** (1) duplicates removed before split; (2) preprocessing inside the pipeline fitted on training folds; (3) threshold chosen on out-of-fold training predictions; (4) test set used once. Honest caveat: `PageValues` is a *conceptual* leakage risk — Google Analytics computes it from pages viewed before a transaction.

**Is `PageValues` leakage then? Why keep it?** It is a documented feature of the dataset and the task statement doesn't exclude it, but it is partly a by-product of the purchase, so our scores are optimistic for real-time use. We show the ablation openly. If asked "what would you do in production?" → drop it or compute it only from earlier sessions.

**Why log-transform and not remove outliers?** They are real heavy users; deleting them would bias the model towards typical customers. Log transform reduces their leverage.

**Why is the `ProductRelated` coefficient negative in L2?** Multicollinearity with `TotalPages` and `ProductRelated_Duration`: correlated features share/trade weight, so individual signs can flip. That's a reason not to interpret single coefficients of correlated features, and why L1 drops it.

**Why both `Weekend_True` and `Weekend_False` negative?** One-hot without dropping a level + L2 → only the difference is meaningful (+0.16 for weekend).

**Are coefficients causal?** No — associations in observational data.

**Why not 0.5 threshold?** With 15% positives, the model's probabilities rarely exceed 0.5 for true buyers. We selected the F1-maximising threshold using CV; the business can move it (lower = more recall, more false alarms).

**Why PCA / K-Means?** PCA: tested — no gain, loses interpretability, only 76 columns, L1/L2 already regularise. K-Means: used only for customer profiling (3 segments), not for prediction.

**How does the Streamlit app work?** It loads `logreg_l1/l2.joblib` (each is *preprocessing + classifier* in one pipeline, so we never re-implement scaling), builds a one-row DataFrame in the original 17-column format, and calls `predict_proba`. The "why" chart shows coef × scaled value for the 10 biggest contributors; the threshold slider is user-adjustable.

**What would you improve?** Interactions/non-linear terms (trees, boosting — teammates' models), probability calibration, elastic-net, time-based validation, removing `PageValues`.

## 6. Things to double-check before the demo
* `pip install -r requirements.txt` works on the demo machine; `streamlit run app.py` opens.
* Put `online_shoppers_intention.csv` in `data/` only if you plan to re-run the notebook live.
* Know where each number in the report comes from (`results/*.csv`).
* Everyone on the team may be asked about **any** part: skim your teammates' models too.
