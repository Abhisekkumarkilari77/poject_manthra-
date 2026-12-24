# QACS hybrid experiments

Run commands from the repository root with Python 3.11 and the project requirements. The CLI writes a new directory inside `results/hybrid_v1` for every fit. Pass `--out` to name a new run. Use only local, trusted model bundles when evaluating or verifying.

```powershell
python -B scripts/audit_hybrid_features.py --all
python -B scripts/run_hybrid_feasibility.py --protocol S --seeds 11 22 42
python -B scripts/run_hybrid_pipeline.py --all --seeds 11 22 42 --out results/hybrid_v1/full
python -B scripts/verify_hybrid_evidence.py --out results/hybrid_v1/full --strict
```

For the bounded experiment use `--limit 12000`. This caps **each partition** after group splitting, so the resulting counts will differ from the nominal 60/10/10/20 allocation. The default limit is zero and keeps every row in the pinned cohorts. A full cohort run is still exploratory.

## Stages and reuse

* The three standalone runners accept `--all --seeds 11 22 42 --fresh`. For all three arms together use the pipeline above. It shares the source screen across directions, the frozen S model across targets, and adapted branches between U and combined. This gives 27 fitted bundles for 54 transfer runs. The two FPR caps reuse one sorted threshold sweep for each fusion.
* `--stage train` writes model bundles and source predictions. `--stage evaluate --out <directory>` evaluates saved bundles. The gap scripts replay through the named stage using `--out <directory>`. Use the full pipeline to generate all downstream reports in one pass. The scripts overwrite evaluation tables in that experiment directory. Avoid mixing partial replays and full reports.
* `run_hybrid_ablations.py` enables the eight-anchor screen. The default screen compares global and protocol-conditional shrinkage distance. The feature table compares F6, packet ratios, direction-invariant ratios and the packet/protocol representation on grouped source folds. The final model uses the packet/protocol representation. The choice among logistic regression, Extra Trees and histogram gradient boosting minimizes cross-fitted log loss. Benign models maximize anomaly AUROC.
* Platt and isotonic calibration fit source calibration rows. Source validation log loss determines calibration. Only fusion candidates using both branches compete in S and combined. U uses the supervised branch. Each cap maximizes feasible validation balanced accuracy, then attainable recall, then minimizes Brier score. Infeasible rows retain scores for ranking and omit hard decisions.
* Adaptation uses a small source pseudo-domain screen over transport and projection strengths, one axis at a time, with joint controls. Reported domain and linear source AUROCs are fitting diagnostics. Only joint, zero-preserving, class-protected soft settings can win. EM estimates use unlabeled adaptation probabilities and appear as a separate comparison. No target ranking or classification metric selects a configuration.
* Verification checks input and model hashes, regenerates evaluation rows, replays scores and recalculates metrics. Normal verification raises on integrity errors. Strict mode also exits nonzero for unresolved scientific gates.

## Data and evidence limits

`configs/hybrid/cohorts.json` pins the existing V3 F6 matrices and label arrays, V5 primitive references and foundation protocol alignments. Hashes identify the local snapshots. They do not independently establish the original exporter semantics. The audit excludes negative durations. No raw archives or historical classifiers are rewritten.

CIC uses capture days, with benign-only Monday reserved for the frozen false-positive check. ToN uses network files. UNSW uses duration, directional packet counts and protocol signatures with separate training and testing archives' members. Session disjointness cannot be established from these inputs. Byte counts and packet sizes are excluded from model selection. F6 serves as a source-screen control and as a matched refit of the registered 200-tree random forest with isotonic calibration. Historical frozen bundles use different partitions and remain separate.

Downstream diagnostics only exist for feasible operating points. The duration perturbation is a negative control since the deployed representation excludes duration. Shapley values enumerate all coalitions of the three active raw fields using four source background rows. The correctness comparison uses maximum absolute attribution. This does not complete the original randomization, historical pair, full robustness or explanation-efficiency protocols. Results for untested conditions are unavailable. The six directions share three datasets and the paired direction bootstrap is exploratory.

The reports include component controls, source pseudo-domain safeguards, risk baselines and selective policies. These are a partial ablation study. The full AB01–AB12 transfer grid, additional supervised families, CORAL, full session provenance and independent scientific certification remain open.
