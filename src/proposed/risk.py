"""Three-signal fusion and class-conditional selective prediction for frozen scores."""
from dataclasses import dataclass
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from src.defense.selective_policies import evaluate_selective_mask
from src.evaluation.ablation import ABLATIONS


def aurc(error, score):
    """Match the stable tie convention used by JCRS."""
    order = np.argsort(score, kind="stable")
    return np.mean(np.cumsum(error[order]) / np.arange(1, len(order) + 1))


def ranks(reference, x):
    # Midranks prevent structural zeros and common ties from jumping to 1.
    output = []
    for a, v in zip(reference.T, x.T):
        s = np.sort(a)
        output.append(
            (np.searchsorted(s, v) + np.searchsorted(s, v, side="right") + 1)
            / (2 * len(s) + 2)
        )
    return np.column_stack(output)


@dataclass
class RankFusion:
    reference: np.ndarray
    weights: np.ndarray

    def score(self, x):
        return ranks(self.reference, x) @ self.weights


class AgreementFusion:
    """Combine domain distance and PCA deviation, with bounded entropy modulation."""

    def score(self, x):
        if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
            raise ValueError("Agreement expects three signals on the unit interval")
        u, d, v = x.T
        return np.sqrt(d * v) * (1 + u) / 2


def fit_fusion(x, error, groups):
    """Control instability with a positive weight floor and worst-fold loss."""
    if x.shape != (len(error), 3) or not np.isfinite(x).all():
        raise ValueError("Expected finite U, D and V scores")
    grid = (
        np.array([(i, j, 10 - i - j) for i in range(1, 9) for j in range(1, 10 - i)])
        / 10
    )
    losses = []
    for train, held in GroupKFold(4).split(x, error, groups):
        ranked = ranks(x[train], x[held])
        losses.append([aurc(error[held], ranked @ w) for w in grid])
    losses = np.asarray(losses)
    objective = 0.5 * (losses.mean(0) + losses.max(0)) + 0.01 * (
        (grid - 1 / 3) ** 2
    ).sum(1)
    return RankFusion(x, grid[objective.argmin()])


def attack_cutoff(risk, pred, y, coverage):
    """Smallest predicted-attack prefix retaining all source TPs and coverage.

    All predicted negatives remain accepted. This maximizes the accepted
    benign denominator and cannot remove an automatically detected attack.
    """
    attack = pred == 1
    need = max(0, int(np.ceil(len(y) * coverage)) - int((~attack).sum()))
    scores = risk[attack]
    if not len(scores):
        return 1.0
    limit = np.partition(scores, need - 1)[need - 1] if need else -1.0
    return float(max(limit, risk[attack & (y == 1)].max(initial=-1.0)))


def accept(risk, pred, threshold):
    return (pred == 0) | (risk <= threshold)


def freeze(x, pred, y, groups, config, *, agreement=False):
    fusion = AgreementFusion() if agreement else fit_fusion(x, pred != y, groups)
    policies = []
    for method, score in (
        ("uncertainty_only", x[:, 0]),
        ("qacs_three_signal", fusion.score(x)),
    ):
        for cov, cap in zip(config["coverages"], config["accepted_fpr_limits"]):
            threshold = attack_cutoff(score, pred, y, cov)
            # Without a single source FP removed, there is no evidence for
            # rejecting higher scores under shift. Break that tie by accepting.
            no_rejections = bool(accept(score, pred, threshold).all())
            if agreement and no_rejections:
                threshold = 1.0
            m = evaluate_selective_mask(y, pred, accept(score, pred, threshold))
            policies.append(
                dict(
                    method=method,
                    source_threshold=threshold,
                    accept_all_fallback=agreement and no_rejections,
                    target_coverage=cov,
                    cap=cap,
                    source_fpr=m["accepted_fpr"],
                    source_coverage=m["coverage"],
                    source_feasible=m["accepted_fpr"] <= cap and m["coverage"] >= cov,
                )
            )
    return fusion, policies


def predict(fusion, policies, x, pred):
    if x.shape != (len(pred), 3) or not np.isfinite(x).all():
        raise ValueError("Invalid frozen inputs")
    scores = {k: x[:, np.flatnonzero(mask)].mean(1) for k, mask in ABLATIONS.items()}
    scores["A7_U_D_V"] = fusion.score(x)
    choices = [
        (
            dict(
                method="rf_no_abstention",
                source_threshold=1.0,
                target_coverage=1.0,
                cap=1.0,
            ),
            np.ones(len(pred), bool),
        )
    ]
    for policy in policies:
        risk = x[:, 0] if policy["method"] == "uncertainty_only" else scores["A7_U_D_V"]
        choices.append((policy, accept(risk, pred, policy["source_threshold"])))
    return scores, choices


def evaluate(scores, choices, pred, y, identity):
    error = pred != y
    risk = []
    for name, s in scores.items():
        risk.append(
            dict(
                **identity,
                method=name,
                aurc=aurc(error, s),
                error_auc=roc_auc_score(error, s)
                if error.any() and not error.all()
                else np.nan,
                collapse=bool(np.std(s) < 1e-8)
            )
        )
    rows = []
    oracle = []
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    n_positive = int(y.sum())
    for policy, mask in choices:
        m = evaluate_selective_mask(y, pred, mask)
        tp = int(((pred == 1) & (y == 1) & mask).sum())
        loss = int(((pred == 1) & (y == 1) & ~mask).sum())
        cov, cap = policy["target_coverage"], policy["cap"]
        fpr = m["accepted_fpr"] if (mask & (y == 0)).any() else np.nan
        accepted_recall = m["accepted_recall"] if (mask & (y == 1)).any() else np.nan
        rows.append(
            dict(
                **identity,
                **policy,
                **m,
                mode="source_calibrated",
                accepted_tp=tp,
                total_attacks=n_positive,
                fpr_accepted=fpr,
                attack_recall_accepted=accepted_recall,
                auto_recall_loss=loss / n_positive,
                cap_pass=fpr <= cap,
                joint_pass=m["coverage"] >= cov and fpr <= cap and loss == 0
            )
        )
        if policy["method"] == "qacs_three_signal":
            budget = len(y) - int(np.ceil(cov * len(y)))
            remaining = max(0, fp - budget)
            bound = remaining / (remaining + tn) if remaining + tn else 1.0
            oracle.append(
                dict(
                    experiment=identity["experiment"],
                    seed=identity["seed"],
                    coverage=cov,
                    fp=fp,
                    tn=tn,
                    max_inspections=budget,
                    best_possible_fpr=bound,
                    feasible=bound <= cap,
                )
            )
    return risk, rows, oracle
