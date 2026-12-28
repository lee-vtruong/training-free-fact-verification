"""Distribution Sensitivity and Metric Reliability Analysis for SVNCKH -> arXiv Extension.

Uses existing claim-level prediction logs (no GPU required) to run:
1. Class-balanced subsampling (1,000 Monte Carlo draws of n=40 per class = 160 claims/draw).
2. Controlled label distribution shift under multiple redistribution strategies:
   - Proportional non-Refuted redistribution (pi_prop)
   - Equal non-Refuted redistribution (pi_eq, passing through exact Uniform at p=0.25)
   - Crossover threshold pi_Ref* estimation with 2,000-draw paired claim bootstrap 95% CI.
3. Metric ranking reversal + 2,000-draw paired bootstrap ranking stability & rank-correlation CIs.
4. Claim-level prediction transition matrices & Helped/Harmed breakdown.
5. Error overlap, prediction agreement (kappa), and oracle complementarity analysis.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import kendalltau, spearmanr

CANONICAL_CLASSES = [
    "Supported",
    "Refuted",
    "Not Enough Evidence",
    "Conflicting Evidence/Cherrypicking",
]
SHORT_NAMES = {
    "Supported": "Supp",
    "Refuted": "Ref",
    "Not Enough Evidence": "NEI",
    "Conflicting Evidence/Cherrypicking": "Conf",
}


def load_predictions() -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load paired claim-level predictions across B0, G2 (m20d) and F0-F4 (m20i)."""
    by_arm: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)

    m20d_path = Path("outputs/m20d-contrastive-verification-v1/predictions.jsonl")
    with open(m20d_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["arm"] in ("B0", "G2"):
                arm_label = "B0 (Zero-Shot)" if r["arm"] == "B0" else "G2 (Gold ICL)"
                by_arm[arm_label][r["sample_id"]] = {
                    "sample_id": r["sample_id"],
                    "gold": r["gold_label"],
                    "pred": r.get("parsed_verdict"),
                }

    m20i_map = {
        "F0_neutral_expl": "F0 (Neutral)",
        "F1_header_only": "F1 (Header)",
        "F2_observed_mistake": "F2 (Mistake-Only)",
        "F3_full_historical_error": "F3 (Hist. Error)",
        "F4_matched_placebo": "F4 (Placebo)",
    }
    m20i_path = Path("outputs/m20i-mechanism-ablation-v1/predictions.jsonl")
    with open(m20i_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            arm_label = m20i_map[r["arm_name"]]
            by_arm[arm_label][r["sample_id"]] = {
                "sample_id": r["sample_id"],
                "gold": r["gold_label"],
                "pred": r.get("parsed_verdict"),
            }

    ref_ids = by_arm["F0 (Neutral)"]
    for sid, rec in ref_ids.items():
        by_arm["Always-Refuted"][sid] = {
            "sample_id": sid,
            "gold": rec["gold"],
            "pred": "Refuted",
        }

    return dict(by_arm)


def compute_confusion_matrix(records: List[Tuple[str, str]]) -> np.ndarray:
    """4x5 confusion matrix: rows = gold (CANONICAL_CLASSES), cols = pred (4 classes + unparseable)."""
    idx = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
    cm = np.zeros((4, 5), dtype=np.int64)
    for g, p in records:
        gi = idx[g]
        pi = idx.get(p, 4)
        cm[gi, pi] += 1
    return cm


def metrics_from_cm(cm: np.ndarray) -> Dict[str, Any]:
    """Compute Accuracy, BalAcc, Macro-F1, Weighted-F1, Cohen's kappa, and Multiclass MCC from 4x5 cm."""
    total = float(cm.sum())
    if total == 0:
        return {}
    cm4 = cm[:, :4].astype(np.float64)
    row_sums = cm.sum(axis=1).astype(np.float64)
    col_sums = cm4.sum(axis=0).astype(np.float64)
    tp = np.diag(cm4)

    acc = float(tp.sum() / total)
    recalls = np.divide(tp, row_sums, out=np.zeros(4), where=row_sums > 0)
    precisions = np.divide(tp, col_sums, out=np.zeros(4), where=col_sums > 0)
    f1s = np.divide(
        2 * precisions * recalls,
        precisions + recalls,
        out=np.zeros(4),
        where=(precisions + recalls) > 0,
    )
    bal_acc = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))
    weighted_f1 = float(np.sum(f1s * row_sums) / total)

    all_col_sums = cm.sum(axis=0).astype(np.float64)
    p_o = acc
    p_e = float(np.sum(row_sums * all_col_sums[:4]) / (total * total))
    kappa = (p_o - p_e) / (1.0 - p_e) if (1.0 - p_e) > 0 else 0.0

    c_correct = float(tp.sum())
    s = total
    p_k = all_col_sums[:4]
    t_k = row_sums
    num = c_correct * s - float(np.sum(p_k * t_k))
    den1 = s * s - float(np.sum(p_k * p_k))
    den2 = s * s - float(np.sum(t_k * t_k))
    mcc = num / math.sqrt(den1 * den2) if den1 > 0 and den2 > 0 else 0.0

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "cohen_kappa": kappa,
        "mcc": mcc,
        "recalls": recalls,
    }


def run_class_balanced_subsampling(
    by_arm: Dict[str, Dict[str, Dict[str, Any]]],
    n_draws: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exp 1: Monte Carlo stratified balanced subsampling (n=40 per class -> 160 claims/draw)."""
    rng = np.random.default_rng(seed)
    sample_ids_by_class: Dict[str, List[str]] = defaultdict(list)
    ref_arm = by_arm["F0 (Neutral)"]
    for sid, rec in sorted(ref_arm.items()):
        sample_ids_by_class[rec["gold"]].append(sid)

    n_min = min(len(v) for v in sample_ids_by_class.values())
    arms = list(by_arm.keys())
    draw_accs: Dict[str, List[float]] = {a: [] for a in arms}
    draw_f1s: Dict[str, List[float]] = {a: [] for a in arms}

    for _ in range(n_draws):
        chosen_ids = []
        for cls in CANONICAL_CLASSES:
            pool = sample_ids_by_class[cls]
            if len(pool) == n_min:
                chosen_ids.extend(pool)
            else:
                idx = rng.choice(len(pool), size=n_min, replace=False)
                chosen_ids.extend([pool[i] for i in idx])

        for arm in arms:
            recs = [(by_arm[arm][sid]["gold"], by_arm[arm][sid]["pred"]) for sid in chosen_ids]
            m = metrics_from_cm(compute_confusion_matrix(recs))
            draw_accs[arm].append(m["accuracy"])
            draw_f1s[arm].append(m["macro_f1"])

    summary = {}
    for arm in arms:
        accs = np.array(draw_accs[arm]) * 100.0
        f1s = np.array(draw_f1s[arm])
        summary[arm] = {
            "bal_sub_acc_mean": float(np.mean(accs)),
            "bal_sub_acc_std": float(np.std(accs, ddof=1)),
            "bal_sub_acc_emp95": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
            "bal_sub_f1_mean": float(np.mean(f1s)),
            "bal_sub_f1_std": float(np.std(f1s, ddof=1)),
            "bal_sub_f1_emp95": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
        }

    win_rates = {}
    for a, b in [
        ("F3 (Hist. Error)", "F0 (Neutral)"),
        ("F4 (Placebo)", "F0 (Neutral)"),
        ("F1 (Header)", "F0 (Neutral)"),
        ("F1 (Header)", "F3 (Hist. Error)"),
        ("F3 (Hist. Error)", "G2 (Gold ICL)"),
    ]:
        diff_acc = np.array(draw_accs[a]) - np.array(draw_accs[b])
        diff_f1 = np.array(draw_f1s[a]) - np.array(draw_f1s[b])
        win_rates[f"{a} > {b}"] = {
            "acc_win_rate": float(np.mean(diff_acc > 0)),
            "mean_delta_acc_pp": float(np.mean(diff_acc) * 100.0),
            "delta_acc_emp95": [
                float(np.percentile(diff_acc * 100.0, 2.5)),
                float(np.percentile(diff_acc * 100.0, 97.5)),
            ],
            "f1_win_rate": float(np.mean(diff_f1 > 0)),
            "mean_delta_f1": float(np.mean(diff_f1)),
        }

    return {"n_per_class": n_min, "n_draws": n_draws, "arms": summary, "pairwise_win_rates": win_rates}


def reweight_confusion_matrix(cm: np.ndarray, target_priors: List[float]) -> np.ndarray:
    row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
    probs = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)
    priors = np.array(target_priors, dtype=np.float64).reshape(4, 1)
    return probs * priors


def solve_crossover(recalls_a: np.ndarray, recalls_b: np.ndarray, non_ref_weights: np.ndarray) -> float | None:
    """Solve for pi_Ref* in [0, 1] where Acc(A, pi) == Acc(B, pi).

    Acc(arm, p) = p * R_Ref + (1 - p) * R_nonref, where R_nonref = sum_{c!=Ref} w_c * R_c.
    """
    r_ref_a, r_ref_b = float(recalls_a[1]), float(recalls_b[1])
    non_ref_a = float(non_ref_weights[0] * recalls_a[0] + non_ref_weights[1] * recalls_a[2] + non_ref_weights[2] * recalls_a[3])
    non_ref_b = float(non_ref_weights[0] * recalls_b[0] + non_ref_weights[1] * recalls_b[2] + non_ref_weights[2] * recalls_b[3])

    d_ref = r_ref_a - r_ref_b
    d_non = non_ref_a - non_ref_b
    denom = d_non - d_ref
    if abs(denom) < 1e-12:
        return None
    p_star = d_non / denom
    if 0.0 <= p_star <= 1.0:
        return float(p_star)
    return None


def run_label_distribution_shift(
    by_arm: Dict[str, Dict[str, Dict[str, Any]]],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exp 2: Target regimes, two redistribution strategies (prop & eq), and crossover bootstrap CIs."""
    regimes = {
        "Natural AVeriTeC": [147 / 550, 317 / 550, 46 / 550, 40 / 550],
        "Uniform Balanced": [0.25, 0.25, 0.25, 0.25],
        "Supported-Skewed": [317 / 550, 147 / 550, 46 / 550, 40 / 550],
        "Indeterminate-Heavy": [0.20, 0.20, 0.30, 0.30],
    }

    arms = list(by_arm.keys())
    cms = {}
    recalls_by_arm = {}
    for arm in arms:
        recs = [(v["gold"], v["pred"]) for v in by_arm[arm].values()]
        cms[arm] = compute_confusion_matrix(recs)
        recalls_by_arm[arm] = metrics_from_cm(cms[arm])["recalls"]

    regime_results = {}
    for rname, priors in regimes.items():
        regime_results[rname] = {}
        for arm in arms:
            rw_cm = reweight_confusion_matrix(cms[arm], priors)
            m = metrics_from_cm(rw_cm)
            regime_results[rname][arm] = {
                "accuracy": m["accuracy"] * 100.0,
                "macro_f1": m["macro_f1"],
                "mcc": m["mcc"],
            }

    non_ref_base = np.array([147.0, 46.0, 40.0])
    w_prop = non_ref_base / non_ref_base.sum()
    w_eq = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])

    sweep_grid = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    sweep_prop, sweep_eq = {}, {}
    for pi_ref in sweep_grid:
        rem = 1.0 - pi_ref
        priors_p = [float(rem * w_prop[0]), float(pi_ref), float(rem * w_prop[1]), float(rem * w_prop[2])]
        priors_e = [float(rem * w_eq[0]), float(pi_ref), float(rem * w_eq[1]), float(rem * w_eq[2])]
        sweep_prop[str(pi_ref)] = {}
        sweep_eq[str(pi_ref)] = {}
        for arm in arms:
            sweep_prop[str(pi_ref)][arm] = {"accuracy": metrics_from_cm(reweight_confusion_matrix(cms[arm], priors_p))["accuracy"] * 100.0}
            sweep_eq[str(pi_ref)][arm] = {"accuracy": metrics_from_cm(reweight_confusion_matrix(cms[arm], priors_e))["accuracy"] * 100.0}

    sids = sorted(by_arm["F0 (Neutral)"].keys())
    n_claims = len(sids)
    rng = np.random.default_rng(seed)

    idx_map = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
    gold_arr = np.array([idx_map[by_arm["F0 (Neutral)"][sid]["gold"]] for sid in sids], dtype=np.int64)
    correct_arr = {
        arm: np.array([1 if by_arm[arm][sid]["pred"] == by_arm[arm][sid]["gold"] else 0 for sid in sids], dtype=np.int64)
        for arm in ["F0 (Neutral)", "F1 (Header)", "F3 (Hist. Error)", "F4 (Placebo)"]
    }

    crossover_pairs = [
        ("F3 (Hist. Error)", "F1 (Header)"),
        ("F3 (Hist. Error)", "F0 (Neutral)"),
        ("F4 (Placebo)", "F1 (Header)"),
        ("F4 (Placebo)", "F0 (Neutral)"),
    ]
    crossovers: Dict[str, Any] = {}
    for strategy_name, w_vec in [("proportional", w_prop), ("equal", w_eq)]:
        crossovers[strategy_name] = {}
        for a, b in crossover_pairs:
            pt = solve_crossover(recalls_by_arm[a], recalls_by_arm[b], w_vec)
            boot_vals = []
            valid_count = 0
            for _ in range(n_boot):
                b_idx = rng.integers(0, n_claims, size=n_claims)
                g_b = gold_arr[b_idx]
                counts_g = np.bincount(g_b, minlength=4).astype(np.float64)
                rec_a = np.bincount(g_b, weights=correct_arr[a][b_idx], minlength=4) / np.maximum(counts_g, 1.0)
                rec_b = np.bincount(g_b, weights=correct_arr[b][b_idx], minlength=4) / np.maximum(counts_g, 1.0)
                p_b = solve_crossover(rec_a, rec_b, w_vec)
                if p_b is not None:
                    boot_vals.append(p_b * 100.0)
                    valid_count += 1
            crossovers[strategy_name][f"{a} vs {b}"] = {
                "point_pct": pt * 100.0 if pt is not None else None,
                "boot_valid_rate": valid_count / n_boot,
                "boot_ci95_pct": [float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5))] if boot_vals else None,
            }

    with open("outputs/m20k_multiseed_placebo/multiseed_summary.json", "r", encoding="utf-8") as f:
        m20k = json.load(f)

    multiseed_shift = {}
    for rname, priors in regimes.items():
        multiseed_shift[rname] = {}
        for arm_key, arm_label in [
            ("F0_neutral_expl", "F0 (Neutral)"),
            ("F3_full_historical_error", "F3 (Hist. Error)"),
            ("F4_matched_placebo", "F4 (Placebo)"),
        ]:
            accs = []
            for seed_str, seed_data in m20k["per_seed_results"].items():
                pc = seed_data[arm_key]["per_class"]
                recalls = [pc[c]["recall"] for c in CANONICAL_CLASSES]
                accs.append(sum(p * r for p, r in zip(priors, recalls)) * 100.0)
            multiseed_shift[rname][arm_label] = {
                "mean_acc": float(np.mean(accs)),
                "std_acc": float(np.std(accs, ddof=1)),
            }

    return {
        "regimes": regime_results,
        "sweep_prop": sweep_prop,
        "sweep_eq": sweep_eq,
        "crossovers": crossovers,
        "multiseed_regimes": multiseed_shift,
    }


def run_metric_ranking_reversal(
    by_arm: Dict[str, Dict[str, Dict[str, Any]]],
    subsampling_res: Dict[str, Any],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exp 3: Rank all arms + 2,000-draw paired bootstrap ranking stability & rank-correlation CIs."""
    arms = list(by_arm.keys())
    table = {}
    for arm in arms:
        recs = [(v["gold"], v["pred"]) for v in by_arm[arm].values()]
        m = metrics_from_cm(compute_confusion_matrix(recs))
        table[arm] = {
            "raw_acc": m["accuracy"] * 100.0,
            "weighted_f1": m["weighted_f1"],
            "macro_f1": m["macro_f1"],
            "bal_acc": m["balanced_accuracy"] * 100.0,
            "bal_sub_acc": subsampling_res["arms"][arm]["bal_sub_acc_mean"],
            "mcc": m["mcc"],
            "kappa": m["cohen_kappa"],
        }

    metrics = ["raw_acc", "weighted_f1", "macro_f1", "bal_acc", "bal_sub_acc", "mcc", "kappa"]
    ranks: Dict[str, Dict[str, int]] = {arm: {} for arm in arms}
    for met in metrics:
        sorted_arms = sorted(arms, key=lambda a: table[a][met], reverse=True)
        for rank_idx, a in enumerate(sorted_arms, start=1):
            ranks[a][met] = rank_idx

    prompt_arms = [a for a in arms if a != "Always-Refuted"]
    correlations_all, correlations_prompt = {}, {}
    raw_vals_all = [table[a]["raw_acc"] for a in arms]
    raw_vals_prompt = [table[a]["raw_acc"] for a in prompt_arms]

    for met in metrics:
        vals_all = [table[a][met] for a in arms]
        vals_prompt = [table[a][met] for a in prompt_arms]
        rho_all, p_rho_all = spearmanr(raw_vals_all, vals_all)
        tau_all, p_tau_all = kendalltau(raw_vals_all, vals_all)
        rho_p, p_rho_p = spearmanr(raw_vals_prompt, vals_prompt)
        tau_p, p_tau_p = kendalltau(raw_vals_prompt, vals_prompt)
        correlations_all[met] = {"spearman_rho": float(rho_all), "spearman_p": float(p_rho_all), "kendall_tau": float(tau_all)}
        correlations_prompt[met] = {"spearman_rho": float(rho_p), "spearman_p": float(p_rho_p), "kendall_tau": float(tau_p)}

    sids = sorted(by_arm["F0 (Neutral)"].keys())
    n_claims = len(sids)
    rng = np.random.default_rng(seed)

    idx_map = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
    gold_arr = np.array([idx_map[by_arm["F0 (Neutral)"][sid]["gold"]] for sid in sids], dtype=np.int64)
    pred_arr = {
        arm: np.array([idx_map.get(by_arm[arm][sid]["pred"], 4) for sid in sids], dtype=np.int64)
        for arm in arms
    }

    rank1_counts = {met: Counter() for met in ["raw_acc", "bal_acc", "macro_f1"]}
    boot_rhos_7 = []
    boot_rhos_8 = []

    for _ in range(n_boot):
        b_idx = rng.integers(0, n_claims, size=n_claims)
        g_b = gold_arr[b_idx]
        b_scores = {}
        for arm in arms:
            p_b = pred_arr[arm][b_idx]
            cm_flat = np.bincount(g_b * 5 + p_b, minlength=20)
            cm = cm_flat.reshape(4, 5)
            m = metrics_from_cm(cm)
            b_scores[arm] = {
                "raw_acc": m["accuracy"],
                "bal_acc": m["balanced_accuracy"],
                "macro_f1": m["macro_f1"],
            }
        for met in ["raw_acc", "bal_acc", "macro_f1"]:
            best_arm = max(prompt_arms, key=lambda a: b_scores[a][met])
            rank1_counts[met][best_arm] += 1

        r_all, _ = spearmanr([b_scores[a]["raw_acc"] for a in arms], [b_scores[a]["bal_acc"] for a in arms])
        r_7, _ = spearmanr([b_scores[a]["raw_acc"] for a in prompt_arms], [b_scores[a]["bal_acc"] for a in prompt_arms])
        boot_rhos_8.append(r_all)
        boot_rhos_7.append(r_7)

    rank1_probs = {
        met: {arm: rank1_counts[met][arm] / n_boot * 100.0 for arm in prompt_arms}
        for met in ["raw_acc", "bal_acc", "macro_f1"]
    }

    return {
        "metrics_table": table,
        "ranks": ranks,
        "correlations_all_8": correlations_all,
        "correlations_prompt_7": correlations_prompt,
        "bootstrap_rank1_prob_pct": rank1_probs,
        "bootstrap_rho_raw_vs_bal_8": [float(np.percentile(boot_rhos_8, 2.5)), float(np.percentile(boot_rhos_8, 97.5))],
        "bootstrap_rho_raw_vs_bal_7": [float(np.percentile(boot_rhos_7, 2.5)), float(np.percentile(boot_rhos_7, 97.5))],
    }


def run_transition_analysis(by_arm: Dict[str, Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    pairs = [
        ("F0 (Neutral)", "F3 (Hist. Error)"),
        ("F0 (Neutral)", "F4 (Placebo)"),
        ("F0 (Neutral)", "F1 (Header)"),
        ("F3 (Hist. Error)", "F4 (Placebo)"),
        ("G2 (Gold ICL)", "F3 (Hist. Error)"),
    ]
    results = {}
    sids = sorted(by_arm["F0 (Neutral)"].keys())

    for a_from, a_to in pairs:
        helped_by_class = Counter()
        harmed_by_class = Counter()
        total_changed = 0
        for sid in sids:
            g = by_arm[a_from][sid]["gold"]
            p1 = by_arm[a_from][sid]["pred"] or "INVALID"
            p2 = by_arm[a_to][sid]["pred"] or "INVALID"
            if p1 != p2:
                total_changed += 1
            c1, c2 = (p1 == g), (p2 == g)
            if not c1 and c2:
                helped_by_class[SHORT_NAMES[g]] += 1
            elif c1 and not c2:
                harmed_by_class[SHORT_NAMES[g]] += 1
        results[f"{a_from} -> {a_to}"] = {
            "total_changed": total_changed,
            "pct_changed": total_changed / len(sids) * 100.0,
            "helped_total": sum(helped_by_class.values()),
            "harmed_total": sum(harmed_by_class.values()),
            "helped_by_class": dict(helped_by_class),
            "harmed_by_class": dict(harmed_by_class),
        }
    return results


def run_error_overlap(by_arm: Dict[str, Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    arms = ["B0 (Zero-Shot)", "G2 (Gold ICL)", "F0 (Neutral)", "F1 (Header)", "F2 (Mistake-Only)", "F3 (Hist. Error)", "F4 (Placebo)"]
    sids = sorted(by_arm["F0 (Neutral)"].keys())
    error_sets = {a: {sid for sid in sids if by_arm[a][sid]["pred"] != by_arm[a][sid]["gold"]} for a in arms}
    correct_sets = {a: set(sids) - error_sets[a] for a in arms}

    pairwise = {}
    for i, a1 in enumerate(arms):
        for a2 in arms[i + 1 :]:
            e1, e2 = error_sets[a1], error_sets[a2]
            jaccard = len(e1 & e2) / len(e1 | e2)
            agree = sum(1 for sid in sids if by_arm[a1][sid]["pred"] == by_arm[a2][sid]["pred"])
            p_o = agree / len(sids)
            c1 = Counter(by_arm[a1][sid]["pred"] for sid in sids)
            c2 = Counter(by_arm[a2][sid]["pred"] for sid in sids)
            p_e = sum((c1[k] / len(sids)) * (c2[k] / len(sids)) for k in set(c1) | set(c2))
            kappa = (p_o - p_e) / (1.0 - p_e) if (1.0 - p_e) > 0 else 0.0
            oracle_union = len(correct_sets[a1] | correct_sets[a2]) / len(sids) * 100.0
            pairwise[f"{a1} vs {a2}"] = {"error_jaccard": jaccard, "pred_agreement_pct": p_o * 100.0, "pred_kappa": kappa, "oracle_union_acc": oracle_union}

    f_arms = ["F0 (Neutral)", "F1 (Header)", "F2 (Mistake-Only)", "F3 (Hist. Error)", "F4 (Placebo)"]
    oracle_5 = set().union(*(correct_sets[a] for a in f_arms))
    unsolved_5 = set.intersection(*(error_sets[a] for a in f_arms))
    return {"pairwise": pairwise, "factorial_oracle_union_acc": len(oracle_5) / len(sids) * 100.0, "factorial_always_wrong_count": len(unsolved_5), "factorial_always_wrong_pct": len(unsolved_5) / len(sids) * 100.0}


def main() -> None:
    out_dir = Path("outputs/svnckh_arxiv_extension")
    out_dir.mkdir(parents=True, exist_ok=True)
    by_arm = load_predictions()
    exp1 = run_class_balanced_subsampling(by_arm)
    exp2 = run_label_distribution_shift(by_arm)
    exp3 = run_metric_ranking_reversal(by_arm, exp1)
    exp4 = run_transition_analysis(by_arm)
    exp5 = run_error_overlap(by_arm)

    report = {
        "exp1_class_balanced_subsampling": exp1,
        "exp2_label_distribution_shift": exp2,
        "exp3_metric_ranking_reversal": exp3,
        "exp4_prediction_transitions": exp4,
        "exp5_error_overlap": exp5,
    }
    with open(out_dir / "robustness_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== CROSSOVER BOOTSTRAP (pi_Refuted % where F3/F4 == F1/F0) ===")
    for strat, d in exp2["crossovers"].items():
        print(f"  Strategy: {strat}")
        for pair, v in d.items():
            pt_s = f"{v['point_pct']:.2f}%" if v["point_pct"] is not None else "None"
            print(f"    {pair:<35}: pt={pt_s}, valid={v['boot_valid_rate']*100:.1f}%, 95% CI={v['boot_ci95_pct']}")

    print("\n=== EQUAL REDISTRIBUTION SWEEP AT pi_Refuted=0.25 (Should match Uniform!) ===")
    for arm, v in exp2["sweep_eq"]["0.25"].items():
        print(f"  {arm:<20}: {v['accuracy']:.2f}% (Table IV Uniform: {exp2['regimes']['Uniform Balanced'][arm]['accuracy']:.2f}%)")

    print("\n=== BOOTSTRAP RANK #1 PROBABILITIES (7 Prompt Arms, 2000 draws) ===")
    for met, probs in exp3["bootstrap_rank1_prob_pct"].items():
        top = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:4]
        print(f"  {met:<10}: " + ", ".join(f"{a}={p:.1f}%" for a, p in top))
    print("  Bootstrap 95% CI for rho(RawAcc, BalAcc) [8 systems]:", exp3["bootstrap_rho_raw_vs_bal_8"])
    print("  Bootstrap 95% CI for rho(RawAcc, BalAcc) [7 arms]:   ", exp3["bootstrap_rho_raw_vs_bal_7"])


if __name__ == "__main__":
    main()
