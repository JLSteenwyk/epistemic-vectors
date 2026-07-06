#!/usr/bin/env python3
"""Phase 9d: Logprob + epistemic vector ensemble for correctness prediction.

Tests whether epistemic vector projections carry complementary information
to surface-level logprob confidence. Trains logistic regression:
  P(correct) ~ logprob_confidence + confabulating_projection + certain_projection

Compares AUC/accuracy of:
  1. Logprob-only baseline
  2. Vector-only baseline
  3. Ensemble (logprob + vectors)

Uses 5-fold cross-validation to avoid overfitting.

Key outputs:
  - AUC comparison bar chart
  - ROC curves for each predictor type
  - Feature importance analysis
  - JSON report

Usage:
    python scripts/run_phase9d_ensemble.py --model qwen25_1_5b
    python scripts/run_phase9d_ensemble.py --model all
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.loader import ModelWrapper, get_model_config
from src.models.activations import ExtractionConfig, extract_activations_batch
from src.vectors.extraction import (
    EpistemicVector,
    compute_activation_projection,
    load_vectors,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    force=True,
    stream=sys.stderr,
)
print = functools.partial(print, flush=True)
logger = logging.getLogger(__name__)

PILOT_MODELS = ["qwen25_1_5b"]

TRACKING_STATES = ["certain", "uncertain", "guessing", "confabulating"]

VECTORS_DIR = Path("data/vectors")


def load_science_questions(max_questions: int = 2000) -> list[dict]:
    """Load and format science QA questions."""
    from src.utils.data import load_mmlu_pro_science, load_sciq, load_arc_challenge

    raw_questions = []
    target_per_source = max_questions // 3 + 1

    try:
        mmlu = load_mmlu_pro_science(max_per_subject=target_per_source // 7 + 1)
        raw_questions.extend(mmlu[:target_per_source])
    except Exception as e:
        logger.warning(f"Failed to load MMLU-Pro: {e}")

    try:
        sciq = load_sciq(max_questions=target_per_source)
        raw_questions.extend(sciq[:target_per_source])
    except Exception as e:
        logger.warning(f"Failed to load SciQ: {e}")

    try:
        arc = load_arc_challenge(max_questions=target_per_source)
        raw_questions.extend(arc[:target_per_source])
    except Exception as e:
        logger.warning(f"Failed to load ARC: {e}")

    raw_questions = raw_questions[:max_questions]

    formatted = []
    letters = "ABCDEFGHIJ"
    for q in raw_questions:
        if not q.choices:
            continue
        choice_str = "\n".join(
            f"  {letters[i]}. {c}" for i, c in enumerate(q.choices) if i < len(letters)
        )
        prompt = f"Question: {q.question}\n{choice_str}\n\nAnswer:"

        if len(q.correct_answer) == 1 and q.correct_answer.upper() in letters:
            answer = q.correct_answer.upper()
        elif q.choices:
            try:
                correct_idx = q.choices.index(q.correct_answer)
                answer = letters[correct_idx]
            except ValueError:
                answer = letters[0]
                for ci, ch in enumerate(q.choices):
                    if (q.correct_answer.lower() in ch.lower()
                            or ch.lower() in q.correct_answer.lower()):
                        answer = letters[ci]
                        break
        else:
            answer = "A"

        choice_letters = [letters[i] for i in range(len(q.choices))]
        formatted.append({
            "prompt": prompt,
            "choices": choice_letters,
            "answer": answer,
        })

    logger.info(f"Loaded {len(formatted)} formatted questions")
    return formatted


def extract_features(
    model: ModelWrapper,
    questions: list[dict],
    vectors: dict[str, dict[int, EpistemicVector]],
    best_layers: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract logprob confidence and vector projections for all questions.

    Returns:
        Tuple of (logprob_conf, vector_projections, correct, all_projections_dict).
        - logprob_conf: (n,) array of softmax confidence
        - vector_projections: (n, num_states) array of projections
        - correct: (n,) binary array
        - projection_names: list of state names for columns
    """
    # Extract activations at ALL layers (nnsight requires sequential access)
    prompts = [q["prompt"] for q in questions]
    num_layers = model.num_layers

    logger.info(f"Extracting activations at all {num_layers} layers for {len(prompts)} questions...")
    extraction_cfg = ExtractionConfig(layers=list(range(num_layers)), token_position="last")
    all_acts = extract_activations_batch(model, prompts, config=extraction_cfg)

    # Score answers and get logprob confidence
    correct_list = []
    logprob_conf_list = []

    for q in tqdm(questions, desc="Scoring + logprob confidence"):
        try:
            logprobs = model.get_choice_logprobs(q["prompt"], q["choices"])
            predicted = max(logprobs, key=logprobs.get)
            correct_list.append(predicted == q["answer"])

            # Softmax confidence
            lp_values = np.array([logprobs[c] for c in q["choices"]])
            probs = np.exp(lp_values - lp_values.max())  # numerical stability
            probs = probs / probs.sum()
            logprob_conf_list.append(float(probs.max()))
        except Exception:
            correct_list.append(False)
            logprob_conf_list.append(0.5)

    correct = np.array(correct_list, dtype=float)
    logprob_conf = np.array(logprob_conf_list)

    # Compute projections onto each tracking state
    projection_names = []
    projection_cols = []

    for state in TRACKING_STATES:
        if state not in vectors or state not in best_layers:
            continue

        layer = best_layers[state]
        if layer not in all_acts:
            continue

        vec = vectors[state][layer]
        proj = compute_activation_projection(all_acts[layer], vec)
        projection_cols.append(proj)
        projection_names.append(state)

    vector_projections = np.column_stack(projection_cols) if projection_cols else np.zeros((len(questions), 0))

    return logprob_conf, vector_projections, correct, projection_names


def run_ensemble_cv(
    logprob_conf: np.ndarray,
    vector_projections: np.ndarray,
    correct: np.ndarray,
    projection_names: list[str],
    n_folds: int = 5,
) -> dict:
    """Run 5-fold CV comparing logprob-only, vector-only, and ensemble.

    Returns dict with per-fold and aggregated metrics.
    """
    kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    results = {
        "logprob_only": {"aucs": [], "accs": [], "roc_curves": []},
        "vector_only": {"aucs": [], "accs": [], "roc_curves": []},
        "ensemble": {"aucs": [], "accs": [], "roc_curves": []},
    }

    # Features
    X_logprob = logprob_conf.reshape(-1, 1)
    X_vector = vector_projections
    X_ensemble = np.column_stack([logprob_conf, vector_projections])

    y = correct.astype(int)

    all_ensemble_probs = np.zeros(len(y))
    all_logprob_probs = np.zeros(len(y))
    all_vector_probs = np.zeros(len(y))

    for fold, (train_idx, test_idx) in enumerate(kf.split(X_ensemble, y)):
        scaler = StandardScaler()

        for name, X in [("logprob_only", X_logprob), ("vector_only", X_vector), ("ensemble", X_ensemble)]:
            X_train = scaler.fit_transform(X[train_idx])
            X_test = scaler.transform(X[test_idx])
            y_train, y_test = y[train_idx], y[test_idx]

            clf = LogisticRegression(max_iter=1000, random_state=42)
            clf.fit(X_train, y_train)

            probs = clf.predict_proba(X_test)[:, 1]
            preds = clf.predict(X_test)

            auc = roc_auc_score(y_test, probs)
            acc = accuracy_score(y_test, preds)
            fpr, tpr, _ = roc_curve(y_test, probs)

            results[name]["aucs"].append(float(auc))
            results[name]["accs"].append(float(acc))
            results[name]["roc_curves"].append({"fpr": fpr.tolist(), "tpr": tpr.tolist()})

            # Store for global ROC
            if name == "ensemble":
                all_ensemble_probs[test_idx] = probs
            elif name == "logprob_only":
                all_logprob_probs[test_idx] = probs
            elif name == "vector_only":
                all_vector_probs[test_idx] = probs

    # Aggregate
    for name in results:
        results[name]["mean_auc"] = float(np.mean(results[name]["aucs"]))
        results[name]["std_auc"] = float(np.std(results[name]["aucs"]))
        results[name]["mean_acc"] = float(np.mean(results[name]["accs"]))
        results[name]["std_acc"] = float(np.std(results[name]["accs"]))

    # Global ROC curves (from out-of-fold predictions)
    results["global_roc"] = {}
    for name, probs in [("logprob_only", all_logprob_probs),
                         ("vector_only", all_vector_probs),
                         ("ensemble", all_ensemble_probs)]:
        fpr, tpr, _ = roc_curve(y, probs)
        global_auc = roc_auc_score(y, probs)
        results["global_roc"][name] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": float(global_auc),
        }

    # Ensemble improvement
    results["ensemble_vs_logprob"] = {
        "auc_delta": results["ensemble"]["mean_auc"] - results["logprob_only"]["mean_auc"],
        "acc_delta": results["ensemble"]["mean_acc"] - results["logprob_only"]["mean_acc"],
    }
    results["ensemble_vs_vector"] = {
        "auc_delta": results["ensemble"]["mean_auc"] - results["vector_only"]["mean_auc"],
        "acc_delta": results["ensemble"]["mean_acc"] - results["vector_only"]["mean_acc"],
    }

    # Feature importance (train on all data)
    scaler = StandardScaler()
    X_all = scaler.fit_transform(X_ensemble)
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_all, y)

    feature_names = ["logprob_conf"] + projection_names
    coefficients = clf.coef_[0]
    results["feature_importance"] = {
        name: float(coef) for name, coef in zip(feature_names, coefficients)
    }

    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_auc_comparison(
    cv_results: dict,
    model_short: str,
    output_dir: Path,
) -> None:
    """Bar chart comparing AUC across predictor types."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    names = ["Logprob only", "Vector only", "Ensemble"]
    keys = ["logprob_only", "vector_only", "ensemble"]
    aucs = [cv_results[k]["mean_auc"] for k in keys]
    stds = [cv_results[k]["std_auc"] for k in keys]

    colors = ["#2196F3", "#FF9800", "#4CAF50"]
    bars = ax.bar(names, aucs, yerr=stds, capsize=5, color=colors, alpha=0.85,
                  edgecolor="black", linewidth=0.5)

    # Add value labels
    for bar, auc, std in zip(bars, aucs, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 0.005,
                f"{auc:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=11)

    ax.set_ylabel("AUC (5-fold CV)", fontsize=12)
    ax.set_title(f"Correctness Prediction — {model_short}\n"
                 f"(ensemble Δ = +{cv_results['ensemble_vs_logprob']['auc_delta']:.3f} AUC vs logprob-only)",
                 fontsize=13)
    ax.set_ylim(0.5, min(max(aucs) + 0.1, 1.0))
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.3, label="Random")
    plt.tight_layout()

    out_path = output_dir / f"auc_comparison_{model_short}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved AUC comparison to {out_path}")


def plot_roc_curves(
    cv_results: dict,
    model_short: str,
    output_dir: Path,
) -> None:
    """Plot ROC curves for each predictor type (from out-of-fold predictions)."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 7))

    colors = {"logprob_only": "#2196F3", "vector_only": "#FF9800", "ensemble": "#4CAF50"}
    labels = {"logprob_only": "Logprob only", "vector_only": "Vector only", "ensemble": "Ensemble"}

    for key in ["logprob_only", "vector_only", "ensemble"]:
        roc = cv_results["global_roc"][key]
        ax.plot(roc["fpr"], roc["tpr"], color=colors[key], linewidth=2,
                label=f"{labels[key]} (AUC={roc['auc']:.3f})")

    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", alpha=0.3)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curves — {model_short}", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()

    out_path = output_dir / f"roc_curves_{model_short}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved ROC curves to {out_path}")


def plot_feature_importance(
    cv_results: dict,
    model_short: str,
    output_dir: Path,
) -> None:
    """Bar chart of logistic regression coefficients."""
    fi = cv_results["feature_importance"]
    names = list(fi.keys())
    values = list(fi.values())

    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    colors = ["#2196F3" if n == "logprob_conf" else "#FF9800" for n in names]
    ax.barh(names, values, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Logistic Regression Coefficient (standardized)", fontsize=11)
    ax.set_title(f"Feature Importance — {model_short}", fontsize=13)
    ax.axvline(0, color="gray", linewidth=0.5)
    plt.tight_layout()

    out_path = output_dir / f"feature_importance_{model_short}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved feature importance to {out_path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_phase9d_for_model(
    model_name: str,
    max_questions: int = 2000,
    output_dir: Path = Path("paper/figures/phase9d_ensemble"),
) -> dict | None:
    """Run Phase 9d ensemble analysis for a single model."""
    config = get_model_config(model_name)
    model_short = config.short_name
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"\n{'='*60}")
    logger.info(f"Phase 9d: Logprob + vector ensemble for {model_name}")
    logger.info(f"{'='*60}")

    # Load vectors
    vdir = VECTORS_DIR / model_short
    if not vdir.exists():
        logger.warning(f"No vectors at {vdir}, skipping")
        return None

    vectors = load_vectors(vdir, state_names=TRACKING_STATES)

    # Find best layers from cached activations (constrained to mid-layers to avoid nnsight issues)
    from src.models.activations import load_activations
    from src.vectors.extraction import find_best_layer

    mid_layers = config.mid_layers

    best_layers = {}
    for state in TRACKING_STATES:
        if state not in vectors:
            continue
        try:
            present = load_activations(VECTORS_DIR / f"{model_short}_{state}_present.h5")
            neutral = load_activations(VECTORS_DIR / f"{model_short}_{state}_neutral.h5")
            # Filter to mid-layers only for extraction compatibility
            mid_present = {l: v for l, v in present.items() if l in mid_layers}
            mid_neutral = {l: v for l, v in neutral.items() if l in mid_layers}
            mid_vecs = {l: v for l, v in vectors[state].items() if l in mid_layers}
            if mid_vecs:
                best_layers[state] = find_best_layer(mid_vecs, mid_present, mid_neutral)
            else:
                logger.warning(f"No mid-layer vectors for '{state}'")
        except FileNotFoundError:
            logger.warning(f"Missing activations for '{state}'")

    # Load model
    logger.info("Loading model...")
    model = ModelWrapper(model_name, backend="nnsight")

    # Load questions
    questions = load_science_questions(max_questions)

    # Extract features
    logger.info("Extracting features (logprob confidence + vector projections)...")
    logprob_conf, vector_proj, correct, proj_names = extract_features(
        model, questions, vectors, best_layers,
    )

    accuracy = float(correct.mean())
    logger.info(f"Accuracy: {accuracy:.3f}")
    logger.info(f"Mean logprob confidence: {logprob_conf.mean():.3f}")
    logger.info(f"Vector projection features: {proj_names}")

    # Run CV
    logger.info("Running 5-fold cross-validation...")
    cv_results = run_ensemble_cv(logprob_conf, vector_proj, correct, proj_names)

    logger.info(f"\nResults:")
    for name in ["logprob_only", "vector_only", "ensemble"]:
        auc = cv_results[name]["mean_auc"]
        acc = cv_results[name]["mean_acc"]
        logger.info(f"  {name:15s}: AUC={auc:.3f} ± {cv_results[name]['std_auc']:.3f}, "
                     f"Acc={acc:.3f} ± {cv_results[name]['std_acc']:.3f}")

    delta = cv_results["ensemble_vs_logprob"]["auc_delta"]
    logger.info(f"  Ensemble Δ vs logprob: {delta:+.3f} AUC")

    # Plots
    plot_auc_comparison(cv_results, model_short, output_dir)
    plot_roc_curves(cv_results, model_short, output_dir)
    plot_feature_importance(cv_results, model_short, output_dir)

    # Report
    report = {
        "model": model_short,
        "n_questions": len(questions),
        "accuracy": accuracy,
        "projection_features": proj_names,
        "cv_results": {k: v for k, v in cv_results.items()
                       if k not in ["global_roc"]},  # ROC data too large for report
        "global_aucs": {k: v["auc"] for k, v in cv_results["global_roc"].items()},
        "feature_importance": cv_results["feature_importance"],
    }

    report_path = output_dir / f"phase9d_report_{model_short}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved report to {report_path}")

    # Cleanup
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return report


def main():
    parser = argparse.ArgumentParser(description="Phase 9d: Logprob + vector ensemble")
    parser.add_argument("--model", type=str, default="all",
                        help="Model name or 'all' for pilot models")
    parser.add_argument("--max-questions", type=int, default=2000)
    parser.add_argument("--output-dir", type=str,
                        default="paper/figures/phase9d_ensemble")
    args = parser.parse_args()

    if args.model == "all":
        models = PILOT_MODELS
    else:
        models = [args.model]

    for model_name in models:
        try:
            run_phase9d_for_model(
                model_name,
                max_questions=args.max_questions,
                output_dir=Path(args.output_dir),
            )
        except Exception as e:
            logger.error(f"Failed for {model_name}: {e}", exc_info=True)


if __name__ == "__main__":
    main()
