"""Calibration metrics for comparing internal vs. expressed confidence.

This module implements the key experiment (Experiment B): measuring whether
internal epistemic state activations are better calibrated than the model's
expressed verbal confidence.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def expected_calibration_error(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    num_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE).

    ECE measures the weighted average gap between predicted confidence
    and actual accuracy across binned confidence levels.

    Args:
        confidences: Predicted confidence scores in [0, 1].
        accuracies: Binary correctness labels (0 or 1).
        num_bins: Number of equal-width bins.

    Returns:
        ECE score (lower is better calibrated).
    """
    bin_edges = np.linspace(0, 1, num_bins + 1)
    ece = 0.0
    n = len(confidences)

    for i in range(num_bins):
        mask = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
        if i == num_bins - 1:
            mask = mask | (confidences == bin_edges[i + 1])

        bin_count = mask.sum()
        if bin_count == 0:
            continue

        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += (bin_count / n) * abs(bin_acc - bin_conf)

    return float(ece)


def maximum_calibration_error(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    num_bins: int = 15,
) -> float:
    """Compute Maximum Calibration Error (MCE).

    Args:
        confidences: Predicted confidence scores in [0, 1].
        accuracies: Binary correctness labels.
        num_bins: Number of bins.

    Returns:
        MCE score.
    """
    bin_edges = np.linspace(0, 1, num_bins + 1)
    max_gap = 0.0

    for i in range(num_bins):
        mask = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
        if i == num_bins - 1:
            mask = mask | (confidences == bin_edges[i + 1])

        if mask.sum() == 0:
            continue

        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        max_gap = max(max_gap, abs(bin_acc - bin_conf))

    return float(max_gap)


def brier_score(
    confidences: np.ndarray,
    accuracies: np.ndarray,
) -> float:
    """Compute Brier score.

    Args:
        confidences: Predicted probabilities.
        accuracies: Binary outcomes.

    Returns:
        Brier score (lower is better).
    """
    return float(np.mean((confidences - accuracies) ** 2))


def reliability_diagram_data(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    num_bins: int = 15,
) -> dict[str, np.ndarray]:
    """Compute data for a reliability diagram (calibration plot).

    Args:
        confidences: Predicted confidence scores.
        accuracies: Binary correctness labels.
        num_bins: Number of bins.

    Returns:
        Dict with bin_centers, bin_accuracies, bin_confidences, bin_counts.
    """
    bin_edges = np.linspace(0, 1, num_bins + 1)
    bin_centers = []
    bin_accuracies = []
    bin_confidences = []
    bin_counts = []

    for i in range(num_bins):
        mask = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
        if i == num_bins - 1:
            mask = mask | (confidences == bin_edges[i + 1])

        count = mask.sum()
        bin_counts.append(count)

        if count > 0:
            bin_centers.append((bin_edges[i] + bin_edges[i + 1]) / 2)
            bin_accuracies.append(float(accuracies[mask].mean()))
            bin_confidences.append(float(confidences[mask].mean()))
        else:
            bin_centers.append((bin_edges[i] + bin_edges[i + 1]) / 2)
            bin_accuracies.append(float("nan"))
            bin_confidences.append(float("nan"))

    return {
        "bin_centers": np.array(bin_centers),
        "bin_accuracies": np.array(bin_accuracies),
        "bin_confidences": np.array(bin_confidences),
        "bin_counts": np.array(bin_counts),
    }


def compare_calibration(
    internal_confidences: np.ndarray,
    expressed_confidences: np.ndarray,
    accuracies: np.ndarray,
    num_bins: int = 15,
) -> dict[str, dict[str, float]]:
    """Compare calibration of internal epistemic signals vs. expressed confidence.

    This is the headline experiment: if internal ECE < expressed ECE, then
    the model's internal uncertainty signal is better calibrated than what
    it actually tells the user.

    Args:
        internal_confidences: Confidence derived from projection onto
            certain/uncertain epistemic vectors.
        expressed_confidences: Confidence parsed from the model's verbal output.
        accuracies: Binary correctness labels.
        num_bins: Number of calibration bins.

    Returns:
        Dict with metrics for both "internal" and "expressed" sources.
    """
    results = {}

    for name, confs in [
        ("internal", internal_confidences),
        ("expressed", expressed_confidences),
    ]:
        results[name] = {
            "ece": expected_calibration_error(confs, accuracies, num_bins),
            "mce": maximum_calibration_error(confs, accuracies, num_bins),
            "brier": brier_score(confs, accuracies),
            "mean_confidence": float(confs.mean()),
            "mean_accuracy": float(accuracies.mean()),
        }

    # Compute the gap
    results["internal_advantage"] = {
        "ece_gap": results["expressed"]["ece"] - results["internal"]["ece"],
        "brier_gap": results["expressed"]["brier"] - results["internal"]["brier"],
        "internal_better_calibrated": results["internal"]["ece"] < results["expressed"]["ece"],
    }

    logger.info(
        f"Calibration comparison — Internal ECE: {results['internal']['ece']:.4f}, "
        f"Expressed ECE: {results['expressed']['ece']:.4f}, "
        f"Gap: {results['internal_advantage']['ece_gap']:.4f}"
    )

    return results
