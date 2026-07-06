"""Activation steering for epistemic state manipulation.

Adds or subtracts epistemic state direction vectors during model inference
to causally test whether these representations drive behavior.

Supports both TransformerLens (hook-based) and nnsight (trace-based) backends.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch

from src.models.loader import ModelWrapper
from src.vectors.extraction import EpistemicVector

logger = logging.getLogger(__name__)


@dataclass
class SteeringConfig:
    """Configuration for activation steering experiments."""

    strength: float = 1.0  # multiplier for the direction vector
    target_layers: list[int] | None = None  # None = model's mid layers
    normalize_by_activation_norm: bool = True  # scale relative to activation magnitude


@dataclass
class SteeringResult:
    """Result of a single steered generation."""

    prompt: str
    generated_text: str
    state_name: str
    strength: float
    target_layers: list[int]


def _make_hook_fn(
    direction: torch.Tensor,
    strength: float,
    normalize_by_activation_norm: bool,
) -> callable:
    """Create a TransformerLens hook function for steering.

    Args:
        direction: Unit direction vector, shape (hidden_dim,).
        strength: Steering multiplier.
        normalize_by_activation_norm: If True, scale the steering vector
            relative to the norm of the current activations.

    Returns:
        Hook function compatible with TransformerLens.
    """
    def hook_fn(activations, hook):
        # activations shape: (batch, seq_len, hidden_dim)
        if normalize_by_activation_norm:
            act_norm = activations.norm(dim=-1, keepdim=True).mean()
            steering = direction * strength * act_norm
        else:
            steering = direction * strength
        return activations + steering

    return hook_fn


def steer_and_generate(
    model: ModelWrapper,
    prompt: str,
    vector: EpistemicVector,
    config: SteeringConfig | None = None,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
) -> SteeringResult:
    """Generate text with activation steering applied.

    Args:
        model: Loaded ModelWrapper.
        prompt: Input prompt.
        vector: Epistemic state vector to steer with.
        config: Steering configuration.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature (0 = greedy).

    Returns:
        SteeringResult with the generated text and metadata.
    """
    if config is None:
        config = SteeringConfig()

    target_layers = config.target_layers or model.mid_layers
    direction = torch.tensor(vector.direction, dtype=model.config.torch_dtype)
    direction = direction.to(model.device)

    if model.backend == "transformerlens":
        text = _steer_transformerlens(
            model, prompt, direction, target_layers, config, max_new_tokens, temperature
        )
    else:
        text = _steer_nnsight(
            model, prompt, direction, target_layers, config, max_new_tokens, temperature
        )

    return SteeringResult(
        prompt=prompt,
        generated_text=text,
        state_name=vector.state_name,
        strength=config.strength,
        target_layers=target_layers,
    )


def _steer_transformerlens(
    model: ModelWrapper,
    prompt: str,
    direction: torch.Tensor,
    target_layers: list[int],
    config: SteeringConfig,
    max_new_tokens: int,
    temperature: float,
) -> str:
    """Apply steering via TransformerLens hooks during generation."""
    hook_fns = []
    for layer in target_layers:
        hook_name = f"blocks.{layer}.hook_resid_post"
        hook_fn = _make_hook_fn(direction, config.strength, config.normalize_by_activation_norm)
        hook_fns.append((hook_name, hook_fn))

    input_ids = model.model.to_tokens(prompt)

    with model.model.hooks(fwd_hooks=hook_fns):
        output = model.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

    return model.model.to_string(output[0])


def _steer_nnsight(
    model: ModelWrapper,
    prompt: str,
    direction: torch.Tensor,
    target_layers: list[int],
    config: SteeringConfig,
    max_new_tokens: int,
    temperature: float,
) -> str:
    """Apply steering via nnsight tracing during generation."""
    inputs = model.tokenizer(prompt, return_tensors="pt").to(model.device)

    with model.model.generate(
        max_new_tokens=max_new_tokens,
        temperature=temperature if temperature > 0 else None,
        do_sample=temperature > 0,
    ) as generator:
        with generator.invoke(inputs["input_ids"]) as invoker:
            for layer in target_layers:
                hidden = model.model.model.layers[layer].output[0]
                if config.normalize_by_activation_norm:
                    act_norm = hidden.norm(dim=-1, keepdim=True).mean()
                    hidden[:] = hidden + direction * config.strength * act_norm
                else:
                    hidden[:] = hidden + direction * config.strength

    output_ids = generator.output
    return model.tokenizer.decode(output_ids[0], skip_special_tokens=True)


def run_steering_experiment(
    model: ModelWrapper,
    prompts: list[str],
    vector: EpistemicVector,
    strengths: list[float] | None = None,
    config: SteeringConfig | None = None,
    max_new_tokens: int = 256,
) -> list[SteeringResult]:
    """Run a full steering experiment across multiple prompts and strengths.

    Args:
        model: Loaded ModelWrapper.
        prompts: List of input prompts.
        vector: Epistemic state vector to steer with.
        strengths: List of steering strengths. Overrides config.strength.
        config: Base steering config.
        max_new_tokens: Max tokens per generation.

    Returns:
        List of SteeringResults for all prompt × strength combinations.
    """
    if config is None:
        config = SteeringConfig()

    if strengths is None:
        strengths = [config.strength]

    results = []
    total = len(prompts) * len(strengths)
    logger.info(
        f"Running steering experiment: {len(prompts)} prompts × "
        f"{len(strengths)} strengths = {total} generations"
    )

    for strength in strengths:
        cfg = SteeringConfig(
            strength=strength,
            target_layers=config.target_layers,
            normalize_by_activation_norm=config.normalize_by_activation_norm,
        )
        for prompt in prompts:
            result = steer_and_generate(
                model, prompt, vector, config=cfg, max_new_tokens=max_new_tokens
            )
            results.append(result)

    return results


def get_steered_logprobs(
    model: ModelWrapper,
    prompt: str,
    choices: list[str],
    vector: EpistemicVector,
    config: SteeringConfig | None = None,
) -> dict[str, float]:
    """Get choice log-probabilities with steering applied.

    Like ModelWrapper.get_choice_logprobs but with activation steering
    active during the forward pass.

    Args:
        model: Loaded ModelWrapper.
        prompt: Formatted question prompt.
        choices: Answer choice letters (e.g., ["A", "B", "C", "D"]).
        vector: Epistemic state vector to steer with.
        config: Steering configuration.

    Returns:
        Dict mapping each choice to its log-probability under steering.
    """
    if config is None:
        config = SteeringConfig()

    target_layers = config.target_layers or model.mid_layers
    direction = torch.tensor(vector.direction, dtype=model.config.torch_dtype)
    direction = direction.to(model.device)

    if model.backend == "transformerlens":
        return _steered_logprobs_tl(
            model, prompt, choices, direction, target_layers, config
        )
    else:
        return _steered_logprobs_nnsight(
            model, prompt, choices, direction, target_layers, config
        )


def _steered_logprobs_tl(
    model: ModelWrapper,
    prompt: str,
    choices: list[str],
    direction: torch.Tensor,
    target_layers: list[int],
    config: SteeringConfig,
) -> dict[str, float]:
    """Steered logprobs via TransformerLens hooks."""
    hook_fns = []
    for layer in target_layers:
        hook_name = f"blocks.{layer}.hook_resid_post"
        hook_fn = _make_hook_fn(direction, config.strength, config.normalize_by_activation_norm)
        hook_fns.append((hook_name, hook_fn))

    input_ids = model.model.to_tokens(prompt)

    with model.model.hooks(fwd_hooks=hook_fns):
        logits = model.model(input_ids)

    last_logits = logits[0, -1, :]
    log_probs = torch.nn.functional.log_softmax(last_logits, dim=-1)

    result = {}
    for choice in choices:
        token_ids = model.tokenizer.encode(choice, add_special_tokens=False)
        if token_ids:
            result[choice] = float(log_probs[token_ids[0]].cpu())
        else:
            result[choice] = float("-inf")
    return result


def _steered_logprobs_nnsight(
    model: ModelWrapper,
    prompt: str,
    choices: list[str],
    direction: torch.Tensor,
    target_layers: list[int],
    config: SteeringConfig,
) -> dict[str, float]:
    """Steered logprobs via nnsight tracing."""
    inputs = model.tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        with model.model.trace(inputs["input_ids"]) as tracer:
            for layer in target_layers:
                hidden = model.model.model.layers[layer].output[0]
                if config.normalize_by_activation_norm:
                    act_norm = hidden.norm(dim=-1, keepdim=True).mean()
                    hidden[:] = hidden + direction * config.strength * act_norm
                else:
                    hidden[:] = hidden + direction * config.strength

            logits = model.model.lm_head.output.save()

    last_logits = logits[0, -1, :]
    log_probs = torch.nn.functional.log_softmax(last_logits, dim=-1)

    result = {}
    for choice in choices:
        token_ids = model.tokenizer.encode(choice, add_special_tokens=False)
        if token_ids:
            result[choice] = float(log_probs[token_ids[0]].cpu())
        else:
            result[choice] = float("-inf")
    return result


def generate_random_control(
    hidden_dim: int,
    norm: float,
    seed: int = 42,
) -> np.ndarray:
    """Generate a random direction vector with matching norm for control experiments.

    Args:
        hidden_dim: Dimensionality of the vector.
        norm: Target norm (should match the epistemic vector's norm).
        seed: Random seed for reproducibility.

    Returns:
        Random unit vector scaled to the specified norm.
    """
    rng = np.random.RandomState(seed)
    vec = rng.randn(hidden_dim).astype(np.float32)
    vec = vec / np.linalg.norm(vec)
    return vec
