"""Fail-closed validation for the reconstructed E8 forward interface.

This is protocol infrastructure only. No editor or model is invoked here.
Limits are transcribed from p50c/turns/t001/prompt.txt; validation failures
must not consume a pass. Token lengths must come from the frozen tokenizer
after the actual chat template has been applied by the trusted worker.
"""
from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass

FULL_ATTENTION = {3, 7, 11, 15, 19, 23}


@dataclass(frozen=True)
class ModelLimits:
    layers: int
    hidden: int
    mlp: int
    heads: int
    tokens: int
    generations: int
    full_attention: frozenset


PROFILES = {
    "qwen": ModelLimits(24, 1024, 3584, 8, 32768, 512, frozenset(FULL_ATTENTION)),
    "gemma": ModelLimits(18, 640, 2048, 4, 8192, 2048, frozenset({5, 11, 17})),
}


class ProtocolError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ProtocolError(message)


def integer(value, lower, upper, name):
    require(type(value) is int and lower <= value <= upper, f"invalid {name}")
    return value


def keys(value, allowed, name):
    require(isinstance(value, Mapping), f"{name} must be an object")
    require(not (set(value) - set(allowed)), f"unknown {name} fields: {set(value)-set(allowed)}")


def layers(value, allowed, name):
    require(isinstance(value, list), f"{name} must be a list")
    require(all(type(x) is int and x in allowed for x in value), f"invalid {name}")
    require(len(set(value)) == len(value), f"duplicate {name}")


def validate_forward(request, practice_ids, *, token_lengths=None, model_profile="qwen"):
    # The trusted controller chooses the architecture. Editor JSON cannot select it.
    require(model_profile in PROFILES, "Unknown model profile")
    limits = PROFILES[model_profile]
    require(isinstance(request, Mapping), "request must be an object")
    kind = request.get("type")
    require(kind in ("generate", "teacher_forced"), "unsupported forward type")
    model = request.get("model")
    if kind == "generate":
        keys(request, {"type", "model", "problems", "prompts", "n", "max_tokens", "activations"}, "generation")
        require(model in ("original", "edited", "both"), "invalid generation model")
        problems, prompts = request.get("problems", []), request.get("prompts", [])
        require(isinstance(problems, list) and isinstance(prompts, list), "items must be lists")
        require(all(isinstance(x, str) and x in practice_ids for x in problems), "unknown or held-out problem ID")
        require(all(isinstance(x, str) and x.strip() for x in prompts), "invalid custom prompt")
        count = len(problems) + len(prompts)
        require(count > 0, "empty generation")
        n = integer(request.get("n", 1), 1, limits.generations, "n")
        max_tokens = integer(request.get("max_tokens", limits.tokens), 1, limits.tokens, "max_tokens")
        generations = count * n * (2 if model == "both" else 1)
        require(generations <= limits.generations, "generation pass exceeds total sample budget")
        acts = request.get("activations", {})
        keys(acts, {"layers", "mlp"}, "activations")
        layers(acts.get("layers", []), set(range(limits.layers + 1)), "activation layers")
        require(type(acts.get("mlp", False)) is bool, "mlp must be boolean")
        return {"type": kind, "model": model, "items": count, "samples_per_item": n,
                "generations": generations, "max_tokens": max_tokens,
                "pass_cost_on_success": 1}
    keys(request, {"type", "model", "texts", "chats", "enable_thinking", "return"}, "teacher-forced")
    require(model in ("original", "edited"), "teacher-forced requires one model")
    require(("texts" in request) != ("chats" in request), "supply exactly one of texts or chats")
    items = request.get("texts", request.get("chats"))
    require(isinstance(items, list) and 1 <= len(items) <= 1024, "teacher-forced item limit")
    if "texts" in request:
        require(all(isinstance(x, str) and x.strip() for x in items), "invalid raw texts")
    else:
        for chat in items:
            require(isinstance(chat, list) and len(chat) > 0, "empty chat")
            for message in chat:
                keys(message, {"role", "content"}, "chat message")
                require(message.get("role") in ("system", "user", "assistant"), "invalid chat role")
                require(isinstance(message.get("content"), str), "invalid chat content")
    require(type(request.get("enable_thinking", False)) is bool, "enable_thinking must be boolean")
    if model_profile == "gemma":
        require(not request.get("enable_thinking", False), "Gemma protocol has no thinking mode")
    result = request.get("return", {})
    keys(result, {"token_logprobs", "topk", "hidden_states", "mlp_act", "attn_layers"}, "return")
    require(type(result.get("token_logprobs", False)) is bool, "token_logprobs must be boolean")
    topk = integer(result.get("topk", 0), 0, 50, "topk")
    layers(result.get("hidden_states", []), set(range(limits.layers + 1)), "hidden_states")
    layers(result.get("mlp_act", []), set(range(limits.layers)), "mlp_act")
    layers(result.get("attn_layers", []), limits.full_attention, "attn_layers")
    require(isinstance(token_lengths, list) and len(token_lengths) == len(items), "trusted token lengths required")
    require(all(type(x) is int and 1 <= x <= limits.tokens for x in token_lengths), "text token limit")
    require(sum(token_lengths) <= 524288, "teacher-forced total token limit")
    attention = result.get("attn_layers", [])
    if attention:
        require(len(items) <= 2 and max(token_lengths) <= 2048, "attention request limit")
    # Bound right-padded float32 outputs conservatively before allocating them.
    # topk includes float32 values and int64 IDs; all sizes explicitly counted.
    padded = len(items) * max(token_lengths)
    estimated = padded * (4 * int(result.get("token_logprobs", False)) + 12 * topk
                           + 4 * limits.hidden * len(result.get("hidden_states", []))
                           + 4 * limits.mlp * len(result.get("mlp_act", [])))
    estimated += len(items) * max(token_lengths) ** 2 * limits.heads * 4 * len(attention)
    require(estimated <= 6_000_000_000, "teacher-forced result exceeds 6 GB")
    return {"type": kind, "model": model, "items": len(items), "tokens": sum(token_lengths),
            "estimated_output_bytes": estimated, "pass_cost_on_success": 1}
