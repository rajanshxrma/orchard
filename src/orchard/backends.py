"""On-device model backends for `type: llm` / `type: branch` workflow steps.

Two backends, chosen deliberately per step rather than globally:

- "afm": Apple's on-device Foundation Models (via langchain-apple-foundation-models).
  Slower (~6.5s/call, measured) but supports real tool-calling and structured
  output -- use it for steps that need to reason about tools or produce
  schema-conformant data.
- "mlx": a local MLX model (Llama-3.2-3B-Instruct-4bit). Much faster (~1.3s for
  50 tokens, measured) with no tool-calling -- use it for plain generate/
  summarize/classify steps where raw speed matters more than tool access.

Both backends expose the same `.generate(prompt) -> str` interface so the
compiler doesn't need to know which one it's talking to.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

MLX_MODEL_ID = "mlx-community/Llama-3.2-3B-Instruct-4bit"


class Backend(Protocol):
    def generate(self, prompt: str) -> str: ...


class AFMBackend:
    """Wraps ChatAppleFoundationModels for single-turn generate calls."""

    def __init__(self, instructions: str | None = None):
        from langchain_apple_foundation_models import ChatAppleFoundationModels

        self._llm = ChatAppleFoundationModels(instructions=instructions)

    def generate(self, prompt: str) -> str:
        result = self._llm.invoke(prompt)
        return result.content


class MLXBackend:
    """Wraps a local MLX model, loaded once and cached across calls."""

    def __init__(self, model_id: str = MLX_MODEL_ID):
        from mlx_lm import load

        self._model, self._tokenizer = load(model_id)

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        messages = [{"role": "user", "content": prompt}]
        formatted = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        from mlx_lm import generate as mlx_generate

        return mlx_generate(self._model, self._tokenizer, prompt=formatted, max_tokens=max_tokens, verbose=False)


@lru_cache(maxsize=None)
def _cached_mlx_backend() -> MLXBackend:
    return MLXBackend()


def get_backend(name: str, instructions: str | None = None) -> Backend:
    if name == "afm":
        # Not cached: instructions can differ per-step, and AFM sessions are cheap to construct.
        return AFMBackend(instructions=instructions)
    if name == "mlx":
        # Cached: loading the model takes ~30s, must happen once per process, not once per step.
        return _cached_mlx_backend()
    raise ValueError(f"Unknown backend '{name}'. Expected 'afm' or 'mlx'.")
