"""Real model backends: sentence embeddings, entailment, and a small local LLM.

Everything else in `core/` takes plain callables, so this is the only file that needs
PyTorch. Models load on first use and share one lock, because they share one GPU.

Model files are stored under $HF_HOME (the start scripts point it at the D: drive).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from core.scoring.propagation import attention_reliance

GPU_LOCK = threading.RLock()
MAX_CLAIM_TOKENS = 200
MAX_PAIR_CHARS = 2_200  # about 512 tokens, where the entailment model stops reading
BATCH_CHARS = 13_000


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class _LRU(OrderedDict[Any, Any]):
    """Scores repeat a lot (same sentence, same document), so remember recent ones."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self._size = size

    def remember(self, key: Any, value: Any) -> None:
        self[key] = value
        self.move_to_end(key)
        if len(self) > self._size:
            self.popitem(last=False)


class SemanticEmbedder:
    """text -> unit vector, by meaning rather than spelling."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=_device())
        self._cache = _LRU(20_000)

    def batch(self, texts: Sequence[str]) -> list[np.ndarray]:
        with GPU_LOCK:
            todo = [t for t in dict.fromkeys(texts) if t not in self._cache]
            fresh: dict[str, np.ndarray] = {}
            if todo:
                vectors = self._model.encode(todo, normalize_embeddings=True, batch_size=32)
                fresh = {
                    t: np.asarray(v, dtype=np.float32) for t, v in zip(todo, vectors, strict=True)
                }
            out = [fresh[t] if t in fresh else self._cache[t] for t in texts]
            for t, v in fresh.items():
                self._cache.remember(t, v)
            return out

    def __call__(self, text: str) -> np.ndarray:
        return self.batch([text])[0]


class NliModel:
    """(premise, hypothesis) -> probability that the premise entails the hypothesis."""

    def __init__(
        self, model_name: str = "MoritzLaurer/deberta-v3-large-zeroshot-v2.0", batch_size: int = 16
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.batch_size = batch_size
        self._device = _device()
        self._tok = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        self._model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=dtype)
        self._model.to(self._device).eval()
        labels = {str(v).lower(): int(k) for k, v in self._model.config.id2label.items()}
        self._entail_id = labels["entailment"]
        self._cache = _LRU(50_000)

    def batch(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        import torch

        with GPU_LOCK:
            todo = [p for p in dict.fromkeys(pairs) if p not in self._cache]
            todo.sort(key=lambda p: len(p[0]) + len(p[1]))  # similar lengths: less padding
            fresh: dict[tuple[str, str], float] = {}
            for chunk in self._batches(todo):
                enc = self._tok(
                    [p for p, _ in chunk],
                    [self._clip(h) for _, h in chunk],
                    padding=True,
                    truncation="only_first",  # never cut the claim being checked
                    max_length=512,
                    return_tensors="pt",
                ).to(self._device)
                with torch.inference_mode():
                    probs = self._model(**enc).logits.float().softmax(dim=-1)[:, self._entail_id]
                fresh.update(zip(chunk, probs.cpu().tolist(), strict=True))
            out = [fresh[p] if p in fresh else self._cache[p] for p in pairs]
            for p, v in fresh.items():
                self._cache.remember(p, v)
            return out

    def _batches(self, pairs: list[tuple[str, str]]) -> Iterator[list[tuple[str, str]]]:
        """Fewer pairs per batch when they are long, so that the GPU memory is enough."""
        batch: list[tuple[str, str]] = []
        for pair in pairs:  # sorted by length, so the last one is the longest
            longest = min(len(pair[0]) + len(pair[1]), MAX_PAIR_CHARS)
            full = len(batch) == self.batch_size or (len(batch) + 1) * longest > BATCH_CHARS
            if batch and full:
                yield batch
                batch = []
            batch.append(pair)
        if batch:
            yield batch

    def _clip(self, claim: str) -> str:
        """A single "sentence" can be pages of code or formulas. Judge its beginning, so
        that there is always room for the evidence."""
        if len(claim) <= MAX_CLAIM_TOKENS:  # a token is at least one character
            return claim
        ids = self._tok(
            claim, add_special_tokens=False, truncation=True, max_length=MAX_CLAIM_TOKENS
        )
        return str(self._tok.decode(ids["input_ids"]))

    def forget(self) -> None:
        self._cache.clear()

    def __call__(self, premise: str, hypothesis: str) -> float:
        return self.batch([(premise, hypothesis)])[0]


class LocalLLM:
    """A small instruction-tuned model, loaded in 4-bit so it fits a 4 GB GPU."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        max_new_tokens: int = 96,
        sample_temperature: float = 1.0,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.sample_temperature = sample_temperature
        self._tok = AutoTokenizer.from_pretrained(model_name)
        kwargs: dict[str, Any] = {"dtype": torch.float32}
        if torch.cuda.is_available():
            kwargs = {
                "device_map": {"": 0},
                "dtype": torch.bfloat16,  # float16 overflows to NaN in this model's attention
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                ),
            }
        self._model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).eval()

    def _chat(self, prompt: str) -> str:
        return str(
            self._tok.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        )

    def _generate(self, prompt: str, n: int, temperature: float, max_new_tokens: int) -> list[str]:
        import torch

        with GPU_LOCK, torch.inference_mode():
            enc = self._tok(self._chat(prompt), return_tensors="pt").to(self._model.device)
            sampling: dict[str, Any] = {
                "do_sample": False,
                "temperature": None,
                "top_p": None,
                "top_k": None,
            }
            if temperature > 0:
                sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.95}
            out = self._model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                num_return_sequences=n,
                pad_token_id=self._tok.eos_token_id,
                **sampling,
            )
            new = out[:, enc["input_ids"].shape[1] :]
            return [t.strip() for t in self._tok.batch_decode(new, skip_special_tokens=True)]

    def __call__(self, prompt: str, max_new_tokens: int | None = None) -> str:
        """Deterministic answer (greedy decoding)."""
        return self._generate(prompt, 1, 0.0, max_new_tokens or self.max_new_tokens)[0]

    def sample(self, prompt: str, k: int, max_new_tokens: int = 64) -> list[str]:
        """k random answers to the same prompt, generated as one batch."""
        return self._generate(prompt, k, self.sample_temperature, max_new_tokens)

    def attention_alpha(self, prompt: str, output: str, inputs: dict[str, str]) -> dict[str, float]:
        """Eq. 6: how much of the attention behind `output` fell on each earlier output.

        `inputs` maps predecessor id -> its text inside `prompt`, in prompt order. Positions
        come from the tokenizer's character offsets, so the spans are exact. Attention is
        averaged over heads and layers, and reduced layer by layer to save GPU memory.
        """
        import torch

        head = self._chat(prompt)
        full = head + output
        enc = self._tok(full, return_tensors="pt", return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")[0].tolist()
        n_ctx = next(i for i, (s, e) in enumerate(offsets) if e > s and s >= len(head))

        spans: dict[str, tuple[int, int]] = {}
        base = head.index(prompt)
        end = len(prompt)
        for pred, text in reversed(inputs.items()):  # back to front: two may be identical
            at = prompt.rfind(text, 0, end) if text else -1
            if at < 0:
                raise ValueError(f"output of step {pred!r} does not appear in the prompt")
            lo, hi = base + at, base + at + len(text)
            hit = [i for i, (s, e) in enumerate(offsets[:n_ctx]) if e > s and s < hi and e > lo]
            spans[pred] = (hit[0], hit[-1] + 1)
            end = at

        rows: list[np.ndarray] = []

        def keep_output_rows(_module: Any, _args: Any, result: Any) -> Any:
            # Row t-1 is the distribution that produced token t.
            weights = result[1][0, :, n_ctx - 1 : -1, :n_ctx]
            rows.append(weights.float().mean(dim=0).cpu().numpy())
            return (result[0], None, *result[2:])

        with GPU_LOCK, torch.inference_mode():
            previous = self._model.config._attn_implementation
            self._model.set_attn_implementation("eager")  # the fast path hides the weights
            hooks = [
                layer.self_attn.register_forward_hook(keep_output_rows)
                for layer in self._model.model.layers
            ]
            try:
                self._model.model(**enc.to(self._model.device), use_cache=False)
            finally:
                for hook in hooks:
                    hook.remove()
                self._model.set_attn_implementation(previous)
        return attention_reliance(np.mean(rows, axis=0), spans)
