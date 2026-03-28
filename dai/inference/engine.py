
from mlx_lm import generate, load, stream_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler

from dai.config import (
    ADAPTERS_DIR,
    MAX_TOKENS,
    REPETITION_PENALTY,
    TEMPERATURE,
)
from dai.utils import model_path as resolve_model_path


class InferenceEngine:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self._adapter_mtime: float | None = None
        self._sampler = make_sampler(temp=TEMPERATURE)
        self._logits_processors = make_logits_processors(
            repetition_penalty=REPETITION_PENALTY,
        )

    def load_model(self):
        adapter_path = ADAPTERS_DIR / "adapters.safetensors"
        adapter_config = ADAPTERS_DIR / "adapter_config.json"

        if adapter_path.exists() and adapter_config.exists():
            self.model, self.tokenizer = load(
                resolve_model_path(),
                adapter_path=str(ADAPTERS_DIR),
            )
            self._adapter_mtime = adapter_path.stat().st_mtime
        else:
            self.model, self.tokenizer = load(resolve_model_path())
            self._adapter_mtime = None

    def maybe_reload_adapter(self):
        adapter_path = ADAPTERS_DIR / "adapters.safetensors"
        if not adapter_path.exists():
            return

        current_mtime = adapter_path.stat().st_mtime
        if current_mtime != self._adapter_mtime:
            self.model, self.tokenizer = load(
                resolve_model_path(),
                adapter_path=str(ADAPTERS_DIR),
            )
            self._adapter_mtime = current_mtime

    def generate_stream(self, messages: list[dict], max_tokens: int = MAX_TOKENS,
                        tools: list[dict] | None = None):
        kwargs = dict(tokenize=False, add_generation_prompt=True)
        if tools:
            kwargs["tools"] = tools

        prompt = self.tokenizer.apply_chat_template(messages, **kwargs)

        for response in stream_generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=self._sampler,
            logits_processors=self._logits_processors,
        ):
            yield response.text

    def generate(self, messages: list[dict], max_tokens: int = MAX_TOKENS,
                 tools: list[dict] | None = None, temperature: float | None = None) -> str:
        kwargs = dict(tokenize=False, add_generation_prompt=True)
        if tools:
            kwargs["tools"] = tools

        prompt = self.tokenizer.apply_chat_template(messages, **kwargs)

        sampler = self._sampler
        if temperature is not None:
            sampler = make_sampler(temp=temperature)

        return generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            logits_processors=self._logits_processors,
            verbose=False,
        )
