from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    """Per-request sampling configuration.

    Defaults are the "no-op" values (greedy / no truncation) so callers that
    only set ``temperature`` keep the old behaviour. The OpenAI server resolves
    omitted request fields against the model's ``generation_config.json``
    defaults before building this object.
    """

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0          # <= 0 disables top-k truncation
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    max_tokens: int = 64
    ignore_eos: bool = False

    def __post_init__(self):
        assert self.temperature >= 0.0, "temperature must be non-negative"
        assert 0.0 <= self.top_p <= 1.0, "top_p must be in [0, 1]"
        assert 0.0 <= self.min_p <= 1.0, "min_p must be in [0, 1]"
        assert self.repetition_penalty > 0.0, "repetition_penalty must be positive"
        if self.top_k < 0:
            self.top_k = 0

    @property
    def has_penalties(self) -> bool:
        return (self.repetition_penalty != 1.0
                or self.presence_penalty != 0.0
                or self.frequency_penalty != 0.0)
