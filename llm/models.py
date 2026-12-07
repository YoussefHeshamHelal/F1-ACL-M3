"""The language models compared in Part C (brief section 3.a: "Mix families and sizes").

All four are served by Groq on the free plan. `tools/check_groq.py` lists the models a key can use; on
7 December 2026 these were the only chat models available to the project key (the Llama models were not).
The limits are the ones Groq reported for the key (requests per day, tokens per minute).
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelInfo:
    id: str
    developer: str
    family: str
    size: str
    context_window: int
    tokens_per_minute: int
    requests_per_day: int
    max_output_tokens: int            # room for the answer (and the reasoning of reasoning models)
    extra: dict = field(default_factory=dict)   # model-specific request settings


MODELS = {
    m.id: m for m in [
        ModelInfo("openai/gpt-oss-120b", "OpenAI", "gpt-oss", "120B (mixture of experts, about 5B active)",
                  131072, 8000, 1000, 1024, {"reasoning_effort": "low"}),
        ModelInfo("openai/gpt-oss-20b", "OpenAI", "gpt-oss", "20B (mixture of experts, about 4B active)",
                  131072, 8000, 1000, 1024, {"reasoning_effort": "low"}),
        ModelInfo("qwen/qwen3.8-27b", "Alibaba Cloud", "Qwen", "27B", 131072, 8000, 1000, 1024),
        ModelInfo("allam-2-7b", "SDAIA", "ALLaM", "7B", 4096, 6000, 7000, 500),
    ]
}

MODEL_IDS = list(MODELS)

# The pair shown side by side when the chat opens, and the model that writes the podium explanation.
# Chosen from the first evaluation run (docs/part_c_llm_layer.md); the user can change the pair in the app.
DEFAULT_PAIR = ("openai/gpt-oss-120b", "qwen/qwen3.8-27b")
EXPLANATION_MODEL = "openai/gpt-oss-120b"

TEMPERATURE = 0.0     # the same prompt should give the same answer as far as the service allows
SEED = 42
