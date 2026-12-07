"""The language-model call that writes the podium explanation (brief section 4.c).

Part B builds the facts and the prompt (prediction/explain.py: persona, context JSON, task); this module
only sends that prompt to a model. When the call fails, the interface shows "API connection error" and
the explanation falls back to `fallback_text`, the same facts as plain sentences.
"""

from llm.client import to_messages
from llm.models import EXPLANATION_MODEL, MODELS
from prediction.explain import fallback_text

MAX_TOKENS = 1200      # two short paragraphs, plus room for a reasoning model's reasoning


def max_tokens(model):
    info = MODELS.get(model)
    small = info is not None and info.context_window <= 8192     # ALLaM: the prompt needs most of its 4K
    return info.max_output_tokens if small else MAX_TOKENS


def explain(client, prompt, context, model=EXPLANATION_MODEL):
    result = client.chat(model, to_messages(prompt), max_tokens=max_tokens(model))
    return {"model": model, "prompt": prompt, "result": result,
            "text": result.text if result.ok else fallback_text(context), "fallback": not result.ok,
            "user_message": result.user_message}
