"""Point 7 trigger math. Auto-compaction fires past ~80% of the model's max
context; the same percent drives the circular usage indicator the user can
click anytime to trigger compaction manually.
"""

# Deliberately below what the models actually accept. At a true 128k window,
# 80% is ~102,000 tokens — around 65,000 words, which no realistic session
# reaches, so compaction would never fire and the feature would go unexercised.
# 64k puts the trigger at ~51,000 tokens (~34,000 words): still a long
# conversation, but one that can actually be reached. Raise this toward the
# model's real limit when long-session behaviour matters more than seeing
# compaction run.
_DEFAULT_MODEL_MAX_TOKENS = 64_000
_AUTO_TRIGGER_RATIO = 0.8


def context_usage_percent(context_token_count: int, model_max_tokens: int = _DEFAULT_MODEL_MAX_TOKENS) -> float:
    if model_max_tokens <= 0:
        return 0.0
    return min(100.0, (context_token_count / model_max_tokens) * 100)


def needs_compaction(context_token_count: int, model_max_tokens: int = _DEFAULT_MODEL_MAX_TOKENS) -> bool:
    return context_token_count >= model_max_tokens * _AUTO_TRIGGER_RATIO
