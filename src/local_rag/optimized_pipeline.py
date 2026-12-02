"""Strict options for the current sequential retrieval pipeline."""

def validate_options(*, rerank=False, use_cache=True, cache_only=False, extractive_only=False,
                     prompt_limit=1800, output_tokens=350, max_cards=8):
    if any(type(value) is not bool for value in (rerank, use_cache, cache_only, extractive_only)):
        raise ValueError("Retrieval switches must be booleans")
    if cache_only and not use_cache:
        raise ValueError("cache_only cannot be combined with disabled caching")
    if type(output_tokens) is not int or not 64 <= output_tokens <= 800:
        raise ValueError("output_tokens must be an integer from 64 to 800")
    if type(prompt_limit) is not int or not 256 <= prompt_limit <= 4096-output_tokens-256:
        raise ValueError("prompt_limit must fit the verified 4096-token context with output/overhead reserves")
    if type(max_cards) is not int or not 1 <= max_cards <= 32:
        raise ValueError("max_cards must be an integer from 1 to 32")
    return {"rerank": rerank, "use_cache": use_cache, "cache_only": cache_only,
            "extractive_only": extractive_only,
            "prompt_limit": prompt_limit, "output_tokens": output_tokens, "max_cards": max_cards,
            "support_output_tokens": 100, "context_limit": 4096}

