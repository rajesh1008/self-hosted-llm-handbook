"""Token budgets: the context window, the output limit and reasoning carried in history."""


def history_budget(num_ctx, system_tokens, max_tokens, tool_tokens=0):
    """Tokens left for conversation history and the current message."""
    return num_ctx - system_tokens - max_tokens - tool_tokens


def retained_reasoning_tokens(turns, reasoning_per_turn):
    """Extra prompt tokens summed over a session if every earlier turn's reasoning stays in history:
    turn t resends (t - 1) earlier reasonings, so the total is R * (0 + 1 + ... + (n - 1)) = R n (n - 1) / 2."""
    return reasoning_per_turn * turns * (turns - 1) // 2


def turns_until_full(num_ctx, fixed_tokens, per_turn_tokens):
    """Number of whole turns before the history alone reaches the window."""
    return max(0, (num_ctx - fixed_tokens) // per_turn_tokens)


def reasoning_seconds(tokens, decode_tok_s):
    return tokens / decode_tok_s
