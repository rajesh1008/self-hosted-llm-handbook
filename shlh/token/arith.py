"""Arithmetic about vocabularies: embedding memory, unembedding work, and tokens per word as a price factor."""


def embedding_params(vocab, d, tied):
    """Parameters in the input embedding plus the output unembedding (shared when tied)."""
    return vocab * d * (1 if tied else 2)


def embedding_gb(vocab, d, tied, bytes_per_param=2.0):
    return embedding_params(vocab, d, tied) * bytes_per_param / 1e9


def unembed_flops_per_token(vocab, d):
    """Multiply-adds to turn one final hidden state into V logits, counted as 2 FLOPs each."""
    return 2 * vocab * d


def tokens_for_words(words, fertility):
    """Tokens for a text of `words` words at a measured fertility (tokens per word)."""
    return words * fertility


def mix_fertility(fertility_by_lang, mix):
    """Word-weighted mean fertility for a language mix {lang: share of words}."""
    assert abs(sum(mix.values()) - 1.0) < 1e-9
    return sum(fertility_by_lang[l] * s for l, s in mix.items())


def price_per_million_words(usd_per_mtok, fertility):
    return usd_per_mtok * fertility


def rule_of_thumb_tokens(words, words_per_token=0.75):
    return words / words_per_token
