import re
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class QueryFilterConfig:
    # If you don't use audio, set use_audio=False and queries with audio-dependent cues are filtered.
    use_audio: bool = False

    # Basic length thresholds
    min_tokens: int = 3
    min_content_words: int = 3

    # Pronoun density thresholds
    pronoun_ratio_th: float = 0.35
    pronoun_min_count: int = 2

    # Whether to filter "mental state" queries (weakly visual)
    filter_mental: bool = True


_EN_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else",
    "to", "of", "in", "on", "at", "for", "with", "from", "as", "by", "about",
    "into", "over", "after", "before", "between", "through", "during", "without", "within",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "done",
    "have", "has", "had",
    "can", "could", "may", "might", "shall", "should", "will", "would", "must",
    "not", "no", "yes",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
}

# Pronouns / deictic words that often cause ambiguity (you can extend this list)
_EN_PRONOUNS = {
    "it", "this", "that", "these", "those",
    "he", "she", "they", "him", "her", "them",
    "his", "hers", "their", "theirs",
    "there", "here", "then", "such", "same",
}

# Audio-dependent cues (if you don't feed audio, these are often noisy supervision)
_EN_AUDIO_CUES = {
    "say", "says", "said", "tell", "tells", "told",
    "ask", "asks", "asked", "explain", "explains", "explained",
    "hear", "hears", "heard", "listen", "listens", "listened",
    "sound", "sounds", "sounded", "voice", "voices", "audio", "narration", "speaks", "speak", "speaking",
}

# Mental / non-visual states (often not visually grounded)
_EN_MENTAL = {
    "think", "thinks", "thought",
    "feel", "feels", "felt",
    "decide", "decides", "decided",
    "want", "wants", "wanted",
    "know", "knows", "knew", "known",
    "believe", "believes", "believed",
    "hope", "hopes", "hoped",
    "guess", "guesses", "guessed",
    "understand", "understands", "understood",
    "remember", "remembers", "remembered",
    "realize", "realizes", "realized",
    "imagine", "imagines", "imagined",
}

# A small set of visual/action cues; if present, we treat the query as more "visually grounded"
_VISUAL_ACTION_CUES = {
    "open", "close", "walk", "run", "pick", "take", "put", "place", "move", "turn",
    "enter", "leave", "cook", "cut", "pour", "throw", "carry", "push", "pull",
    "sit", "stand", "look", "see", "appear", "show", "grab", "drop",
}


def _tokenize(text: str) -> List[str]:
    """
    Simple tokenization for English-like queries.
    Keeps contractions: "don't" -> "don't".
    """
    text = text.lower().strip()
    # Keep letters and apostrophes as tokens
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text)


def should_filter_query(text: str, cfg: QueryFilterConfig = QueryFilterConfig()) -> bool:
    """
    Return True if the query should be filtered out (low-quality / ambiguous / audio-dependent).
    """
    if text is None:
        return True

    tokens = _tokenize(text)
    if len(tokens) < cfg.min_tokens:
        return True

    token_set = set(tokens)

    # 1) Pronoun density high
    pron_cnt = sum(1 for t in tokens if t in _EN_PRONOUNS)
    pron_ratio = pron_cnt / max(1, len(tokens))
    if pron_cnt >= cfg.pronoun_min_count and pron_ratio >= cfg.pronoun_ratio_th:
        return True

    # 2) Content words too few (approx: non-stopwords, excluding pronouns)
    content_cnt = sum(
        1 for t in tokens
        if (t not in _EN_STOPWORDS) and (t not in _EN_PRONOUNS)
    )
    if content_cnt < cfg.min_content_words:
        return True

    # 3) Audio-dependent cues
    if not cfg.use_audio:
        if any(t in _EN_AUDIO_CUES for t in tokens):
            return True

    # 4) Mental-state queries (weakly visual), but be conservative:
    #    only filter if it looks mainly mental and lacks visual/action cues.
    if cfg.filter_mental:
        has_mental = any(t in _EN_MENTAL for t in tokens)
        has_visual_action = any(t in _VISUAL_ACTION_CUES for t in tokens)
        if has_mental and (not has_visual_action):
            return True

    return False


# Optional: if you want debugging reasons, use this variant.
def should_filter_query_with_reason(text: str, cfg: QueryFilterConfig = QueryFilterConfig()) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    if text is None:
        return True, ["null_text"]

    tokens = _tokenize(text)
    if len(tokens) < cfg.min_tokens:
        return True, ["too_short"]

    pron_cnt = sum(1 for t in tokens if t in _EN_PRONOUNS)
    pron_ratio = pron_cnt / max(1, len(tokens))
    if pron_cnt >= cfg.pronoun_min_count and pron_ratio >= cfg.pronoun_ratio_th:
        reasons.append(f"high_pronoun_density({pron_cnt}/{len(tokens)}={pron_ratio:.2f})")

    content_cnt = sum(1 for t in tokens if (t not in _EN_STOPWORDS) and (t not in _EN_PRONOUNS))
    if content_cnt < cfg.min_content_words:
        reasons.append(f"too_few_content_words({content_cnt})")

    if not cfg.use_audio and any(t in _EN_AUDIO_CUES for t in tokens):
        reasons.append("audio_dependent")

    if cfg.filter_mental:
        has_mental = any(t in _EN_MENTAL for t in tokens)
        has_visual_action = any(t in _VISUAL_ACTION_CUES for t in tokens)
        if has_mental and (not has_visual_action):
            reasons.append("mental_state_nonvisual")

    return (len(reasons) > 0), reasons



