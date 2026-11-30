"""Word-level features shared by training and prediction."""
import unicodedata

def punctuation(word):
    # check every character so tokens like "..." count as punctuation too
    return bool(word) and all(unicodedata.category(c).startswith("P") for c in word)

def _word_features(word):
    """Describe the token itself, preserving case for capitalization features."""
    lower = word.lower()

    # count only letters so the hyphen in "nag-march" does not affect the vowel ratio
    letters = sum(c.isalpha() for c in word)

    features = {
        "length": len(word),
        "capitalized": word[:1].isupper(),
        "all_caps": word.isupper(),
        "has_digit": any(c.isdigit() for c in word),
        "punctuation": punctuation(word),
        "vowel_ratio": sum(c in "aeiou" for c in lower) / max(letters, 1),
    }

    # count a, n, and g separately (even when they appear apart in the word)
    for letter in "ang":
        features["count_" + letter] = lower.count(letter)
    # check the start and end of the word for patterns like "nag" and "ing"
    for prefix in ("mag", "nag", "pag", "pina", "na"):
        features["prefix_" + prefix] = lower.startswith(prefix)
    for suffix in ("ng", "ang", "ing", "tion"):
        features["suffix_" + suffix] = lower.endswith(suffix)

    return features

def _character_grams(word):
    """Collect alphabetic spelling patterns within the token."""
    lower = word.lower()
    features = {}

    # Take 2 or 3 letters at a time (for "kita", the pairs are ki, it, and ta)
    for size in (2, 3):
        for start in range(len(lower) - size + 1):
            gram = lower[start:start + size]
            # Skip groups that cross a hyphen or contain a digit
            if gram.isalpha():
                features[f"gram{size}_{gram}"] = True

    return features

def _neighbor_features(tokens, i):
    """Describe adjacent tokens within this sentence."""
    features = {}

    for side, index in (("previous", i - 1), ("next", i + 1)):
        # Check the index first so the first word never picks up the last word as its neighbor
        boundary = not 0 <= index < len(tokens)
        features[side + "_boundary"] = boundary
        if not boundary:
            neighbor = tokens[index]
            features[side + "_ending"] = neighbor[-2:].lower()
            features[side + "_capitalized"] = neighbor[:1].isupper()
            features[side + "_punctuation"] = punctuation(neighbor)

    return features

def extract_features(tokens, i, *, ngrams=True, context=True):
    """Build one feature row. Switches support validation experiments."""
    word = tokens[i]
    features = _word_features(word)

    # Turn these groups on or off to compare their validation scores
    if ngrams:
        features.update(_character_grams(word))
    if context:
        features.update(_neighbor_features(tokens, i))

    return features