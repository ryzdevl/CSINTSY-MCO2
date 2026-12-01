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

def rule_tag(word):
    """Return a tag for tokens with a fixed answer, otherwise None."""
    # hashtags and mentions @
    if word.startswith("#") or word.startswith("@"):
        return "OTH"

    has_letter = False
    for c in word:
        if c.isalpha():
            has_letter = True
    if not has_letter:
        return "OTH"

    if "-" in word:
        before_hyphen = word.lower().split("-")[0]
        if before_hyphen in ("nag", "mag", "pag", "pinag", "na", "ma", "pina", "ipa", "ika"):
            return "FIL"

    return None


def _shape_features(tokens, i):
    """Capitalization patterns that help with names and acronyms."""
    word = tokens[i]
    features = {}

    first = (i == 0)

    features["first_in_sentence"] = first
    # a capital letter in the middle of a sentence often means a name
    features["capitalized_mid"] = word[:1].isupper() and not first
    # short all-caps words are often acronyms (DLSU and EDSA for exmples)
    features["short_all_caps"] = word.isupper() and 2 <= len(word) <= 5
    # long all-caps words are usually just shouting (CONSTRUCTION)
    features["long_all_caps"] = word.isupper() and len(word) > 5
    # the word itself, (Construction, Gerrard) are remembered so no worries na here
    features["word_" + word.lower()] = True

    return features

def extract_features(tokens, i, *, ngrams=True, context=True):
    """Build one feature row. Switches support validation experiments."""
    word = tokens[i]
    features = _word_features(word)
    features.update(_shape_features(tokens, i))

    # Turn these groups on or off to compare their validation scores
    if ngrams:
        features.update(_character_grams(word))
    if context:
        features.update(_neighbor_features(tokens, i))

    return features