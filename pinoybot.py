"""
pinoybot.py

PinoyBot: Filipino Code-Switched Language Identifier

This module provides the main tagging function for the PinoyBot project, which identifies the language of each word in a code-switched Filipino-English text. The function is designed to be called with a list of tokens and returns a list of tags ("ENG", "FIL", or "OTH").

Model training and feature extraction should be implemented in a separate script. The trained model should be saved and loaded here for prediction.
"""

import os
import pickle
import sys
from typing import List

try:
    from .features import extract_features, rule_tag
except ImportError:
    _DIR = os.path.dirname(os.path.abspath(__file__))
    if _DIR not in sys.path:
        sys.path.insert(0, _DIR)
    from features import extract_features, rule_tag

VALID_TAGS = {"ENG", "FIL", "OTH"}
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_model.pkl")

_MODEL_BUNDLE = None


def _load_model():
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is None:
        with open(MODEL_PATH, "rb") as f:
            _MODEL_BUNDLE = pickle.load(f)
    return _MODEL_BUNDLE


# Main tagging function
def tag_language(tokens: List[str]) -> List[str]:
    """
    Tags each token in the input list with its predicted language.
    Args:
        tokens: List of word tokens (strings).
    Returns:
        tags: List of predicted tags ("ENG", "FIL", or "OTH"), one per token.
    """
    if not tokens:
        return []

    # 1. Load your trained model from disk (e.g., using pickle or joblib)
    #    Example: with open('trained_model.pkl', 'rb') as f: model = pickle.load(f)
    #    (Replace with your actual model loading code)
    bundle = _load_model()
    model = bundle["model"]
    vectorizer = bundle["vectorizer"]
    use_ngrams = bundle.get("ngrams", True)
    use_context = bundle.get("context", False)

    # 2. Extract features from the input tokens to create the feature matrix
    #    Example: features = ... (your feature extraction logic here)
    clean_tokens = ["" if token is None else str(token).strip() for token in tokens]
    feature_dicts = [
        extract_features(clean_tokens, i, ngrams=use_ngrams, context=use_context)
        for i in range(len(clean_tokens))
    ]
    features = vectorizer.transform(feature_dicts)

    # 3. Use the model to predict the tags for each token
    #    Example: predicted = model.predict(features)
    predicted = model.predict(features)

    # 4. Convert the predictions to a list of strings ("ENG", "FIL", or "OTH")
    #    Example: tags = [str(tag) for tag in predicted]
    tags = []
    for i in range(len(clean_tokens)):
        rule_result = rule_tag(clean_tokens[i])
        if rule_result is not None:
            tags.append(rule_result)
        else:
            tag_str = str(predicted[i]).strip().upper()
            tags.append(tag_str if tag_str in VALID_TAGS else "OTH")

    # 5. Return the list of tags
    #    return tags
    return tags

    # You can define other functions, import new libraries, or add other Python files as needed, as long as
    # the tag_language function is retained and correctly accomplishes the expected task.


if __name__ == "__main__":
    # Example usage
    example_tokens = ["Love", "kita", "."]
    print("Tokens:", example_tokens)
    tags = tag_language(example_tokens)
    print("Tags:", tags)

    extra_tests = [
        ["23", "na", "flood", "control", "projects", "ang", "na-award", "sa", "St", ".", "Gerrard", "Construction"],
        ["Ang", "Chinito", "Walkers", "ay", "mga", "sikat", "na", "content", "creators", "mula", "sa", "DLSU"],
        ["Madami", "ang", "nag-march", "sa", "13", "trillion", "peso", "march", "sa", "EDSA", "monument", "at", "Luneta", "Park"],
        [],
        ["", "   ", None, 67, "#BringHimHome", "..."],
    ]
    for toks in extra_tests:
        out = tag_language(toks)
        assert len(out) == len(toks)
        assert all(t in VALID_TAGS for t in out)
        print("Tokens:", toks)
        print("Tags:  ", out)