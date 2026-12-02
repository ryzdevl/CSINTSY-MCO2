"""
How other members can use this file:
    from data_utils import get_splits
    train, val, test = get_splits()

    Each split is a list of sentences.
    Each sentence is a list of (word, label) pairs, for example:
        [("Love", "ENG"), ("kita", "FIL"), (".", "OTH")]

Requires: openpyxl   (pip install openpyxl)
"""

import os
import random
import openpyxl

# Name of the dataset file (please guys put it in the same folder as this script)
DATA_FILE = "2627_CSINTSY_S40B_MC02Dataset.xlsx"

# The only labels that are allowed
VALID_LABELS = ["ENG", "FIL", "OTH"]

# The seeds are fixed, so everyone still gets the exact same split every time.
NUM_SEEDS_TO_TRY = 100

# Split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# (the test set gets whatever is left, which is 0.15)


def load_data(file_path=None):
    """
    Reads the Excel file and returns a list of sentences.
    Each sentence is a list of (word, label) pairs.
    """
    # Find the file in the same folder as this script if no path is given
    if file_path is None:
        folder = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(folder, DATA_FILE)

    workbook = openpyxl.load_workbook(file_path, read_only=True)
    sheet = workbook.worksheets[0]

    # sentence_id -> list of (word_id, word, label)
    sentence_rows = {}

    # Counters for reporting problems
    trimmed_words = 0
    trimmed_labels = 0
    skipped_empty = 0
    skipped_bad_label = 0

    is_header = True
    for row in sheet.iter_rows(values_only=True):
        # Skip the first row (column names)
        if is_header:
            is_header = False
            continue

        # Only the first 4 columns matter: word_id, sentence_id, word, label
        # The columns after that contain annotator notes, so we ignore them
        word_id = row[0]
        sentence_id = row[1]
        word = row[2]
        label = row[3]

        # Skip rows that have no word or no sentence id
        if word is None or sentence_id is None:
            skipped_empty += 1
            continue

        # Numbers like 67 may be read as numbers, so turn everything to text
        trimmed_words += str(word) != str(word).strip()
        word = str(word).strip()
        if word == "":
            skipped_empty += 1
            continue

        # Clean the label (remove spaces, make uppercase)
        if label is None:
            skipped_bad_label += 1
            continue
        trimmed_labels += str(label) != str(label).strip()
        label = str(label).strip().upper()
        if label not in VALID_LABELS:
            skipped_bad_label += 1
            continue

        # sentence_id may be read as 0.0, so turn it into a whole number
        sentence_id = int(sentence_id)

        # Put the word in the list of its sentence
        if sentence_id not in sentence_rows:
            sentence_rows[sentence_id] = []
        sentence_rows[sentence_id].append((word_id, word, label))

    workbook.close()
    print("Cells with surrounding whitespace:", trimmed_words, "words,", trimmed_labels, "labels")

    # Build the final list of sentences, in order of sentence_id
    sentences = []
    for sentence_id in sorted(sentence_rows.keys()):
        rows = sentence_rows[sentence_id]

        # Make sure the words are in the correct order inside the sentence
        rows.sort(key=lambda r: r[0])

        sentence = []
        for r in rows:
            sentence.append((r[1], r[2]))
        sentences.append(sentence)

    # Tell the user if anything was skipped
    if skipped_empty > 0:
        print("Warning: skipped", skipped_empty, "rows with a missing word or sentence id")
    if skipped_bad_label > 0:
        print("Warning: skipped", skipped_bad_label, "rows with a missing or invalid label")

    return sentences


def split_with_seed(sentences, seed):
    """
    Shuffles the sentences using the given seed, then cuts them into
    train, validation, and test sets (70 / 15 / 15).
    Returns (train, val, test).
    """
    # Make a copy so the original list is not changed
    shuffled = list(sentences)

    # Shuffle with the given seed so the result is always the same
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train = shuffled[0:train_end]
    val = shuffled[train_end:val_end]
    test = shuffled[val_end:]

    return train, val, test


def get_label_percents(sentences):
    counts = count_labels(sentences)
    total_words = 0
    for label in VALID_LABELS:
        total_words = total_words + counts[label]

    percents = {}
    for label in VALID_LABELS:
        if total_words > 0:
            percents[label] = counts[label] / total_words * 100
        else:
            percents[label] = 0
    return percents


def split_score(all_percents, train, val, test):
    """
    Measures how unbalanced a split is. For every part (train, val, test)
    and every label, we take the difference between the part's percentage
    and the overall percentage, and add up all the differences.
    A LOWER score means a more balanced split.
    """
    score = 0
    for part in [train, val, test]:
        part_percents = get_label_percents(part)
        for label in VALID_LABELS:
            difference = part_percents[label] - all_percents[label]
            if difference < 0:
                difference = -difference
            score = score + difference
    return score


def split_data(sentences):
    """
    Splits the list of sentences into train, validation, and test sets
    using a 70 / 15 / 15 split. Returns (train, val, test).
    """
    all_percents = get_label_percents(sentences)

    best_score = None
    best_seed = None
    best_split = None

    for seed in range(NUM_SEEDS_TO_TRY):
        train, val, test = split_with_seed(sentences, seed)
        score = split_score(all_percents, train, val, test)

        # Keep this split if it is the first one or better than the best so far
        if best_score is None or score < best_score:
            best_score = score
            best_seed = seed
            best_split = (train, val, test)

    print("Chosen seed:", best_seed, "(imbalance score:", round(best_score, 2), ")")
    print()

    return best_split


def get_splits(file_path=None):
    """
    Convenience function: loads the data and splits it in one call.
    Returns (train, val, test).
    """
    sentences = load_data(file_path)
    return split_data(sentences)


def flatten(sentences):
    words = []
    labels = []
    for sentence in sentences:
        for word, label in sentence:
            words.append(word)
            labels.append(label)
    return words, labels


def count_labels(sentences):
    counts = {}
    for label in VALID_LABELS:
        counts[label] = 0

    for sentence in sentences:
        for word, label in sentence:
            counts[label] = counts[label] + 1

    return counts


def print_summary(name, sentences):
    counts = count_labels(sentences)
    total_words = 0
    for label in VALID_LABELS:
        total_words = total_words + counts[label]

    print(name)
    print("  Sentences:", len(sentences))
    print("  Words:    ", total_words)
    for label in VALID_LABELS:
        if total_words > 0:
            percent = counts[label] / total_words * 100
        else:
            percent = 0
        print("  " + label + ": " + str(counts[label]) + " (" + str(round(percent, 1)) + "%)")
    print()


def check_data(sentences):
    problems = 0

    for i in range(len(sentences)):
        sentence = sentences[i]

        # An empty sentence should not exist
        if len(sentence) == 0:
            print("Problem: sentence", i, "is empty")
            problems = problems + 1
            continue

        for word, label in sentence:
            # Words with spaces inside might be tokenization mistakes
            if " " in word:
                print("Problem: word with a space inside:", repr(word), "in sentence", i)
                problems = problems + 1

            # Labels should already be valid, but we check again
            if label not in VALID_LABELS:
                print("Problem: invalid label", repr(label), "for word", repr(word))
                problems = problems + 1

    if problems == 0:
        print("Data check passed: no problems found.")
    else:
        print("Data check finished:", problems, "problem(s) found.")
    print()


# Run this file directly to see a summary of the data and the split
if __name__ == "__main__":
    all_sentences = load_data()
    print("Loaded", len(all_sentences), "sentences")
    print()

    check_data(all_sentences)

    train_set, val_set, test_set = split_data(all_sentences)

    print_summary("ALL DATA", all_sentences)
    print_summary("TRAIN (70%)", train_set)
    print_summary("VALIDATION (15%)", val_set)
    print_summary("TEST (15%)", test_set)

    # Show one example sentence from the training set
    print("Example sentence from the training set:")
    print(train_set[0])