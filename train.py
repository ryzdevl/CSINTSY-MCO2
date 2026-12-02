import pickle
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from data_utils import get_splits
from features import extract_features


# Each sentence contains (word, label) pairs
def prepare_data(sentences):
    features = []
    labels = []

    for sentence in sentences:
        words = [word for word, label in sentence]

        for i, (word, label) in enumerate(sentence):
            features.append(extract_features(words, i, ngrams=True, context=False))
            labels.append(label)

    return features, labels


def main():
    train, val, test = get_splits()

    train_features, y_train = prepare_data(train)
    val_features, y_val = prepare_data(val)

    vectorizer = DictVectorizer()
    X_train = vectorizer.fit_transform(train_features)
    X_val = vectorizer.transform(val_features)

    best_model = None
    best_score = -1
    best_name = ""
    best_params = {}

    # Compare Naive Bayes with different smoothing values
    for alpha in [0.1, 0.5, 1.0, 2.0, 5.0]:
        model = MultinomialNB(alpha=alpha)
        model.fit(X_train, y_train)
        predictions = model.predict(X_val)
        score = f1_score(y_val, predictions, average="macro")

        if score > best_score:
            best_score = score
            best_model = model
            best_name = "Naive Bayes"
            best_params = {"alpha": alpha}

    # Compare decision trees with different depths and leaf sizes
    for depth in [10, 20, 40, None]:
        for leaf_size in [1, 3, 5]:
            model = DecisionTreeClassifier(
                max_depth=depth, min_samples_leaf=leaf_size, random_state=42
            )
            model.fit(X_train, y_train)
            predictions = model.predict(X_val)
            score = f1_score(y_val, predictions, average="macro")

            if score > best_score:
                best_score = score
                best_model = model
                best_name = "Decision Tree"
                best_params = {"max_depth": depth, "min_samples_leaf": leaf_size}

    print("Best model:", best_name)
    print("Parameters:", best_params)
    print("Validation macro F1:", round(best_score, 4))

    # Train the selected model again using training and validation data
    all_features, all_labels = prepare_data(train + val)
    vectorizer = DictVectorizer()
    X_all = vectorizer.fit_transform(all_features)

    if best_name == "Naive Bayes":
        best_model = MultinomialNB(**best_params)
    else:
        best_model = DecisionTreeClassifier(**best_params, random_state=42)

    best_model.fit(X_all, all_labels)

    # Evaluate only once on the test set
    test_features, y_test = prepare_data(test)
    X_test = vectorizer.transform(test_features)
    y_pred = best_model.predict(X_test)

    print("\nTest accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, labels=["ENG", "FIL", "OTH"], zero_division=0))
    print("Confusion matrix (ENG, FIL, OTH):")
    print(confusion_matrix(y_test, y_pred, labels=["ENG", "FIL", "OTH"]))

    baseline = ["FIL"] * len(y_test)
    print("\nAlways-FIL accuracy:", round(accuracy_score(y_test, baseline), 4))

    # Save everything needed
    with Path(__file__).with_name("trained_model.pkl").open("wb") as file:
        pickle.dump({
            "model": best_model,
            "vectorizer": vectorizer,
            "ngrams": True,
            "context": False
        }, file)

    print("Saved trained_model.pkl")


if __name__ == "__main__":
    main()
