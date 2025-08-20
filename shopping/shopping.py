import csv
import sys

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

TEST_SIZE = 0.4


def main():

    # Check command-line arguments
    if len(sys.argv) != 2:
        sys.exit("Usage: python shopping.py data")

    # Load data from spreadsheet and split into train and test sets
    evidence, labels = load_data(sys.argv[1])
    X_train, X_test, y_train, y_test = train_test_split(
        evidence, labels, test_size=TEST_SIZE
    )

    # Train model and make predictions
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    sensitivity, specificity = evaluate(y_test, predictions)

    # Print results
    print(f"Correct: {(y_test == predictions).sum()}")
    print(f"Incorrect: {(y_test != predictions).sum()}")
    print(f"True Positive Rate: {100 * sensitivity:.2f}%")
    print(f"True Negative Rate: {100 * specificity:.2f}%")


def load_data(filename):

    evidence = []
    labels = []

    month_mapping = {
        "Jan": 0, "Feb": 1, "Mar": 2, "Apr": 3, "May": 4, "June": 5,
        "Jul": 6, "Aug": 7, "Sep": 8, "Oct": 9, "Nov": 10, "Dec": 11
    }

    string_mapping = {
        "Returning_Visitor": 1,
        "New_Visitor": 0,
        "FALSE": 0,
        "TRUE": 1
    }

    with open(filename , 'r') as csv_file:
        csv_reader = csv.reader(csv_file)
        next(csv_reader)

        for row in csv_reader:
            evidence.append(row[:17])
            labels.append(row[17])

    for row in evidence:
        for i, val in enumerate(row):
            if val in month_mapping:
                row[i] = month_mapping[val]
            elif val in string_mapping:
                row[i] = string_mapping[val]
            else:
                try:
                    row[i] = float(val)
                except:
                    row[i] = 0

    for i, label in enumerate(labels):
        if label in string_mapping:
            labels[i] = string_mapping[label]
        else:
            labels[i] = 0

    return (evidence, labels)


def train_model(evidence, labels):
    """
    Given a list of evidence lists and a list of labels, return a
    fitted k-nearest neighbor model (k=1) trained on the data.
    """
    model = KNeighborsClassifier(n_neighbors=5)

    model.fit(evidence, labels)

    return model


def evaluate(labels, predictions):
    """
    Given a list of actual labels and a list of predicted labels,
    return a tuple (sensitivity, specificity).

    Assume each label is either a 1 (positive) or 0 (negative).

    `sensitivity` should be a floating-point value from 0 to 1
    representing the "true positive rate": the proportion of
    actual positive labels that were accurately identified.

    `specificity` should be a floating-point value from 0 to 1
    representing the "true negative rate": the proportion of
    actual negative labels that were accurately identified.
    """
    true_positive = 0
    true_negative = 0
    total_positive = 0
    total_negative = 0

    for actual, predicted in zip(labels, predictions):
        if actual == 0:
            total_negative += 1
            if actual == predicted:
                true_negative += 1
        else:
            total_positive += 1
            if actual == predicted:
                true_positive += 1

    sensitivity = true_positive / total_positive
    specificity = true_negative / total_negative

    return (sensitivity, specificity)


if __name__ == "__main__":
    main()
