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

    with open(filename) as file:
        reader = csv.reader(file)
        next(reader) 

        for row in reader:

            single_row = []

            # iterate over columns with index
            for i, value in enumerate(row):

                if i == 0:
                    single_row.append(int(value))
                elif i == 1:
                    single_row.append(float(value))
                elif i == 2:
                    single_row.append(int(value))
                elif i == 3:
                    single_row.append(float(value))
                elif i == 4:
                    single_row.append(int(value))
                elif i == 5:
                    single_row.append(float(value))
                elif i == 6:
                    single_row.append(float(value))
                elif i == 7:
                    single_row.append(float(value))
                elif i == 8:
                    single_row.append(float(value))
                elif i == 9:
                    single_row.append(float(value))
                elif i == 10:
                    single_row.append(get_month(value))
                elif i == 11:
                    single_row.append(int(value))
                elif i == 12:
                    single_row.append(int(value))
                elif i == 13:
                    single_row.append(int(value))
                elif i == 14:
                    single_row.append(int(value))
                elif i == 15:
                    single_row.append(1 if value == "Returning_Visitor" else 0)
                elif i == 16:
                    single_row.append(1 if value == "TRUE" else 0)
                elif i == 17:
                    labels.append(1 if value == "TRUE" else 0)

            evidence.append(single_row)

    return evidence, labels


def get_month(value):
    months = {
        "Jan": 0, "Feb": 1, "Mar": 2, "Apr": 3,
        "May": 4, "June": 5, "Jul": 6, "Aug": 7,
        "Sep": 8, "Oct": 9, "Nov": 10, "Dec": 11
    }
    return months[value]


def train_model(evidence, labels):
    """
    Given a list of evidence lists and a list of labels, return a
    fitted k-nearest neighbor model (k=1) trained on the data.
    """
    model = KNeighborsClassifier(n_neighbors = 1)
    model.fit(evidence, labels)

    return model


def evaluate(labels, predictions):

    true_positives = 0
    true_negatives = 0
    actual_positives = 0
    actual_negatives = 0

    for actual, predicted in zip(labels, predictions):

        if actual == 1:
            actual_positives += 1
            if predicted == 1:
                true_positives += 1

        else:
            actual_negatives += 1
            if predicted == 0:
                true_negatives += 1

    sensitivity = true_positives / actual_positives
    specificity = true_negatives / actual_negatives

    return sensitivity, specificity



if __name__ == "__main__":
    main()
