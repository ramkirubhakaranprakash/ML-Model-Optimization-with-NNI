import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def save_confusion_matrix(y_test, predictions):
    """
    Saves the confusion matrix.
    """

    cm = confusion_matrix(y_test, predictions)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Malignant", "Benign"]
    )

    disp.plot(cmap="Blues")

    plt.title("Confusion Matrix")

    plt.savefig("results/confusion_matrix.png")

    plt.close()


def save_accuracy_chart(accuracy):
    """
    Saves a simple accuracy chart.
    """

    plt.figure(figsize=(5, 4))

    plt.bar(
        ["Random Forest"],
        [accuracy],
        color="green"
    )

    plt.ylim(0, 1)

    plt.ylabel("Accuracy")

    plt.title("Model Accuracy")

    plt.savefig("results/accuracy_chart.png")

    plt.close()