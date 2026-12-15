""" Multiclass Support Vector Machine One-vs-Rest Classifier """

import numpy as np
from .binary_svm import BinarySVM

class SVM:
    def __init__(self, n_features, n_classes, lmbda=0.001, beta=5.0):

        self.n_classes = n_classes
        self.classifiers = [
            BinarySVM(
                n_features,
                lmbda=lmbda,
                beta=beta
            )
            for _ in range(n_classes)
        ]

    # turn X = (42000,784) into y_pred = (42000, 10) with one-hot
    def predict(self, X):
        scores = [classifier.predict(X) for classifier in self.classifiers]
        stacked_scores = np.hstack(scores)
        predicted_classes = np.argmax(stacked_scores, axis=1)
        predictions = np.eye(self.n_classes, dtype=np.int32)[predicted_classes]
        return predictions

    def evaluate(self, X, y):
        predictions = self.predict(X)

        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(y, axis=1)

        accuracy = np.mean(predicted_classes == true_classes)
        return accuracy

    def fit(self, X, y, epochs=50, batch_size=128, lr=0.01, X_test=None, y_test=None, return_digit_history=False, verbose=False):

        class_history = {}
        for k, classifier in enumerate(self.classifiers):
            if verbose: print(f"Training classifier for class {k}")

            y_k = np.where(np.argmax(y, axis=1) == k, 1, -1).astype(np.float32).reshape(-1, 1)
            y_test_k = np.where(np.argmax(y_test, axis=1) == k, 1, -1).astype(np.float32).reshape(-1,1)
            class_history[k] = classifier.fit(
                X,
                y_k,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                X_test=X_test,
                y_test=y_test_k,
                verbose=verbose
            )

        full_history = self.class_to_full_history(class_history, y, y_test)

        # return digit history as well if desired
        if return_digit_history:
            return full_history, class_history
        return full_history

    def class_to_full_history(self, class_history, y_train, y_test):
        full_history = {}

        # loss
        for metric in ["train_loss", "test_loss"]:
            histories = [class_history[k][metric] for k in class_history]
            full_history[metric] = np.mean(histories, axis=0).tolist()

        # accuracy
        for split, labels in [("train", y_train), ("test", y_test)]:
            true_classes = np.argmax(labels, axis=1)[:, None] # (samples, 1)
            scores = np.stack(
                [class_history[k][f"{split}_scores"] # (epochs, samples)
                for k in range(self.n_classes)]
            ) # (classes, epochs, samples)
            scores = np.transpose(scores, (2, 0, 1)) # (samples, classes, epochs)

            predicted_classes = np.argmax(scores, axis=1)

            accuracy = np.mean(predicted_classes == true_classes, axis=0)

            full_history[f"{split}_accuracy"] = accuracy.tolist()

        return full_history