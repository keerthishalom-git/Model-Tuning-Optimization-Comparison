"""
train_comparison.py — Model Tuning & Optimization Comparison
Covers: Course 2 of Andrew Ng's Deep Learning Specialization (Improving Deep Neural
Networks: regularization, optimization algorithms, hyperparameter tuning).

This reuses the same digit classifier problem from Project 1, but instead of training
ONE model, it trains SEVERAL variants that differ only in one thing at a time
(optimizer, learning rate, or batch normalization), so you can see, with real numbers,
which choices actually help.

Dataset: MNIST (same as Project 1) — downloads automatically via Keras.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import matplotlib.pyplot as plt
import time
import json

EPOCHS = 8  # kept lower than Project 1 since we're training 6 models, not 1
BATCH_SIZE = 128


def load_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    val_split = 5000
    x_val, y_val = x_train[:val_split], y_train[:val_split]
    x_train, y_train = x_train[val_split:], y_train[val_split:]

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def build_model(use_batchnorm=False):
    """Same architecture as Project 1, with an OPTIONAL batch norm layer.
    Batch normalization normalizes the outputs of a layer during training, which
    often lets you train faster and more stably — this project tests that claim
    directly, rather than just taking it on faith."""
    layer_list = [
        layers.Input(shape=(28, 28)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
    ]
    if use_batchnorm:
        layer_list.append(layers.BatchNormalization())
    layer_list += [
        layers.Dropout(0.2),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ]
    return models.Sequential(layer_list)


def run_experiment(name, optimizer, use_batchnorm, data):
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = data

    print(f"\n{'='*60}\nRunning: {name}\n{'='*60}")
    model = build_model(use_batchnorm=use_batchnorm)
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    start = time.time()
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
    )
    elapsed = time.time() - start

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

    return {
        "name": name,
        "history": history.history,
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "train_time_seconds": elapsed,
    }


def plot_comparison(results, key, ylabel, fname):
    plt.figure(figsize=(9, 6))
    for r in results:
        plt.plot(r["history"][key], label=r["name"])
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} across experiments (validation set)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fname)
    print(f"Saved {fname}")


def main():
    data = load_data()

    experiments = [
        ("SGD (plain, lr=0.01)", optimizers.SGD(learning_rate=0.01), False),
        ("SGD + Momentum (lr=0.01)", optimizers.SGD(learning_rate=0.01, momentum=0.9), False),
        ("Adam (lr=0.001, default)", optimizers.Adam(learning_rate=0.001), False),
        ("Adam (lr=0.01, too high)", optimizers.Adam(learning_rate=0.01), False),
        ("Adam (lr=0.0001, too low)", optimizers.Adam(learning_rate=0.0001), False),
        ("Adam (lr=0.001) + BatchNorm", optimizers.Adam(learning_rate=0.001), True),
    ]

    results = []
    for name, opt, use_bn in experiments:
        result = run_experiment(name, opt, use_bn, data)
        results.append(result)

    # Comparison plots — the actual point of this project
    plot_comparison(results, "val_accuracy", "Validation Accuracy", "comparison_accuracy.png")
    plot_comparison(results, "val_loss", "Validation Loss", "comparison_loss.png")

    # Summary table
    print(f"\n{'='*70}")
    print(f"{'Experiment':<32}{'Test Acc':>10}{'Test Loss':>12}{'Time (s)':>12}")
    print("=" * 70)
    for r in results:
        print(f"{r['name']:<32}{r['test_accuracy']*100:>9.2f}%{r['test_loss']:>12.4f}{r['train_time_seconds']:>12.1f}")

    # Save results to a file too, so you have them after closing the terminal
    summary = [
        {"name": r["name"], "test_accuracy": r["test_accuracy"],
         "test_loss": r["test_loss"], "train_time_seconds": r["train_time_seconds"]}
        for r in results
    ]
    with open("results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved results_summary.json")

    best = max(results, key=lambda r: r["test_accuracy"])
    print(f"\nBEST PERFORMER: {best['name']} ({best['test_accuracy']*100:.2f}% test accuracy)")
    print("<-- Use this real result when explaining what you found")


if __name__ == "__main__":
    main()
