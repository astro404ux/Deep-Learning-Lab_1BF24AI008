"""Lab 2: NumPy RNN, BPTT, numerical gradient check and spoken-digit MFCC classifier."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


class SimpleRNN:
    """Many-to-one vanilla tanh RNN implemented only with NumPy."""
    def __init__(self, input_size, hidden_size, output_size, seed=42):
        rng = np.random.default_rng(seed)
        self.params = {
            "Wxh": rng.normal(0, 1 / np.sqrt(input_size), (input_size, hidden_size)),
            "Whh": rng.normal(0, 1 / np.sqrt(hidden_size), (hidden_size, hidden_size)),
            "bh": np.zeros((1, hidden_size)),
            "Why": rng.normal(0, 1 / np.sqrt(hidden_size), (hidden_size, output_size)),
            "by": np.zeros((1, output_size)),
        }

    def forward(self, x, lengths=None):
        n, steps, _ = x.shape
        if lengths is None:
            lengths = np.full(n, steps, dtype=int)
        h = np.zeros((n, self.params["Whh"].shape[0]))
        states = [h.copy()]
        for t in range(steps):
            candidate = np.tanh(x[:, t, :] @ self.params["Wxh"] + h @ self.params["Whh"] + self.params["bh"])
            active = (t < lengths)[:, None]
            h = np.where(active, candidate, h)
            states.append(h.copy())
        logits = h @ self.params["Why"] + self.params["by"]
        return softmax(logits), states

    def loss_and_gradients(self, x, y, lengths=None):
        n, steps, _ = x.shape
        if lengths is None:
            lengths = np.full(n, steps, dtype=int)
        probs, states = self.forward(x, lengths)
        loss = -np.mean(np.log(probs[np.arange(n), y] + 1e-12))
        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1
        dlogits /= n
        p = self.params
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        grads["Why"] = states[-1].T @ dlogits
        grads["by"] = np.sum(dlogits, axis=0, keepdims=True)
        dh = dlogits @ p["Why"].T
        for t in reversed(range(steps)):
            active = (t < lengths)[:, None]
            # Samples already ended at an earlier timestep pass their hidden gradient unchanged.
            dh_candidate = dh * active
            da = dh_candidate * (1 - states[t + 1] ** 2)
            grads["Wxh"] += x[:, t, :].T @ da
            grads["Whh"] += states[t].T @ da
            grads["bh"] += np.sum(da, axis=0, keepdims=True)
            dh = da @ p["Whh"].T + dh * (~active)
        return loss, grads

    def predict(self, x, lengths=None):
        probs, _ = self.forward(x, lengths)
        return np.argmax(probs, axis=1)

    def train(self, x, y, lengths=None, epochs=30, learning_rate=0.01, batch_size=32, seed=42, verbose=True):
        rng = np.random.default_rng(seed)
        n = len(x)
        history = []
        for epoch in range(epochs):
            order = rng.permutation(n)
            total = 0.0
            for start in range(0, n, batch_size):
                ids = order[start:start + batch_size]
                lens = lengths[ids] if lengths is not None else None
                loss, grads = self.loss_and_gradients(x[ids], y[ids], lens)
                total += loss * len(ids)
                # Gradient clipping helps keep recurrent training stable.
                norm = np.sqrt(sum(np.sum(g * g) for g in grads.values()))
                scale = min(1.0, 5.0 / (norm + 1e-12))
                for key in self.params:
                    self.params[key] -= learning_rate * grads[key] * scale
            mean_loss = total / n
            history.append(mean_loss)
            if verbose and (epoch == 0 or (epoch + 1) % max(1, epochs // 10) == 0 or epoch == epochs - 1):
                acc = np.mean(self.predict(x, lengths) == y)
                print(f"Epoch {epoch + 1:03d}/{epochs} - loss: {mean_loss:.4f} - train_accuracy: {acc:.4f}")
        return history


def numerical_gradient_check():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(2, 3, 2))
    y = np.array([0, 1])
    model = SimpleRNN(input_size=2, hidden_size=3, output_size=2, seed=3)
    _, analytic = model.loss_and_gradients(x, y)
    eps = 1e-5
    max_error = 0.0
    for name, value in model.params.items():
        for idx in np.ndindex(value.shape):
            original = value[idx]
            value[idx] = original + eps
            plus = model.loss_and_gradients(x, y)[0]
            value[idx] = original - eps
            minus = model.loss_and_gradients(x, y)[0]
            value[idx] = original
            numeric = (plus - minus) / (2 * eps)
            max_error = max(max_error, abs(numeric - analytic[name][idx]))
    print(f"Maximum numerical gradient-check error: {max_error:.3e}")
    if max_error > 1e-5:
        raise RuntimeError("Gradient check failed. Please check the BPTT implementation.")
    print("Gradient check passed.")
    return max_error


def save_hidden_state_plot(model, x, lengths, output_path):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Matplotlib is required for plotting. Run: pip install matplotlib") from exc
    _, states = model.forward(x[:1], lengths[:1] if lengths is not None else None)
    matrix = np.vstack([s[0] for s in states]).T
    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis", origin="lower")
    ax.set_title("RNN Hidden-State Evolution")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Hidden unit")
    fig.colorbar(im, ax=ax, label="Hidden-state activation")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Saved hidden-state visualization: {output_path}")


def _first_key(data, candidates):
    for key in candidates:
        if key in data:
            return key
    return None


def load_mfcc_npz(path, x_key=None, y_key=None, lengths_key=None):
    """Load MFCC arrays from NPZ. Supports common X/y key names and variable-length object arrays."""
    data = np.load(path, allow_pickle=True)
    x_key = x_key or _first_key(data, ["X", "x", "features", "mfcc", "MFCC", "data", "sequences"])
    y_key = y_key or _first_key(data, ["y", "Y", "labels", "label", "targets", "target"])
    if x_key is None or y_key is None:
        raise ValueError(f"Could not identify feature/label arrays in {path}. Available keys: {list(data.files)}. Use --x-key and --y-key.")
    raw_x, raw_y = data[x_key], np.asarray(data[y_key])
    if raw_x.dtype == object:
        sequences = [np.asarray(a, dtype=np.float64) for a in raw_x]
        if any(a.ndim != 2 for a in sequences):
            raise ValueError("Each MFCC sequence must be a 2D array: (time_steps, features).")
        feature_dims = {a.shape[1] for a in sequences}
        if len(feature_dims) != 1:
            raise ValueError("All MFCC sequences must have the same number of features.")
        lengths = np.array([len(a) for a in sequences], dtype=int)
        max_len = int(max(lengths))
        x = np.zeros((len(sequences), max_len, sequences[0].shape[1]), dtype=np.float64)
        for i, seq in enumerate(sequences):
            x[i, :len(seq)] = seq
    else:
        x = np.asarray(raw_x, dtype=np.float64)
        if x.ndim != 3:
            raise ValueError(f"Expected MFCC features with 3 dimensions (samples,time,features); got {x.shape}.")
        lengths = None
    if lengths_key and lengths_key in data:
        lengths = np.asarray(data[lengths_key], dtype=int)
    elif lengths is None:
        lk = _first_key(data, ["lengths", "seq_lengths", "sequence_lengths"])
        if lk:
            lengths = np.asarray(data[lk], dtype=int)
    if lengths is not None and (len(lengths) != len(x) or np.any(lengths < 1) or np.any(lengths > x.shape[1])):
        raise ValueError("Sequence lengths must contain one valid length per sample.")
    if len(raw_y) != len(x):
        raise ValueError("Number of labels does not match number of MFCC sequences.")
    classes, y = np.unique(raw_y.astype(str), return_inverse=True)
    return x, y.astype(int), lengths, classes


def split_data(x, y, lengths, test_fraction=0.2, seed=42):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(len(x))
    n_test = max(1, int(round(len(x) * test_fraction)))
    test_ids, train_ids = ids[:n_test], ids[n_test:]
    return (x[train_ids], y[train_ids], lengths[train_ids] if lengths is not None else None,
            x[test_ids], y[test_ids], lengths[test_ids] if lengths is not None else None)


def standardize(train_x, other_x, train_lengths=None, other_lengths=None):
    valid = np.ones(train_x.shape[:2], dtype=bool)
    if train_lengths is not None:
        valid = np.arange(train_x.shape[1])[None, :] < train_lengths[:, None]
    values = train_x[valid]
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[std < 1e-8] = 1.0
    return (train_x - mean) / std, (other_x - mean) / std, mean, std


def make_demo_data(seed=11):
    """Small synthetic sequence task for testing the complete pipeline without an MFCC file."""
    rng = np.random.default_rng(seed)
    n, steps, features, classes = 240, 24, 13, 4
    x = rng.normal(0, 0.35, (n, steps, features))
    y = np.arange(n) % classes
    rng.shuffle(y)
    for i, label in enumerate(y):
        x[i, :, label] += np.linspace(0.2, 1.0, steps)
    return x, y, None, np.array([str(i) for i in range(classes)])


def main():
    parser = argparse.ArgumentParser(description="NumPy RNN and spoken-digit MFCC classification lab")
    parser.add_argument("--data", type=str, help="Path to prepared MFCC .npz dataset")
    parser.add_argument("--x-key", type=str, default=None, help="Feature array key in NPZ (default: auto-detect)")
    parser.add_argument("--y-key", type=str, default=None, help="Label array key in NPZ (default: auto-detect)")
    parser.add_argument("--lengths-key", type=str, default=None, help="Optional sequence-length array key")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--output-dir", type=str, default="lab2_outputs")
    parser.add_argument("--demo", action="store_true", help="Run a synthetic end-to-end test (no MFCC file needed)")
    args = parser.parse_args()

    if not args.demo and not args.data:
        parser.error("Provide --data path/to/prepared_mfcc.npz or use --demo for a synthetic test.")
    if args.demo:
        x, y, lengths, class_names = make_demo_data()
        print("Running synthetic demonstration data (not real spoken-digit results).")
    else:
        x, y, lengths, class_names = load_mfcc_npz(args.data, args.x_key, args.y_key, args.lengths_key)
        print(f"Loaded {len(x)} sequences from {args.data}; feature shape={x.shape}; classes={list(class_names)}")

    if len(x) < 5:
        raise SystemExit("Dataset is too small. Please provide at least 5 labelled sequences.")
    x_train, y_train, len_train, x_test, y_test, len_test = split_data(x, y, lengths, args.test_fraction)
    x_train, x_test, mean, std = standardize(x_train, x_test, len_train, len_test)
    model = SimpleRNN(x_train.shape[2], args.hidden_size, len(class_names))

    print("\n1) Numerical gradient verification")
    numerical_gradient_check()
    print("\n2) Training the NumPy RNN with BPTT")
    model.train(x_train, y_train, len_train, args.epochs, args.learning_rate, args.batch_size)
    predictions = model.predict(x_test, len_test)
    accuracy = np.mean(predictions == y_test)
    print(f"\n3) Test accuracy: {accuracy:.4f} ({np.sum(predictions == y_test)}/{len(y_test)} correct)")
    print("Class labels:", list(class_names))

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_hidden_state_plot(model, x_test, len_test, out / "hidden_state_evolution.png")
    np.savez(out / "rnn_model.npz", **model.params, mean=mean, std=std, classes=class_names)
    np.savez(out / "test_predictions.npz", actual=y_test, predicted=predictions, accuracy=accuracy)
    print(f"Saved model and prediction files in: {out.resolve()}")
    if args.demo:
        print("NOTE: The demo validates the code pipeline only. Use your prepared MFCC .npz file for the actual spoken-digit classification experiment.")


if __name__ == "__main__":
    main()
