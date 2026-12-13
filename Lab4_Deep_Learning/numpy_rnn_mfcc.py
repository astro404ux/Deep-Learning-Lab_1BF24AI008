import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

class VanillaRNN:
    """A simple tanh RNN with manually implemented forward and BPTT."""
    def __init__(self, input_dim, hidden_dim, num_classes, seed=7):
        rng = np.random.default_rng(seed)
        self.hidden_dim = hidden_dim
        self.Wxh = rng.normal(0, 0.1, (input_dim, hidden_dim))
        self.Whh = rng.normal(0, 0.1, (hidden_dim, hidden_dim))
        self.bh = np.zeros((1, hidden_dim))
        self.Why = rng.normal(0, 0.1, (hidden_dim, num_classes))
        self.by = np.zeros((1, num_classes))

    def forward(self, x):
        # x: (batch, time, features)
        batch, steps, _ = x.shape
        h = np.zeros((batch, self.hidden_dim))
        states = [h]
        for t in range(steps):
            h = np.tanh(x[:, t, :] @ self.Wxh + h @ self.Whh + self.bh)
            states.append(h)
        logits = h @ self.Why + self.by
        cache = (x, states)
        return logits, cache

    @staticmethod
    def softmax(logits):
        z = logits - np.max(logits, axis=1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=1, keepdims=True)

    def loss_and_grads(self, x, y):
        logits, cache = self.forward(x)
        x, states = cache
        probs = self.softmax(logits)
        n = x.shape[0]
        loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1
        dlogits /= n

        grads = {k: np.zeros_like(v) for k, v in self.params().items()}
        grads["Why"] = states[-1].T @ dlogits
        grads["by"] = dlogits.sum(axis=0, keepdims=True)
        dh = dlogits @ self.Why.T
        for t in reversed(range(x.shape[1])):
            h = states[t + 1]
            h_prev = states[t]
            da = dh * (1 - h * h)
            grads["Wxh"] += x[:, t, :].T @ da
            grads["Whh"] += h_prev.T @ da
            grads["bh"] += da.sum(axis=0, keepdims=True)
            dh = da @ self.Whh.T
        return loss, grads, states

    def params(self):
        return {"Wxh": self.Wxh, "Whh": self.Whh, "bh": self.bh,
                "Why": self.Why, "by": self.by}

    def update(self, grads, learning_rate=0.01):
        for name, grad in grads.items():
            # Gradient clipping helps avoid exploding gradients.
            grad = np.clip(grad, -5, 5)
            getattr(self, name)[:] -= learning_rate * grad

    def predict(self, x):
        logits, _ = self.forward(x)
        return np.argmax(logits, axis=1)

def numerical_gradient_check():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2, 3, 2))
    y = np.array([0, 1])
    model = VanillaRNN(input_dim=2, hidden_dim=3, num_classes=2)
    _, grads, _ = model.loss_and_grads(x, y)
    eps = 1e-5
    checks = [("Wxh", (0, 0)), ("Whh", (1, 1)), ("bh", (0, 1)),
              ("Why", (0, 0)), ("by", (0, 1))]
    max_error = 0.0
    for name, index in checks:
        param = getattr(model, name)
        original = param[index]
        param[index] = original + eps
        plus, _ = model.forward(x)
        loss_plus = -np.log(model.softmax(plus)[np.arange(len(y)), y] + 1e-12).mean()
        param[index] = original - eps
        minus, _ = model.forward(x)
        loss_minus = -np.log(model.softmax(minus)[np.arange(len(y)), y] + 1e-12).mean()
        param[index] = original
        numerical = (loss_plus - loss_minus) / (2 * eps)
        error = abs(numerical - grads[name][index])
        max_error = max(max_error, error)
        print(f"{name}{index}: analytical={grads[name][index]:.8f}, numerical={numerical:.8f}, error={error:.2e}")
    print(f"Maximum gradient-check error: {max_error:.2e}")
    return max_error

def plot_hidden_states(states, filename="hidden_state_evolution.png"):
    # states is a list: initial hidden state, then one state per time step
    matrix = np.concatenate([s.mean(axis=0, keepdims=True) for s in states], axis=0)
    plt.figure(figsize=(9, 4))
    plt.imshow(matrix.T, aspect="auto", origin="lower")
    plt.xlabel("Time step")
    plt.ylabel("Hidden unit")
    plt.title("Mean hidden-state evolution across the sequence")
    plt.colorbar(label="Hidden activation")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Saved {filename}")
    plt.close()

def load_mfcc(path):
    data = np.load(path)
    required = ["X_train", "y_train", "X_test", "y_test"]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"NPZ file is missing keys: {missing}. Required keys: {required}")
    X_train = np.asarray(data["X_train"], dtype=float)
    X_test = np.asarray(data["X_test"], dtype=float)
    y_train = np.asarray(data["y_train"], dtype=int).reshape(-1)
    y_test = np.asarray(data["y_test"], dtype=int).reshape(-1)
    if X_train.ndim != 3 or X_test.ndim != 3:
        raise ValueError("MFCC arrays must have shape (samples, time_steps, features).")
    if X_train.shape[2] != X_test.shape[2]:
        raise ValueError("Train and test MFCC feature dimensions must match.")
    return X_train, y_train, X_test, y_test

def train_mfcc(X_train, y_train, X_test, y_test, epochs=30, hidden_dim=64, lr=0.01):
    # Normalize using training-set statistics only.
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True) + 1e-8
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std
    classes = int(max(y_train.max(), y_test.max()) + 1)
    model = VanillaRNN(X_train.shape[2], hidden_dim, classes)
    rng = np.random.default_rng(4)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X_train))
        losses = []
        for start in range(0, len(order), 32):
            ids = order[start:start + 32]
            loss, grads, _ = model.loss_and_grads(X_train[ids], y_train[ids])
            model.update(grads, lr)
            losses.append(loss)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            pred = model.predict(X_test)
            print(f"Epoch {epoch:02d}/{epochs} | loss={np.mean(losses):.4f} | test_accuracy={accuracy_score(y_test, pred):.4f}")

    pred = model.predict(X_test)
    print(f"\nFinal spoken-digit test accuracy: {accuracy_score(y_test, pred):.4f}")
    cm = confusion_matrix(y_test, pred, labels=np.arange(classes))
    disp = ConfusionMatrixDisplay(cm, display_labels=np.arange(classes))
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Spoken-digit MFCC classification")
    plt.tight_layout()
    plt.savefig("mfcc_confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved mfcc_confusion_matrix.png")
    _, _, states = model.loss_and_grads(X_test[:min(8, len(X_test))], y_test[:min(8, len(y_test))])
    plot_hidden_states(states)
    return model

def demo():
    print("Checking gradients...")
    numerical_gradient_check()
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 12, 13))
    y = rng.integers(0, 4, size=80)
    model = VanillaRNN(input_dim=13, hidden_dim=16, num_classes=4)
    for _ in range(10):
        _, grads, _ = model.loss_and_grads(X, y)
        model.update(grads, 0.05)
    _, _, states = model.loss_and_grads(X[:8], y[:8])
    plot_hidden_states(states)
    print("Synthetic demonstration complete. Use --data with your prepared MFCC .npz for actual spoken-digit classification.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--data", type=str, default="")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    args = parser.parse_args()
    if args.demo or not args.data:
        demo()
    else:
        X_train, y_train, X_test, y_test = load_mfcc(args.data)
        train_mfcc(X_train, y_train, X_test, y_test, args.epochs, args.hidden_dim, args.lr)

if __name__ == "__main__":
    main()
