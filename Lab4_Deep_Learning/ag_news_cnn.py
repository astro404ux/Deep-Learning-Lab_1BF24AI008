import argparse
import re
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from sklearn.metrics import accuracy_score

PAD, UNK = 0, 1

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def build_vocab(texts, max_vocab=30000, min_freq=2):
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for word, count in counts.most_common(max_vocab - 2):
        if count >= min_freq:
            vocab[word] = len(vocab)
    return vocab

def encode(text, vocab, max_len=120):
    ids = [vocab.get(w, UNK) for w in tokenize(text)[:max_len]]
    if not ids:
        ids = [UNK]
    return ids

class NewsDataset(Dataset):
    def __init__(self, rows, vocab, max_len=120):
        self.rows = rows
        self.vocab = vocab
        self.max_len = max_len
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        row = self.rows[idx]
        ids = encode(row["text"], self.vocab, self.max_len)
        return torch.tensor(ids, dtype=torch.long), int(row["label"])

def collate_batch(batch):
    sequences, labels = zip(*batch)
    max_len = max(len(x) for x in sequences)
    padded = torch.full((len(sequences), max_len), PAD, dtype=torch.long)
    for i, seq in enumerate(sequences):
        padded[i, :len(seq)] = seq
    return padded, torch.tensor(labels, dtype=torch.long)

class MeanPoolBaseline(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, classes=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.classifier = nn.Linear(embed_dim, classes)
    def forward(self, x):
        mask = (x != PAD).unsqueeze(-1)
        emb = self.embedding(x)
        pooled = (emb * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.classifier(pooled)

class MultiKernelCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, channels=100, classes=4, gated=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, channels, kernel_size=k, padding=k // 2)
            for k in (3, 4, 5)
        ])
        self.gated = gated
        if gated:
            self.gate = nn.Linear(channels * 3, channels * 3)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(channels * 3, classes)
    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)
        features = []
        for conv in self.convs:
            feat = torch.relu(conv(emb))
            features.append(torch.max(feat, dim=2).values)
        combined = torch.cat(features, dim=1)
        if self.gated:
            gate_values = torch.sigmoid(self.gate(combined))
            combined = combined * gate_values
        return self.classifier(self.dropout(combined))

def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            y_pred.extend(logits.argmax(1).cpu().tolist())
            y_true.extend(y.tolist())
    return accuracy_score(y_true, y_pred)

def train_one(model, train_loader, test_loader, device, epochs, name):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        acc = evaluate(model, test_loader, device)
        print(f"{name} | epoch {epoch}/{epochs} | loss={total_loss/len(train_loader):.4f} | test_accuracy={acc:.4f}")
    return evaluate(model, test_loader, device)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["all", "baseline", "cnn", "gated"], default="all")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-train", type=int, default=0, help="0 means use all training data")
    parser.add_argument("--max-test", type=int, default=0, help="0 means use all test data")
    args = parser.parse_args()

    torch.manual_seed(42)
    print("Loading AG News dataset...")
    dataset = load_dataset("fancyzhx/ag_news")
    train_rows = list(dataset["train"])
    test_rows = list(dataset["test"])
    if args.max_train:
        train_rows = train_rows[:args.max_train]
    if args.max_test:
        test_rows = test_rows[:args.max_test]

    vocab = build_vocab((row["text"] for row in train_rows))
    train_ds = NewsDataset(train_rows, vocab)
    test_ds = NewsDataset(test_rows, vocab)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Vocabulary size: {len(vocab)} | Device: {device}")
    models = {
        "baseline": MeanPoolBaseline(len(vocab)),
        "cnn": MultiKernelCNN(len(vocab), gated=False),
        "gated": MultiKernelCNN(len(vocab), gated=True),
    }
    selected = list(models) if args.model == "all" else [args.model]
    results = {}
    for name in selected:
        results[name] = train_one(models[name], train_loader, test_loader, device, args.epochs, name)

    print("\nFINAL COMPARISON")
    for name, score in results.items():
        print(f"{name:10s}: {score:.4f}")
    if "cnn" in results and "gated" in results:
        print(f"Ablation (gated - plain CNN): {results['gated'] - results['cnn']:+.4f}")

if __name__ == "__main__":
    main()
