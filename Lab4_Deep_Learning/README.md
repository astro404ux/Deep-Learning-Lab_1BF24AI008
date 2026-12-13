# Deep Learning Lab 4

This lab contains:
1. AG News text classification: mean-pooled embedding baseline, multi-kernel 1D CNN, and gated-convolution extension.
2. NumPy vanilla RNN: manual BPTT, numerical gradient check, hidden-state visualization, and spoken-digit classification from prepared MFCC sequences.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Part A — AG News

Run:

```bash
python ag_news_cnn.py --model all --epochs 3
```

The script downloads AG News through Hugging Face `datasets` on the first run. It trains and compares:
- `baseline`: embedding followed by mean pooling and a classifier
- `cnn`: parallel 1D convolutions with kernel sizes 3, 4, and 5
- `gated`: the same multi-kernel CNN with a learnable gate on convolution features

The gated model is the student-designed extension. The comparison between `cnn` and `gated` is the ablation. Results are printed as test accuracy.

Optional quick test:

```bash
python ag_news_cnn.py --model all --epochs 1 --max-train 5000 --max-test 1000
```

## Part B — NumPy RNN and MFCC spoken digits

The RNN code uses NumPy only for its implementation. Run the gradient check and a small synthetic demonstration:

```bash
python numpy_rnn_mfcc.py --demo
```

For the spoken-digit experiment, prepare an `.npz` file containing:
- `X_train`: shape `(number_of_samples, time_steps, mfcc_features)`
- `y_train`: integer digit labels, normally 0–9
- `X_test`: same feature shape as `X_train`
- `y_test`: integer digit labels

Then run:

```bash
python numpy_rnn_mfcc.py --data data/mfcc_digits.npz --epochs 30
```

The program also accepts `X_val` and `y_val`, but they are optional. If your prepared MFCC file uses different key names or shape, adjust the loading section near the top of `numpy_rnn_mfcc.py`.

## Suggested screenshots/evidence for evaluation

1. AG News test accuracy for baseline, CNN, and gated CNN.
2. Printed comparison showing the gated-convolution ablation.
3. Numerical gradient-check maximum error.
4. Hidden-state evolution plot (`hidden_state_evolution.png`).
5. Spoken-digit test accuracy and confusion matrix (`mfcc_confusion_matrix.png`).

Note: exact accuracy depends on training time, random seed, and dataset setup. Do not copy or claim results you have not run.
