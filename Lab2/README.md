# Lab 2 – NumPy RNN, BPTT and Spoken-Digit Classification

## Aim
Implement a basic recurrent neural network (RNN) using NumPy, train it using Backpropagation Through Time (BPTT), verify the gradients numerically, visualize hidden-state evolution, and classify spoken digits from prepared MFCC sequences.

## Files
- `numpy_rnn_mfcc.py` – complete NumPy implementation, gradient check, visualization and MFCC classifier.
- `requirements.txt` – required Python packages.

## 1. Setup (Windows PowerShell)
Open PowerShell in this `Lab2` folder and run:

```powershell
python -m pip install -r requirements.txt
```

## 2. Run the code check/demo first
This runs the numerical gradient check, trains on a small synthetic sequence dataset, and saves a hidden-state plot. The synthetic data is only a pipeline test; it is **not** the spoken-digit experiment.

```powershell
python numpy_rnn_mfcc.py --demo
```

Expected outputs in `lab2_outputs`:
- `hidden_state_evolution.png`
- `rnn_model.npz`
- `test_predictions.npz`

The gradient-check error should be very small (normally below `1e-5`) and the program should print `Gradient check passed.` Exact training accuracy can vary.

## 3. Run spoken-digit classification on the prepared MFCC dataset
Place the prepared dataset file in this folder (or use its full path). The default loader looks for a feature array named one of `X`, `x`, `features`, `mfcc`, `MFCC`, `data`, or `sequences`, and a label array named one of `y`, `Y`, `labels`, `label`, `targets`, or `target`.

The recommended feature shape is:

- `X`: `(number_of_samples, time_steps, MFCC_features)`
- `y`: `(number_of_samples,)`, containing the digit labels

For example, if the file is named `spoken_digits_mfcc.npz` and contains `X` and `y`:

```powershell
python numpy_rnn_mfcc.py --data spoken_digits_mfcc.npz --epochs 50
```

If the arrays use different names, provide their keys:

```powershell
python numpy_rnn_mfcc.py --data spoken_digits_mfcc.npz --x-key mfcc_features --y-key digit_labels
```

Variable-length sequences are also supported when stored as a one-dimensional object array of 2D `(time_steps, MFCC_features)` arrays. Optional sequence lengths can be supplied in an array named `lengths`, `seq_lengths`, or `sequence_lengths`, or by using `--lengths-key`.

**Important:** The MFCC dataset was not included with this code package. The actual spoken-digit classification run and its accuracy must be produced using the prepared dataset supplied for your course. Do not report the synthetic demo accuracy as spoken-digit accuracy.

## What the implementation does
1. **RNN forward pass:** applies a tanh recurrent hidden-state update at each time step and uses the final hidden state for classification.
2. **BPTT:** computes gradients by traversing the sequence backward and accumulates gradients for the input-to-hidden, hidden-to-hidden and hidden-to-output weights.
3. **Numerical gradient check:** compares analytical gradients with central finite-difference estimates on a small test problem.
4. **Training:** uses mini-batch gradient descent with gradient clipping.
5. **Visualization:** saves a heatmap showing how hidden-unit activations change over time.
6. **Classification:** loads prepared MFCC sequences, splits train/test data, standardizes features using training data, trains the RNN and reports test accuracy.

## Notes
- The implementation uses NumPy for the RNN and BPTT; it does not use PyTorch or TensorFlow.
- Input sequences should be arranged as `(samples, time_steps, features)`.
- Keep the prepared dataset private if it is subject to course or dataset licensing restrictions. The code and README can be committed without the dataset.
