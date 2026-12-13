# Lab 3 – CNNs and Transfer Learning on CIFAR-10

## Requirements
- Python 3.10 or newer
- Internet connection for downloading CIFAR-10 and pretrained ResNet18 weights

## Install
```powershell
python -m pip install -r requirements.txt
```

## Run the full lab (small subset for practical runtime)
```powershell
python lab3_cnn.py --epochs 2 --max-train 5000 --max-test 1000 --batch-size 64
```

## Quick test without pretrained ResNet
```powershell
python lab3_cnn.py --epochs 1 --max-train 1000 --max-test 300 --skip-pretrained
```

## What the program does
1. Trains a plain CNN and a residual CNN and compares test accuracy.
2. Uses random crop and horizontal flip for training data, plus batch normalization in both custom CNNs.
3. Uses pretrained ResNet18 on resized CIFAR-10 images.
4. Compares a frozen feature extractor (only final classifier trains) with partial fine-tuning (layer4 and classifier train).
5. Saves `feature_maps.png` and `gradcam.png` in `lab3_outputs`.

The first run downloads CIFAR-10. The full transfer-learning section also downloads pretrained ResNet18 weights. Training time depends on computer speed and internet connection.
