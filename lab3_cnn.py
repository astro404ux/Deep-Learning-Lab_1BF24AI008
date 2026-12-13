"""
Lab 3: CNN Architectures and Transfer Learning on CIFAR-10
Tasks:
1. Compare a plain CNN with a residual CNN.
2. Use data augmentation and batch normalization.
3. Compare frozen feature extraction with partial fine-tuning using pretrained ResNet18.
4. Visualize feature maps and Grad-CAM explanations.

Example:
python lab3_cnn.py --epochs 2 --max-train 5000 --max-test 1000 --batch-size 64

For a quick test:
python lab3_cnn.py --epochs 1 --max-train 1000 --max-test 300 --skip-pretrained
"""
import argparse
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt

CLASSES = ("plane", "car", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class PlainCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(128, num_classes)
    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = nn.Identity() if stride == 1 and in_ch == out_ch else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
    def forward(self, x):
        identity = self.skip(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)

class ResidualCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False),
                                   nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.layer1 = ResidualBlock(32, 32)
        self.layer2 = ResidualBlock(32, 64, stride=2)
        self.layer3 = ResidualBlock(64, 128, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)
    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.fc(self.pool(x).flatten(1))

def make_loaders(data_dir, max_train, max_test, batch_size, workers=0):
    # Augmentation is applied to training images only.
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616))
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616))
    ])
    train_set = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_tf)
    if max_train:
        train_set = Subset(train_set, range(min(max_train, len(train_set))))
    if max_test:
        test_set = Subset(test_set, range(min(max_test, len(test_set))))
    return (DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=workers),
            DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=workers))

def train_one(model, train_loader, test_loader, device, epochs, name, lr=1e-3):
    model.to(device)
    optimizer = optim.Adam((p for p in model.parameters() if p.requires_grad), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        test_acc = evaluate(model, test_loader, device)
        print(f"{name} | epoch {epoch+1}/{epochs} | loss={total_loss/total:.4f} | test_accuracy={test_acc:.4f}")
    return evaluate(model, test_loader, device)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        pred = model(images).argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return correct / max(total, 1)

def pretrained_model(mode, device):
    # ResNet18 is pretrained on ImageNet. Replace its final layer for 10 CIFAR classes.
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 10)
    if mode == "frozen":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
    else:  # partial fine-tuning: train layer4 and the new classifier
        for p in model.parameters():
            p.requires_grad = False
        for p in model.layer4.parameters():
            p.requires_grad = True
        for p in model.fc.parameters():
            p.requires_grad = True
    # CIFAR images are 32x32; ResNet can process them after resizing to 224.
    return model.to(device)

def make_transfer_loaders(data_dir, max_train, max_test, batch_size):
    mean=(0.485, 0.456, 0.406); std=(0.229, 0.224, 0.225)
    train_tf=transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.Resize((224,224)), transforms.ToTensor(), transforms.Normalize(mean,std)])
    test_tf=transforms.Compose([
        transforms.Resize((224,224)), transforms.ToTensor(), transforms.Normalize(mean,std)])
    tr=datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tf)
    te=datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_tf)
    if max_train: tr=Subset(tr, range(min(max_train,len(tr))))
    if max_test: te=Subset(te, range(min(max_test,len(te))))
    return (DataLoader(tr,batch_size=batch_size,shuffle=True,num_workers=0),
            DataLoader(te,batch_size=batch_size,shuffle=False,num_workers=0))

def visualize_feature_maps(model, loader, device, out_dir):
    model.eval()
    images, _ = next(iter(loader))
    x = images[:1].to(device)
    # First convolution layer provides an accessible feature-map tensor.
    with torch.no_grad():
        fmap = model.stem[0](x) if isinstance(model, ResidualCNN) else model.features[0](x)
    count=min(8, fmap.shape[1])
    fig, axes=plt.subplots(1,count,figsize=(2*count,2.5))
    if count==1: axes=[axes]
    for i,ax in enumerate(axes):
        ax.imshow(fmap[0,i].cpu().numpy(), cmap="viridis")
        ax.set_title(f"Map {i+1}"); ax.axis("off")
    plt.tight_layout()
    path=os.path.join(out_dir,"feature_maps.png")
    plt.savefig(path,dpi=150); plt.close()
    print(f"Saved {path}")

def gradcam_resnet(model, loader, device, out_dir):
    model.eval()
    images, labels = next(iter(loader))
    image=images[:1].to(device)
    target_layer=model.layer4[-1].conv2
    activations, gradients={}, {}
    def forward_hook(module, inp, out): activations["value"]=out
    def backward_hook(module, grad_in, grad_out): gradients["value"]=grad_out[0]
    h1=target_layer.register_forward_hook(forward_hook)
    h2=target_layer.register_full_backward_hook(backward_hook)
    model.zero_grad()
    output=model(image)
    class_id=int(output.argmax(1).item())
    output[0,class_id].backward()
    acts=activations["value"]
    grads=gradients["value"]
    weights=grads.mean(dim=(2,3),keepdim=True)
    cam=torch.relu((weights*acts).sum(dim=1,keepdim=True))
    cam=torch.nn.functional.interpolate(cam,size=(224,224),mode="bilinear",align_corners=False)
    cam=cam[0,0].detach().cpu().numpy()
    cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
    # Undo ImageNet normalization for display.
    img=image[0].detach().cpu().permute(1,2,0).numpy()
    mean=np.array([0.485,0.456,0.406]); std=np.array([0.229,0.224,0.225])
    img=np.clip(img*std+mean,0,1)
    fig,ax=plt.subplots(figsize=(5,5))
    ax.imshow(img); ax.imshow(cam,cmap="jet",alpha=0.4)
    ax.set_title(f"Grad-CAM: predicted {CLASSES[class_id]} (true {CLASSES[int(labels[0])]})")
    ax.axis("off"); plt.tight_layout()
    path=os.path.join(out_dir,"gradcam.png")
    plt.savefig(path,dpi=150); plt.close()
    h1.remove(); h2.remove()
    print(f"Saved {path}")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-dir",default="./data")
    parser.add_argument("--out-dir",default="./lab3_outputs")
    parser.add_argument("--epochs",type=int,default=2)
    parser.add_argument("--max-train",type=int,default=5000)
    parser.add_argument("--max-test",type=int,default=1000)
    parser.add_argument("--batch-size",type=int,default=64)
    parser.add_argument("--skip-pretrained",action="store_true",
                        help="Skip transfer learning if pretrained weights cannot be downloaded.")
    args=parser.parse_args()
    os.makedirs(args.out_dir,exist_ok=True)
    set_seed()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    train_loader,test_loader=make_loaders(args.data_dir,args.max_train,args.max_test,args.batch_size)
    print("\n--- Plain CNN ---")
    plain=PlainCNN()
    plain_acc=train_one(plain,train_loader,test_loader,device,args.epochs,"Plain CNN")
    print("\n--- Residual CNN ---")
    residual=ResidualCNN()
    residual_acc=train_one(residual,train_loader,test_loader,device,args.epochs,"Residual CNN")
    print("\n--- Feature-map visualization ---")
    visualize_feature_maps(residual, test_loader, device, args.out_dir)
    print("\n--- Transfer learning: pretrained ResNet18 ---")
    if not args.skip_pretrained:
        try:
            transfer_train,transfer_test=make_transfer_loaders(args.data_dir,args.max_train,args.max_test,args.batch_size)
            frozen=pretrained_model("frozen",device)
            frozen_acc=train_one(frozen,transfer_train,transfer_test,device,args.epochs,"Frozen feature extraction",lr=1e-3)
            partial=pretrained_model("partial",device)
            partial_acc=train_one(partial,transfer_train,transfer_test,device,args.epochs,"Partial fine-tuning",lr=1e-4)
            print("\n--- Grad-CAM visualization ---")
            gradcam_resnet(partial,transfer_test,device,args.out_dir)
        except Exception as exc:
            print(f"Pretrained/transfer-learning section could not finish: {exc}")
            print("Check internet access and torchvision installation, then run again.")
            frozen_acc=partial_acc=None
    else:
        frozen_acc=partial_acc=None
        print("Skipped pretrained section by request.")
    print("\nFINAL COMPARISON")
    print(f"Plain CNN accuracy   : {plain_acc:.4f}")
    print(f"Residual CNN accuracy: {residual_acc:.4f}")
    if frozen_acc is not None:
        print(f"Frozen ResNet18      : {frozen_acc:.4f}")
        print(f"Partial fine-tuning  : {partial_acc:.4f}")
    print(f"\nVisualizations are in: {args.out_dir}")

if __name__=="__main__":
    main()
