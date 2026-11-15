from pathlib import Path
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

CLASSES = ['adidas', 'converse', 'nike']

# 1. Dataset personalizat pentru încălțăminte
class ShoeDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.classes = CLASSES
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.img_dir / row['filename']
        image = Image.open(img_path).convert('RGB')
        label = self.class_to_idx[row['label']]

        if self.transform:
            image = self.transform(image)

        return image, label

# 2. Arhitectura bazată pe MobileNetV3-Small
class ShoeClassifier(nn.Module):
    def __init__(self, num_classes=3, threshold=0.70, pretrained=True):
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = models.mobilenet_v3_small(weights=weights)
        in_features = self.backbone.classifier[3].in_features
        self.backbone.classifier[3] = nn.Linear(in_features, num_classes)
        self.threshold = threshold
        self.classes = CLASSES

    def forward(self, x):
        return self.backbone(x)

    def predict(self, x):
        self.eval()
        with torch.no_grad():
            probs = torch.softmax(self.forward(x), dim=1)
            max_probs, preds = torch.max(probs, dim=1)

            results = []
            for max_p, pred in zip(max_probs, preds):
                if max_p.item() < self.threshold:
                    results.append("unknown")
                else:
                    results.append(self.classes[pred.item()])
            return results

def train_and_save():
    project_dir = Path(__file__).resolve().parent

    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    dataset = ShoeDataset(
        csv_file=project_dir / 'train-output.csv',
        img_dir=project_dir / 'train-input',
        transform=train_transform,
    )
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Se rulează pe dispozitivul: {device}")

    model = ShoeClassifier(num_classes=3, threshold=0.70)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    model.train()
    epochs = 10
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        print(f"Epoca {epoch+1}/{epochs} - Loss: {epoch_loss:.4f} - Acuratețe: {epoch_acc:.4f}")

    # Salvăm doar greutățile (+ metadate simple), compatibil cu weights_only=True
    model.to('cpu')
    out_path = project_dir / 'main.pt'
    sd = model.state_dict()
    ckpt = {
        'tau': 0.70,
        'threshold': 0.70,
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225],
        'model_state_dict': sd,
        'state_dict': sd,
        'model': sd,
        'classes': CLASSES,
        'class_names': CLASSES,
        'labels': CLASSES,
        'class_to_idx': {c: i for i, c in enumerate(CLASSES)},
        'idx_to_class': {i: c for i, c in enumerate(CLASSES)},
        'num_classes': len(CLASSES),
        'arch': 'mobilenet_v3_small',
        'img_size': 256,
        'size': 256,
        'input_size': 256,
    }
    torch.save(ckpt, out_path)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"main.pt generat: {size_mb:.2f} MB")
    assert size_mb <= 10, f"main.pt are {size_mb:.2f} MB, depășește 10 MB!"

if __name__ == '__main__':
    train_and_save()