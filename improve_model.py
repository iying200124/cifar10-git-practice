import time, torch, torchvision
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import v2

torch.manual_seed(0)
ROOT = r"E:\cifar10-git-practice\data"
EPOCHS = 10
BATCH = 128
LR = 0.05

train_tf = v2.Compose([
    v2.RandomCrop(32, padding=4),
    v2.RandomHorizontalFlip(),
    v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
    v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
test_tf = v2.Compose([
    v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
    v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

trainset = torchvision.datasets.CIFAR10(root=ROOT, train=True, download=False, transform=train_tf)
testset = torchvision.datasets.CIFAR10(root=ROOT, train=False, download=False, transform=test_tf)
trainloader = DataLoader(trainset, batch_size=BATCH, shuffle=True, num_workers=0)
testloader = DataLoader(testset, batch_size=256, shuffle=False, num_workers=0)


def conv_bn(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Net2(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 64), conv_bn(64, 64), nn.MaxPool2d(2),      # 16x16
            conv_bn(64, 128), conv_bn(128, 128), nn.MaxPool2d(2),  # 8x8
            conv_bn(128, 256), nn.MaxPool2d(2),                    # 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(256 * 4 * 4, 256), nn.ReLU(inplace=True),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


net = Net2()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(net.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

print("模型参数量: %.2f M" % (sum(p.numel() for p in net.parameters()) / 1e6), flush=True)
t_all = time.time()
for epoch in range(EPOCHS):
    net.train()
    t0 = time.time()
    run_loss = 0.0
    for i, (images, labels) in enumerate(trainloader, 1):
        optimizer.zero_grad()
        loss = criterion(net(images), labels)
        loss.backward()
        optimizer.step()
        run_loss += loss.item()
        if i % 100 == 0:
            print("  轮%d 批%d/%d 平均loss %.3f" % (epoch + 1, i, len(trainloader), run_loss / i), flush=True)
    scheduler.step()
    print("轮 %d 完成，平均loss %.3f，用时 %.0f 秒" % (epoch + 1, run_loss / len(trainloader), time.time() - t0), flush=True)

net.eval()
correct = total = 0
with torch.no_grad():
    for images, labels in testloader:
        _, pred = torch.max(net(images), 1)
        total += labels.size(0)
        correct += (pred == labels).sum().item()
acc = 100 * correct / total
print("=== 改进模型测试准确率: %d / %d = %.2f%% ===" % (correct, total, acc), flush=True)
print("总用时 %.1f 分钟" % ((time.time() - t_all) / 60), flush=True)
torch.save(net.state_dict(), r"E:\cifar10-git-practice\cifar_net_improved.pt")
print("权重已保存: cifar_net_improved.pt", flush=True)
