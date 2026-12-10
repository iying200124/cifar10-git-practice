import torch, torchvision
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision.transforms import v2

ROOT = r"E:\cifar10-git-practice\data"
tf = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                 v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
testset = torchvision.datasets.CIFAR10(root=ROOT, train=False, download=False, transform=tf)
loader = torch.utils.data.DataLoader(testset, batch_size=256, shuffle=False)


class NetOld(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5); self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120); self.fc2 = nn.Linear(120, 84); self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))); x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1); x = F.relu(self.fc1(x)); x = F.relu(self.fc2(x))
        return self.fc3(x)


def conv_bn(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class NetNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 64), conv_bn(64, 64), nn.MaxPool2d(2),
            conv_bn(64, 128), conv_bn(128, 128), nn.MaxPool2d(2),
            conv_bn(128, 256), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(256 * 4 * 4, 256), nn.ReLU(inplace=True), nn.Linear(256, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


old = NetOld(); old.load_state_dict(torch.load(r"E:\cifar10-git-practice\cifar_net.pt", weights_only=True)); old.eval()
new = NetNew(); new.load_state_dict(torch.load(r"E:\cifar10-git-practice\cifar_net_improved.pt", weights_only=True)); new.eval()

c_old = c_new = total = 0
with torch.no_grad():
    for images, labels in loader:
        p_old = old(images).argmax(1); p_new = new(images).argmax(1)
        total += labels.size(0)
        c_old += (p_old == labels).sum().item()
        c_new += (p_new == labels).sum().item()
print("官方模型: %d / %d = %.2f%%" % (c_old, total, 100 * c_old / total))
print("改进模型: %d / %d = %.2f%%" % (c_new, total, 100 * c_new / total))

images, labels = next(iter(loader))
images, labels = images[:8], labels[:8]
with torch.no_grad():
    p_old = old(images).argmax(1); p_new = new(images).argmax(1)

mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
fig, axes = plt.subplots(2, 4, figsize=(13, 7))
for i, ax in enumerate(axes.flat):
    img = (images[i] * 0.5 + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
    t, o, n = labels[i].item(), p_old[i].item(), p_new[i].item()
    ax.set_title("True: %s\nBase: %s %s\nNew: %s %s" %
                 (testset.classes[t],
                  testset.classes[o], "OK" if o == t else "X",
                  testset.classes[n], "OK" if n == t else "X"),
                 fontsize=11,
                 color="black")
fig.suptitle("CIFAR-10 test images: base model %.2f%%  vs  improved model %.2f%%" %
             (100 * c_old / total, 100 * c_new / total), fontsize=13)
fig.tight_layout()
out = r"E:\cifar10-git-practice\对比效果.png"
fig.savefig(out, dpi=140)
print("图片已保存:", out)
