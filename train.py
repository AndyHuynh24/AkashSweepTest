import argparse, json, os, time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

p = argparse.ArgumentParser()
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--batch-size", type=int, default=64)
p.add_argument("--hidden-dim", type=int, default=128)
p.add_argument("--dropout", type=float, default=0.2)
p.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"])
p.add_argument("--epochs", type=int, default=2)
args = p.parse_args()

print(f"Hyperparams: {vars(args)}")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_ds = datasets.MNIST("./data", train=True, download=True, transform=tf)
test_ds = datasets.MNIST("./data", train=False, download=True, transform=tf)
train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
test_dl = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=2)


class Net(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 10),
        )

    def forward(self, x):
        return self.net(x)


model = Net(args.hidden_dim, args.dropout).to(device)
opt = (
    optim.Adam(model.parameters(), lr=args.lr)
    if args.optimizer == "adam"
    else optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
)
loss_fn = nn.CrossEntropyLoss()

loss_curve, acc_curve = [], []
t0 = time.time()
for epoch in range(args.epochs):
    model.train()
    epoch_loss = 0
    n = 0
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        opt.step()
        epoch_loss += loss.item() * x.size(0)
        n += x.size(0)
    avg_loss = epoch_loss / n
    loss_curve.append(avg_loss)

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in test_dl:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    acc = correct / total
    acc_curve.append(acc)
    print(f"epoch {epoch+1}/{args.epochs}  loss={avg_loss:.4f}  accuracy={acc:.4f}")

duration = time.time() - t0
final_acc = acc_curve[-1]
final_loss = loss_curve[-1]

os.makedirs("/output", exist_ok=True)
results = {
    "accuracy": final_acc,
    "loss": final_loss,
    "duration_s": duration,
    "loss_curve": loss_curve,
    "acc_curve": acc_curve,
    "hyperparams": vars(args),
}
with open("/output/results.json", "w") as f:
    json.dump(results, f, indent=2)

# Final line ends up in the commit message → app parses these as metrics
print(f"\nFINAL accuracy: {final_acc:.4f} loss: {final_loss:.4f} duration: {duration:.1f}")
print("Done!")
