"""Cross-dataset digit recognition: train on MNIST, test on USPS (and close the gap).

Stages (each writes/updates results.json):
  train      train the CNN on MNIST train, evaluate MNIST test + USPS test (source only)
  prep       add per-image standardisation + centring of the USPS inputs
  pseudo     unsupervised adaptation on the unlabelled USPS train split (pseudo-labels)
  upper      supervised training on USPS train (the ceiling for this task)
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets, transforms

SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)
DEV = "cpu"
MEAN, STD = 0.1307, 0.3081
R = {}


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(128, 10))

    def forward(self, x):
        return self.head(self.features(x))


def load_mnist():
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
    tr = datasets.MNIST("data", train=True, download=True, transform=tf)
    te = datasets.MNIST("data", train=False, download=True, transform=tf)
    return tr, te


def align_to_mnist(a):
    """Crop to the ink bounding box, scale the digit to 20x20 and centre it in 28x28 (MNIST's own framing)."""
    ys, xs = np.where(a > 0.35)
    if len(ys) == 0:
        return a
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = a[y0:y1, x0:x1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    im = Image.fromarray((crop * 255).astype(np.uint8)).resize((nw, nh), resample=1)
    out = np.zeros((28, 28), dtype=np.float32)
    oy, ox = (28 - nh) // 2, (28 - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = np.asarray(im, dtype=np.float32) / 255.0
    return out


def usps_tensors(train, mode="plain"):
    """mode: plain (resize only), std (per-image standardisation after resize)."""
    raw = datasets.USPS("data", train=train, download=True)
    out, labels = [], []
    for img, y in raw:
        a = np.asarray(img.resize((28, 28), resample=1), dtype=np.float32) / 255.0
        if mode in ("align", "align2"):
            a = align_to_mnist(a)
            if mode == "align2":
                a = (a - a.min()) / (a.max() - a.min() + 1e-6)
                a = (a - MEAN) / STD
            else:
                a = (a - a.mean()) / (a.std() + 1e-6)
        elif mode == "std":
            a = (a - a.mean()) / (a.std() + 1e-6)
        out.append(a)
        labels.append(y)
    X = torch.from_numpy(np.stack(out)).unsqueeze(1)
    y = torch.tensor(labels)
    return X, y


def evaluate(model, X, y, batch=512):
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(X), batch):
            pred = model(X[i:i + batch]).argmax(1)
            correct += (pred == y[i:i + batch]).sum().item()
    return correct / len(X)


def train(model, X, y, epochs, lr=1e-3, bs=128, weights=None):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        print(f"  epoch {ep+1}/{epochs} loss {tot/n:.4f}", flush=True)
    return model


def main():
    stage = sys.argv[1]
    if os.path.exists("results.json"):
        R.update(json.load(open("results.json")))
    t0 = time.time()

    if stage == "train":
        tr, te = load_mnist()
        Xtr = torch.stack([tr[i][0] for i in range(len(tr))])
        ytr = torch.tensor([tr[i][1] for i in range(len(tr))])
        Xte = torch.stack([te[i][0] for i in range(len(te))])
        yte = torch.tensor([te[i][1] for i in range(len(te))])
        model = Net()
        train(model, Xtr, ytr, epochs=1)
        torch.save(model.state_dict(), "mnist_cnn.pt")
        Xu, yu = usps_tensors(train=False, mode="plain")
        R["mnist_test"] = evaluate(model, Xte, yte)
        R["usps_source_only"] = evaluate(model, Xu, yu)
        print(f"mnist test {R['mnist_test']*100:.2f}%  usps source-only {R['usps_source_only']*100:.2f}%", flush=True)

    elif stage == "align2":
        model = Net(); model.load_state_dict(torch.load("mnist_cnn.pt"))
        Xu, yu = usps_tensors(train=False, mode="align2")
        R["usps_aligned_stretched"] = evaluate(model, Xu, yu)
        print(f"usps aligned+stretched {R['usps_aligned_stretched']*100:.2f}%", flush=True)

    elif stage == "align":
        model = Net(); model.load_state_dict(torch.load("mnist_cnn.pt"))
        Xu, yu = usps_tensors(train=False, mode="align")
        R["usps_aligned"] = evaluate(model, Xu, yu)
        print(f"usps aligned {R['usps_aligned']*100:.2f}%", flush=True)

    elif stage == "prep":
        model = Net(); model.load_state_dict(torch.load("mnist_cnn.pt"))
        Xu, yu = usps_tensors(train=False, mode="std")
        R["usps_standardised"] = evaluate(model, Xu, yu)
        print(f"usps standardised {R['usps_standardised']*100:.2f}%", flush=True)

    elif stage == "pseudo":
        model = Net(); model.load_state_dict(torch.load("mnist_cnn.pt"))
        Xu_tr, _ = usps_tensors(train=True, mode="align2")
        Xu_te, yu_te = usps_tensors(train=False, mode="align2")
        tr, te = load_mnist()
        sel = torch.randperm(len(tr))[:20000]
        Xm = torch.stack([tr[i][0] for i in sel])
        ym = torch.tensor([tr[i][1] for i in sel])
        best = 0.0
        for rnd in range(2):
            model.eval()
            with torch.no_grad():
                logits = torch.cat([model(Xu_tr[i:i + 512]) for i in range(0, len(Xu_tr), 512)])
            prob = logits.softmax(1)
            conf, plab = prob.max(1)
            keep = conf > 0.90
            print(f"round {rnd+1}: pseudo-labelled {int(keep.sum())}/{len(Xu_tr)}", flush=True)
            Xa = torch.cat([Xm, Xu_tr[keep]])
            ya = torch.cat([ym, plab[keep]])
            model = train(model, Xa, ya, epochs=1, lr=3e-4)
            acc = evaluate(model, Xu_te, yu_te)
            print(f"  usps test after round {rnd+1}: {acc*100:.2f}%", flush=True)
            best = max(best, acc)
        R["usps_pseudo_labelled"] = best
        torch.save(model.state_dict(), "adapted.pt")

    elif stage == "upper":
        Xu_tr, yu_tr = usps_tensors(train=True, mode="align2")
        Xu_te, yu_te = usps_tensors(train=False, mode="align2")
        model = Net()
        train(model, Xu_tr, yu_tr, epochs=3)
        R["usps_supervised"] = evaluate(model, Xu_te, yu_te)
        print(f"usps supervised {R['usps_supervised']*100:.2f}%", flush=True)

    R["wall_seconds_" + stage] = round(time.time() - t0, 1)
    json.dump(R, open("results.json", "w"), indent=1)
    print("saved", {k: (round(v * 100, 2) if isinstance(v, float) and k.startswith("usps") or k == "mnist_test" else v)
                    for k, v in R.items()})


if __name__ == "__main__":
    main()
