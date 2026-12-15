# 98% on MNIST, 17% on real scans

Day 21 of my daily AI project challenge.

I trained one small CNN on MNIST, then pointed it at the USPS handwritten-digit set - digits
cropped from real scanned envelopes. Same weights, same ten classes. It scored **17.0%**.

Nothing about the model changed. What changed was the input pipeline, and fixing that was
worth 68 accuracy points on the same weights.

## Results

One CNN (two conv blocks, 32/64 channels, ~110k parameters), trained for one epoch on the
60,000 MNIST training digits. Every row below is that same trained model, evaluated on the
2,007 USPS test digits unless noted.

| Input pipeline | Accuracy |
|---|---|
| MNIST test set (same domain, for reference) | 98.02% |
| USPS, naive: resize 16x16 to 28x28, MNIST normalisation | **16.99%** |
| + per-image standardisation (zero mean, unit variance) | 55.31% |
| + MNIST framing: crop to the ink, scale to 20x20, centre in 28x28 | 85.45% |
| + pseudo-labels from the 7,291 **unlabelled** USPS training scans (2 rounds, confidence > 0.90) | 91.98% |
| USPS trained with its own labels (ceiling for this task) | 95.91% |

## What the experiment says

- **A 98% number is a claim about a pipeline, not about a model.** The 81-point drop is not
  the digits being harder; it is the input no longer looking like what the network was
  trained on. USPS digits arrive at 16x16 with different stroke weight, contrast and framing.
- **Framing matters more than statistics.** Per-image standardisation alone recovers 38
  points (17.0% to 55.3%). Cropping to the ink bounding box, scaling the digit to 20x20 and
  centring it in a 28x28 field - which is exactly how MNIST was built - recovers 68 points
  (to 85.5%). The network was mostly confused about where the digit was and how big it was.
- **Unlabelled target data is worth a lot.** Two rounds of pseudo-labelling on the USPS
  *training* split (labels never used) add another 6.5 points, to 92.0%, leaving 3.9 points
  between that and training on real USPS labels (95.9%).
- **The ceiling is not 100% either.** Even supervised on USPS, this small CNN reaches 95.9%,
  so part of the remaining gap is the task, not the shift.

## Files

| File | What it is |
|---|---|
| `shift.py` | trains the CNN, then runs each evaluation/adaptation stage (`train`, `prep`, `align`, `align2`, `pseudo`, `upper`) |
| `make_demo.py` | renders the demo card from `results.json` |
| `results.json` | every accuracy above, with wall-clock per stage |
| `demo.png` | the card, 1280x860 |

## Reproduce

```bash
pip install -r requirements.txt
python shift.py train     # trains on MNIST, evaluates MNIST test + naive USPS
python shift.py prep      # per-image standardisation
python shift.py align2    # MNIST-style framing
python shift.py pseudo    # unsupervised adaptation on unlabelled USPS train
python shift.py upper     # supervised USPS ceiling
python make_demo.py
```

MNIST and USPS are both fetched by torchvision, so no manual downloads. Everything runs on
one CPU core; the longest stage is the single MNIST training epoch (~70 s).

One small AI project every day. Tomorrow: another one.

`#AI #MachineLearning #Python #100DaysOfCode #DataScience #ComputerVision`
