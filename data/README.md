# Data Documentation

## Overview

This directory holds the binary MNIST subset used by the CS4186 integrated project and the record of how it was built. The VAE is trained on the clean binary images only; labels are never used as training targets.

## Files

| File | Purpose |
| --- | --- |
| `mnist_binary_subset.npz` | The clean binary subset, split into train / validation / test. |
| `provenance.json` | Source URL, official-file MD5 checksums, split rule, seed, and the SHA-256 of the subset file. |
| `README.md` | This document. |

Noisy arrays are not stored in the submitted data directory. A full pipeline run regenerates them under `data/<RUN_NAME>/` from the saved seed; see the project root `README.md`.

## Construction

- **Source.** The official MNIST files at `https://ossci-datasets.s3.amazonaws.com/mnist/`. The MD5 checksums of the four downloaded `.gz` files are recorded in `provenance.json`.
- **Binarisation.** Every source pixel is thresholded at `>127`, yielding values in `{0, 1}`. The images are binary, not raw grayscale.
- **Sampling.** 5,000 training, 1,000 validation and 1,000 test images, stratified so that each digit class contributes 500 / 100 / 100 images respectively.
- **Split rule.** Training and validation are disjoint subsets of the official training set; the test set is drawn from the official `t10k` set.
- **Seed.** 4186, used for the stratified sampling.

## Array keys

Each split `s` in `{train, val, test}` is stored as three arrays:

- `x_s` — binary images, shape `(N, 28, 28)`, values `{0, 1}`.
- `y_s` — digit labels in `{0, ..., 9}`, used for stratified construction and visual analysis only.
- `source_ids_s` — the local index of each image inside its own source set. Training and validation IDs index the official 60,000-image training set; test IDs index the official 10,000-image test set. Because the two source sets are indexed independently, an identical numeric ID appearing in a validation row and a test row does **not** denote the same image. Training and validation IDs do not overlap.

## Noise realisations

The pipeline draws standard-normal noise with the saved seed, scales it by `σ = 0.15` and `σ = 0.30`, and stores `y = clip(x + σ·ε, 0, 1)` in `data/<RUN_NAME>/noisy_{train,val,test}.npz` under the keys `sigma15`, `sigma30`, `source_ids` and `labels`. The same realisations are reused by every comparison route, so all four routes are scored on identical noisy inputs.

## Integrity check

Verify the submitted subset against the recorded hash:

```bash
python -c "import hashlib,pathlib; p=pathlib.Path('data/mnist_binary_subset.npz'); print(hashlib.sha256(p.read_bytes()).hexdigest())"
```

The printed value must match `sha256` in `provenance.json` (`980c2964a5fdc0ce9ec2b5df9216f8fcabd2d48b66916394844e1dfa3e0917f6`).
