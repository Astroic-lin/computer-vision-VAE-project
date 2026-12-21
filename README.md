# CS4186 Binary MNIST VAE

This project tests whether Gaussian smoothing helps a variational autoencoder (VAE) reconstruct noisy MNIST digits. It also uses the same trained model to generate new images and interpolate between two digits.

## Run the full experiment

The binary 28 x 28 MNIST subset is stored at `data/mnist_binary_subset.npz`; its construction is documented in `data/provenance.json`. The pipeline preserves the supplied split of 5,000 training images, 1,000 validation images, and 1,000 test images.

Run these commands from the project root. Package purposes, version guidance and reproducibility notes are documented in `environment dependencies.txt`.

```bash
python -m pip install -r "environment dependencies.txt"
python code/pipeline.py
```

The pipeline creates all output directories, trains a randomly initialized VAE on clean images, and selects the checkpoint with the lowest validation loss. It then generates noisy data, evaluates the model, and saves the results table and figures. No existing checkpoints or preprocessed data are required.

## Data provenance

The subset contains 5,000 training, 1,000 validation and 1,000 test images. Pixels are binary values obtained with a fixed threshold (>127) applied to the official MNIST images; labels are used for stratified subset construction and visual analysis only, never as VAE targets. The split uses seed 4186, and the file's SHA-256 is recorded in `data/provenance.json`.

## Configuration

- [pipeline.json](configuration/pipeline.json) sets `RUN_NAME` and `source_id`. List eight distinct test source IDs in display order. The first two images are also used for the Sobel comparison and latent interpolation.
- [training.json](configuration/training.json) sets `lr`, `batch_size`, `seed`, `epochs`, and the standalone training name `run_name`. Training defaults to 50 epochs. The full pipeline uses `RUN_NAME` for training and leaves both configuration files unchanged.

Choose a new name for each training run. Training stops if the checkpoint directory already exists to protect previous runs. The current `RUN_NAME` is `report_01`; running `python code/pipeline.py` from the project root regenerates the checkpoints, noisy arrays, results table and figures for that run.

## Outputs

| Path                                                 | Contents                                                                                                                                                                                                      |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `data/`                                              | Clean binary subset (`mnist_binary_subset.npz`), provenance record (`provenance.json`), and data documentation (`README.md`). Noisy arrays are regenerated under `data/<RUN_NAME>/` by a full run.        |
| `checkpoints/report_01/`                             | Trained weights (`best.pt` from epoch 49 and `last.pt` from epoch 50), effective settings (`training.json`), batch/epoch log (`report_01.log`), and reconstruction/KL loss histories (`recon_loss.npz`, `kl_loss.npz`). |
| `tables & figures/report_01/test_mse.csv`            | Eight-row mean squared error (MSE) table: four routes (y, G(y), V(y), V(G(y))) at σ = 0.15 and σ = 0.30, averaged over all 1,000 test images.                                          |
| `tables & figures/report_01/settings.json`           | Reproducibility metadata for the submitted run: seed 4186, best epoch 49, β = 1, latent dimension 8, Gaussian kernel settings, and the eight fixed test source IDs.                    |
| `tables & figures/report_01/`                        | Report figures: `loss_curves.png`, `comparison_sigma15.png`, `comparison_sigma30.png`, `sobel.png`, `failure_case.png`, `prior_samples.png` (16 decoder probability images), `interpolation.png` (seven-step latent-mean interpolation), and `test_mse.png`. |

At each noise level (σ = 0.15 and 0.30), the experiment compares the noisy input `y`, Gaussian smoothing `G(y)`, VAE reconstruction `V(y)`, and reconstruction after smoothing `V(G(y))`. All four methods use the same noisy inputs at each level. Both VAE methods use the same validation-selected checkpoint across noise levels.

## Train separately

Set `run_name` in [training.json](configuration/training.json), then run

```bash
python code/train.py
```

## Regenerate figures and results from a checkpoint

Set `RUN_NAME` in [pipeline.json](configuration/pipeline.json) to the name of an existing run under `checkpoints/`. For a model trained separately, use the same `run_name` you chose for training. To show different examples, update `source_id` before running the command.

```bash
python code/evaluate.py
```

Evaluation uses the saved `training.json`, `best.pt`, training log, and loss histories. It regenerates the noisy data and replaces the results and figures for that run without retraining the model.
