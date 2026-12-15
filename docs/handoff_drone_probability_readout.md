# Handoff: drone SegFormer probabilities are read out with the wrong function

Status as of 2026-12-15: diagnosed, not fixed. Nothing downstream has been rebuilt.

## The problem

The drone flowering and deciduous SegFormer models
(`drone_{flower,decid}_geo_out/epoch_020.pth`) have a two-channel head
(`num_labels=2`, background and event), trained by
`scripts/train_drone_image_segformer.py` with the Hugging Face default loss,
softmax cross-entropy over the two channels. The training script's own
evaluation uses `argmax` over the channels, which is consistent with that.

Inference instead takes the sigmoid of the event channel alone and ignores the
background channel:

```python
conf = torch.sigmoid(logits.squeeze()[1]).numpy()   # scripts/crown_classification.py:260
```

The probability the model was trained to produce is the softmax of the event
channel, `torch.softmax(logits, dim=0)[1]`, which is `sigmoid(l1 - l0)`.

## What it does to the numbers

Measured on 5.3 M pixels of the central 50 ha mosaic of 2023-03-14
(`ava/local/BCI_ava_2023_03_14_orthomosaic.tif`, nine 768 px windows) with
`crown_classification.preprocess` and both models:

| | flowering | deciduous |
|---|---|---|
| median pixel value, current sigmoid read-out | 0.078 | 0.122 |
| median pixel value, softmax | 0.009 | 0.015 |
| pixels above 0.5, sigmoid | 3.16% | 1.86% |
| pixels above 0.5, softmax | 3.15% | 1.87% |
| pixels whose 0.5 call differs | 0.04% | 0.05% |

- **The floor is inflated about tenfold.** A pixel with nothing happening reads
  0.07-0.12 instead of about 0.01. The saved rasters in
  `results/classifications/` show the same floor (2023-03-14: median 0.09
  flowering, 0.11 deciduous).
- **Pixel-level 0.5 calls are nearly unchanged.** At sigmoid(l1) = 0.5 the
  logit l1 is 0 and l0 is close to 0, so both read-outs cross 0.5 at almost the
  same pixels. Pixels the sigmoid calls an event have a median softmax of 0.93
  to 0.95.
- **The "either event" floor of 0.2 is mostly arithmetic on top of this.** The
  crown series use `p_event = 1 - (1 - p_flower)(1 - p_decid)`
  (`drone_planet_phenology.load_drone_crowns`), so two floors of about 0.09 and
  0.11 give 1 - 0.91 x 0.89 = 0.19. With softmax it would be about 0.02.
- **Crown means are worse than pixels.** The per-crown value is the mean of the
  pixel values over the crown (`extract_crown_stats_from_masks.py`,
  `rasterstats` mean). A crown half covered by flowers reads roughly
  0.5 x 0.95 + 0.5 x 0.08 = 0.52 under the sigmoid and 0.5 x 0.95 + 0.5 x 0.01
  = 0.48 under softmax; the floor inflates every partial crown.

## A cheaper route: the softmax can be recovered from the saved rasters

In both models the two logits are almost exact mirror images: corr(l0, l1) is
-0.993 (flowering) and -0.987 (deciduous), with l0 + l1 nearly constant (mean
-0.21 and +0.25, SD 0.09 and 0.13). So

    softmax = sigmoid(l1 - l0) ~ sigmoid(2 * logit(s) - c)

where s is the stored sigmoid value and c is the mean of l0 + l1. Recovering
softmax from s alone this way has a median absolute error of 0.0003
(flowering) and 0.0011 (deciduous), 95th percentile 0.005 and 0.009, 99th
percentile 0.04 and 0.03 (empirical binned mapping on the same pixels).

Caveats:
- It must be applied **per pixel** to `results/classifications/*.tif` and the
  crown means re-extracted. Applying it to the crown means in the `.nc4` files
  is wrong, because the transform is not linear.
- The rasters are rounded to 0.01 (`concat_classifications.round_to_precision`),
  so at the floor s takes only a few values (0.07, 0.08, ...) and the
  recovered softmax is quantized (about 0.007, 0.009, ...). That is harmless for
  a floor but makes low values coarse.
- c was measured on one mosaic. Check it on a phantom and a mavic mosaic from
  different seasons before relying on it.

## Recommended plan

1. **Fix the read-out in code** (small, do first). Replace the sigmoid line
   with the softmax in every script that applies these two-channel models:
   - `scripts/crown_classification.py:260` (the production path, run by
     `run_crown_pipeline.sh` via `scripts/slurm/crown_classify.sh`)
   - `scripts/apply_drone_image_segformer.py:54`
   - `scripts/deploy_drone_image_segformer.py:51`
   - `scripts/compare_drone_radiometry.py:909`
   - `scripts/deploy_planet_image_segformer.py:55` (the Planet SegFormer also
     has `num_labels=2` in `train_planet_image_segformer.py`; the current
     analysis uses Mask R-CNN on Planet, so nothing current depends on it)

   Leave `train_planet_image_dinov3.py` and `train_crown_pse_ltae.py` alone:
   they have one output and are trained with BCE, so their sigmoid is correct.

2. **Interim, no model run:** convert the saved rasters per pixel with the
   mapping above (fit c per model on a few mosaics, write to a new directory,
   do not overwrite), re-run `extract_crown_stats_from_masks.py` into new
   `.nc4` files, and point the analysis at them. This takes hours on a laptop.

3. **Definitive:** re-run drone inference on gattaca2 with the fixed
   `crown_classification.py`. From `docs/active_learning_labeling_design.md`:
   202 mosaics x 2 models = 404 array tasks of about 18.5 min each (4 CPUs,
   16 GB, CPU only), about 125 task-hours, so a day or less at the default 20
   concurrent tasks (`MAX_CONCURRENT`). Use `config/pipeline_mavic.sh` and the
   phantom equivalent, writing to a new `OUTDIR` so the current results stay
   for comparison. Then `concat`, then rebuild both per-crown tables
   (`crown_classifications.nc4`, 106 phantom mosaics, and
   `crown_classifications_mavic.nc4`, 96 mavic mosaics; see the README table
   for the crown maps each uses). Read `docs/gattaca2_cluster.md` first.

4. **Compare old and new** before replacing anything: per-crown floor, the
   share of crown-flights over 0.5, and the classifier evaluation against
   Vicente's labels (`compare_classifications_to_gt.py`,
   `plot_drone_classifier_eval.py`).

## What depends on the drone probabilities

Expect little change where only the order of values matters, and real change
wherever a fixed threshold or the probability's level is used.

Likely unaffected or nearly so:
- Pearson and Spearman correlations of drone with Planet
  (`individual_phenology.py scales`, `drone_planet_phenology.py correlate`):
  the read-out is monotone per pixel, so crown series keep almost the same
  shape. Expect small shifts, since crown means of a nonlinear transform do not
  keep exactly the same order.
- ROC and PR curves of the drone classifier against manual labels, for the
  same reason.
- Planet training labels: `apply_drone_labels_coreg.py` thresholds the pixel
  rasters at 0.5, where the two read-outs agree on 99.95% of pixels. But its
  default `mode='both'` thresholds the union `1 - (1 - p_flower)(1 - p_decid)`,
  and the inflated floor of one model pushes borderline pixels of the other
  over 0.5 (for example 0.45 and 0.12 give 0.52, while softmax gives about 0.41
  and 0.015). Count how many label pixels change before deciding whether the
  Planet chips need rebuilding.

Affected:
- Crown-level 0.5 thresholds on crown-mean probabilities:
  `drone_planet_phenology.load_drone_crowns` (`flower`, `decid`, the drone
  shares in the species heatmaps), `compare_classifications_to_gt.py`
  (`--flower-threshold`, `--decid-threshold`, default 0.5) and
  `plot_drone_classifier_eval.py` (`THRESHOLD = 0.5`).
- Tree-level timing (`individual_phenology.py repeat`): a tree-season counts
  only if the probability exceeds 0.5 on some flight (`tree_peak`,
  `thresh=0.5`). The fit is on each tree's own baseline (`base_q=0.1`), so the
  peak dates should move little, but which tree-seasons qualify can change.
- Any plot or caption quoting the level, for example the captions in
  `figs/20261118_burley`, `20261215_updates` and `20261215b_updates` that say
  the drone probability "sits near 0.2 when nothing happens".

## Reproducing the measurement

```python
import numpy as np, rasterio, torch, torch.nn.functional as F
from rasterio.windows import Window
from PIL import Image
from crown_classification import preprocess          # run from scripts/

src = rasterio.open('/Volumes/Earth03/flower/ava/local/BCI_ava_2023_03_14_orthomosaic.tif')
m = torch.load('../drone_flower_geo_out/epoch_020.pth', weights_only=False,
               map_location='cpu').eval()
a = src.read([1, 2, 3], window=Window(src.width // 2, src.height // 2, 768, 768))
x = preprocess(Image.fromarray(np.moveaxis(a, 0, -1)))
with torch.no_grad():
    lg = F.interpolate(m(x).logits, size=(768, 768), mode='bilinear',
                       align_corners=False)[0]
print('sigmoid', np.median(torch.sigmoid(lg[1]).numpy()),
      'softmax', np.median(torch.softmax(lg, 0)[1].numpy()),
      'corr(l0, l1)', np.corrcoef(lg[0].flatten(), lg[1].flatten())[0, 1])
```

Run it with the `flower` environment's python from `scripts/`. It takes
about a minute on CPU.
