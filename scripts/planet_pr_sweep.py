#!/usr/bin/env python
"""Full precision-recall sweep of the PlanetScope Mask R-CNN on held-out dates.

The curve of plot_temporal_eval.py stops at a recall of 0.48, because the model
drops detections scoring below 0.05 and keeps at most 300 per window. This
script scores the same six fold models on their held-out chips in two ways:

  detections  the same models with no score cutoff and a higher cap on
              detections; each detection is a TP if it matches an unmatched
              event crown at mask IoU >= 0.5, as before
  crowns      every mapped crown of the temporal evaluation
              (temporal_eval_crowns.csv) is given to the box head as its own
              bounding box, so each crown-date gets a score. This measures
              classifying known crowns, not finding them.

`score` handles one fold, so folds can run in parallel; `combine` pools them.
The crowns are those of temporal_eval_crowns.csv in OUTDIR; if a stricter clear-
crown rule has since shortened that table, `combine --scores` pools earlier scores
and keeps only the crowns still in it.

Typical usage:
    for k in 0 1 2 3 4 5; do python scripts/planet_pr_sweep.py score $k --outdir $OUT; done
    python scripts/planet_pr_sweep.py combine --outdir $OUT
"""
import os

os.environ.setdefault('MPLBACKEND', 'Agg')

import json
import sys
import time
from pathlib import Path

import click
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_temporal_cv as etc  # noqa: E402  (re-exports pickled classes)
import plot_spatial_eval as pse  # noqa: E402
import plot_temporal_eval as pte  # noqa: E402
import train_planet_image_maskrcnn as tp  # noqa: E402


@click.group()
def cli():
    pass


out_option = click.option('--outdir', type=click.Path(file_okay=False, path_type=Path),
                          required=True)


def crown_boxes(chip, window, log, crowns):
    """(tag, x0, y0, x1, y1) in window pixels for the flight's crown outlines."""
    import rasterio
    rec = log.loc[chip.replace('.tif', '')]
    day = pd.Series([rec.label]).str.extract(r'(\d{4}_\d{2}_\d{2})')[0].iloc[0]
    with rasterio.open(pte.CHIPS / chip) as src:
        t, h, w = src.transform, src.height, src.width
    r0, _, c0, _ = tp._split_window(h, w, window, pse.WINDOW)
    c = crowns[crowns.date == day]
    b = c.geometry.translate(rec.x_shift_m, rec.y_shift_m).bounds
    return pd.DataFrame({'tag': c.tag.values,
                         'x0': ((b.minx - t.c) / t.a - c0).values,
                         'x1': ((b.maxx - t.c) / t.a - c0).values,
                         'y0': ((b.maxy - t.f) / t.e - r0).values,
                         'y1': ((b.miny - t.f) / t.e - r0).values})


def box_head_scores(model, img, boxes):
    """Event probability of the box head for each given box (window pixels)."""
    import torch
    from torchvision.models.detection.transform import resize_boxes
    images, _ = model.transform([img])
    feats = model.backbone(images.tensors)
    b = resize_boxes(boxes, img.shape[-2:], images.image_sizes[0])
    rh = model.roi_heads
    out = []
    for part in b.split(256):
        x = rh.box_head(rh.box_roi_pool(feats, [part], images.image_sizes))
        out.append(torch.softmax(rh.box_predictor(x)[0], -1)[:, 1])
    return torch.cat(out)


@cli.command()
@click.argument('fold', type=int)
@out_option
@click.option('--cap', default=1000, show_default=True, help='Detections kept per window.')
@click.option('--threads', default=3, show_default=True)
@click.option('--max-windows', default=None, type=int, help='Stop early (timing test).')
def score(fold, outdir, cap, threads, max_windows):
    """Score one fold's held-out chips."""
    import torch
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    dev = torch.device('cpu')
    folds = pd.read_csv(pte.FOLDS)
    model, params, predict = etc.load_fold_model(
        pte.RUNS / f'fold{fold}' / f'epoch_{pte.EPOCH:03d}.pth', dev)
    model.roi_heads.score_thresh = 0.0
    model.roi_heads.detections_per_img = cap
    model.rpn._post_nms_top_n = {k: max(v, cap) for k, v in model.rpn._post_nms_top_n.items()}
    ds = tp.PlanetMaskRCNNDataset(
        str(pte.CHIPS), split=('left', 'right'), size=params['size'],
        min_instance_size=params['min_instance_size'], use_ocm_masks=params['use_ocm_masks'],
        channel_kinds=params.get('channel_kinds', ('red', 'green', 'blue')),
        chip_names=sorted(folds.chip[folds.fold == fold]), stretch=params.get('stretch'))
    log = pd.DataFrame(json.loads((pte.CHIPS / 'coreg_log.json').read_text()))
    log = log[log.coreg_ok].drop_duplicates('scene').set_index('scene')
    crowns = pse.load_dated_crowns()
    keep = pd.read_csv(outdir / 'materials/temporal_eval_crowns.csv',
                       usecols=['chip', 'window', 'tag', 'event', 'score_mean', 'score_max'])
    det, rows, n_gt, capped, t0 = [], [], 0, 0, time.time()
    n = len(ds) if max_windows is None else min(max_windows, len(ds))
    with torch.no_grad():
        for i in range(n):
            img, tgt = ds[i]
            f, window = ds.items[i]
            chip = os.path.basename(ds.img_files[f])
            pred = predict(model, [img], [tgt], dev, score_thresh=0.5, use_ocm_masks=True)[0]
            gt = tgt['masks'].bool()
            n_gt += int(gt.shape[0])
            capped += len(pred['scores']) >= 0.99 * cap
            if len(pred['scores']):
                cls = tp.classify_instances_torch(gt, pred['masks'], pred['scores'],
                                                  iou_thresh=0.5)
                det.append(pd.DataFrame({'chip': chip, 'window': window,
                                         'score': pred['scores'].numpy(),
                                         'tp': [v == 'TP' for v in cls['pred_labels']]}))
            k = keep[(keep.chip == chip) & (keep.window == window)]
            b = crown_boxes(chip, window, log, crowns).drop_duplicates('tag')
            k = k.drop_duplicates('tag').merge(b, on='tag')
            xy = torch.tensor(k[['x0', 'y0', 'x1', 'y1']].values, dtype=torch.float32)
            if len(k):
                k['box_score'] = box_head_scores(model, img, xy.clamp(0, pse.WINDOW)).numpy()
                rows.append(k)
            if i % 5 == 0:
                click.echo(f'fold {fold}: {i + 1}/{n} windows, {time.time() - t0:.0f} s')
    m = outdir / 'materials/pr_sweep'
    m.mkdir(exist_ok=True)
    if max_windows is None:
        pd.concat(det).assign(fold=fold).to_csv(m / f'detections_fold{fold}.csv', index=False)
        pd.concat(rows).assign(fold=fold).to_csv(m / f'crowns_fold{fold}.csv', index=False)
        (m / f'fold{fold}.json').write_text(json.dumps(dict(n_gt=n_gt, windows=n,
                                                            capped=int(capped), cap=cap)))
    click.echo(f'fold {fold}: {n} windows, {n_gt} event crowns, {capped} at the cap, '
               f'{time.time() - t0:.0f} s')


@cli.command()
@out_option
@click.option('--scores', type=click.Path(exists=True, path_type=Path), default=None,
              help='Folder of the fold files from `score`; default OUTDIR/materials/pr_sweep.')
def combine(outdir, scores):
    """Pool the folds and report how far each curve now runs."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    m = outdir / 'materials/pr_sweep'
    m.mkdir(exist_ok=True)
    s = scores or m
    info = [json.loads((s / f'fold{k}.json').read_text()) for k in range(6)]
    det = pd.concat([pd.read_csv(s / f'detections_fold{k}.csv') for k in range(6)])
    cr = pd.concat([pd.read_csv(s / f'crowns_fold{k}.csv') for k in range(6)])
    keys = ['chip', 'window', 'tag']
    cr = cr.merge(pd.read_csv(outdir / 'materials/temporal_eval_crowns.csv', usecols=keys)
                  .drop_duplicates(), on=keys)
    n_gt = sum(i['n_gt'] for i in info)
    prec, rec, ap = pte.det_pr(det.score.values, det.tp.values, n_gt)
    old = det[det.score >= 0.05]
    p5, r5 = pse.operating_point(det.score, prec, rec, 0.05)
    out = dict(n_gt=n_gt, windows=sum(i['windows'] for i in info),
               windows_at_cap=sum(i['capped'] for i in info), n_detections=len(det),
               detection_ap=ap, max_recall=float(rec[-1]), precision_at_max_recall=float(prec[-1]),
               n_ge_005=len(old), precision_005=p5, recall_005=r5,
               n_crowns=len(cr), n_events=int(cr.event.sum()),
               crown_ap_box=average_precision_score(cr.event, cr.box_score),
               crown_auroc_box=roc_auc_score(cr.event, cr.box_score),
               crown_ap_before=average_precision_score(cr.event, cr.score_mean),
               crown_auroc_before=roc_auc_score(cr.event, cr.score_mean))
    (m / 'pr_sweep.json').write_text(json.dumps(out, indent=1))
    det.to_csv(m / 'detections.csv.gz', index=False)
    cr.to_csv(m / 'crowns.csv.gz', index=False)
    click.echo(json.dumps(out, indent=1))
    plot(outdir, det, prec, rec, ap, cr, n_gt)


def plot(outdir, det, prec, rec, ap, cr, n_gt):
    """Both curves in the style of the drone classifier's (plot_drone_classifier_eval.py)."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score, precision_recall_curve
    blue, orange = '#4C72B0', '#DD8452'
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.0), sharex=True, sharey=True)
    ax = axes[0]
    ax.plot(rec, prec, color=blue, lw=2)
    for cut, face in ((0.5, blue), (0.05, 'white')):
        p, r = pse.operating_point(det.score, prec, rec, cut)
        ax.plot(r, p, 'o', mfc=face, mec='k', ms=7, zorder=5)
    ax.set_title('finding crowns (detections)', fontsize=10)
    ax.text(0.96, 0.95, f'AP {ap:.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=9)
    ax = axes[1]
    p, r, t = precision_recall_curve(cr.event, cr.box_score)
    ax.plot(r, p, color=orange, lw=2)
    i = np.searchsorted(t, 0.5)
    ax.plot(r[i], p[i], 'o', mfc=orange, mec='k', ms=7, zorder=5)
    ax.axhline(cr.event.mean(), color=orange, ls=':', lw=1)
    ax.set_title('classifying mapped crowns', fontsize=10)
    ax.text(0.96, 0.95, f'AP {average_precision_score(cr.event, cr.box_score):.2f}',
            transform=ax.transAxes, ha='right', va='top', fontsize=9)
    click.echo(f'crowns at 0.5: precision {p[i]:.3f}, recall {r[i]:.3f}; '
               f'event rate {cr.event.mean():.3f}')
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='recall')
        ax.grid(alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('precision')
    h = [plt.Line2D([], [], marker='o', ls='', mfc='0.4', mec='k', ms=7, label='score 0.5'),
         plt.Line2D([], [], marker='o', ls='', mfc='white', mec='k', ms=7,
                    label='score 0.05 (cutoff in use)'),
         plt.Line2D([], [], color='0.4', ls=':', lw=1, label='event rate (chance)')]
    fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(outdir / f'planet_pr_sweep.{ext}', dpi=300)


if __name__ == '__main__':
    cli()
