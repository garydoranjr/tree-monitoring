#!/usr/bin/env python
"""Flowering and leafless episodes of single crowns from a hidden Markov model
over the weekly drone classifier probabilities, compared with the threshold
rule of drone_event_durations.py.

Each crown is in one of two hidden states on each day, in the event or not.
As in Taylor & Browning 2022 (doi:10.3390/rs14020286) the classifier's output
is the observation and a transition matrix carries the state between images.
They set the transition matrix by hand and used the class probabilities as the
observation model; here both are fitted to hand labels:

  transitions  A two-state continuous-time Markov chain, so the transition
               matrix between two flights follows from the days between them
               and uneven flight dates need no special handling. Start and end
               rates (per day) are fitted to the sequence of hand labels of
               each crown (cut at gaps of more than --max-label-gap days),
               allowing a label to miss the event or to be wrong: a crown
               labeled flowering is labeled flowering again a week later only
               one time in five, and labels taken as exact would give
               displays of two days. Each species
               has its own two rates, shrunk toward the pooled rates with a
               normal prior on the log rate (SD --shrink), so a species
               without labels gets the pooled rates. The start rate can also
               vary with the day of year (two harmonics shared by all species).
  emissions    log[f(p | event) / f(p | no event)] = a + b logit(p), one line
               for all species. a and b minimize the log loss of the smoothed
               state probability at labeled flights of the training crowns,
               fitted through the chain. Errors of the classifier repeat from
               flight to flight, and a line fitted flight by flight would
               count each repeat as new evidence.

Labels are never an input when a crown is decoded. Hand labels that trained
the classifier are left out of fitting and scoring. Everything is fitted in
--folds folds by crown: a labeled crown is always decoded with parameters
fitted without it, also in the episode tables. Crowns without labels use the
fit to all labels.

Result on the classifications of 2026-12 (figs/20261228_hmm_episodes): the
model does not beat the 0.5 threshold on the labels. See run.log there. Two
plain rules are scored next to it: min2 (runs of one flight dropped) and
trim1 (one flight cut from each end of runs of three or more).

One command does all of it (repeat --nc4 for each classification table):

  python scripts/hmm_event_episodes.py --outdir OUT
  python scripts/hmm_event_episodes.py --nc4 NEW.nc4 --nc4 NEW_mavic.nc4 \\
      --labels NEW.csv --train-gpkg NEW.gpkg --outdir OUT

Outputs in --outdir, for each event type (flower, decid):

  episodes_<kind>_<decoder>.csv       same columns as drone_event_durations.py
                                      episodes, plus raw_max_p, raw_mean_p,
                                      labels_inside and confirmed
  crown_seasons_<kind>_<decoder>.csv  days in event per crown and season
  hmm_classifications.nc4             the smoothed probabilities in the format
                                      of the classification tables; give it to
                                      held_out_year_observability.py --nc4
  decoders_<kind>.csv, species_<kind>.csv, durations_<kind>.csv,
  variants_<kind>.csv, parameters_<kind>.json, and the figures
"""
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings('ignore')
import drone_event_durations as de  # noqa: E402
import drone_planet_phenology as dp  # noqa: E402
import make_crown_timeseries_html as mk  # noqa: E402
from trap_species import trap_latin  # noqa: E402

KINDS = ('flower', 'decid')
DECODERS = ('threshold', 'bridge1', 'min2', 'trim1', 'posterior', 'viterbi', 'matched')
DEC_NAME = {'threshold': 'Threshold 0.5', 'bridge1': 'Threshold 0.5, bridge 1',
            'min2': 'Threshold 0.5, runs of 2+ flights', 'trim1': 'Threshold 0.5, ends trimmed',
            'posterior': 'HMM, posterior > 0.5', 'viterbi': 'HMM, Viterbi',
            'matched': 'HMM, cutoff for the recall of the threshold rule'}
# rates by species, start rate by season, labels taken as exact
VARIANTS = {'pooled': (False, False, False), 'species': (True, False, False),
            'season': (False, True, False), 'species+season': (True, True, False),
            'species+season, exact labels': (True, True, True)}
DURATION_SPECIES = {
    'flower': ('Dipteryx oleifera', 'Jacaranda copaia', 'Zanthoxylum ekmanii'),
    'decid': ('Luehea seemannii', 'Ceiba pentandra', 'Cordia alliodora',
              'Dipteryx oleifera', 'Hura crepitans', 'Zanthoxylum ekmanii',
              'Tabebuia rosea', 'Cavanillesia platanifolia')}
EPS = 1e-9
torch.set_num_threads(1)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def logit6(p):
    p = np.asarray(p, float)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def harmonics(doy):
    a = 2 * np.pi * np.asarray(doy, float) / 365.25
    return np.stack([np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)], -1)


# -------------------------------------------------------------- transitions

class Chain:
    """Start and end rates per day of a two-state continuous-time chain, and
    the chance of a positive hand label in each state."""

    def __init__(self, species, by_species, by_season, shrink, exact):
        self.index = {s: i for i, s in enumerate(species)}
        self.by_species, self.by_season = by_species, by_season
        self.shrink, self.exact = shrink, exact
        self.base = np.array([np.log(1 / 200), np.log(1 / 30)])
        self.season = np.zeros(4)
        self.dev = np.zeros((len(species), 2))
        self.false, self.hit = (1e-6, 1 - 1e-6) if exact else (.01, .6)

    def fit(self, lab, max_gap):
        """First one pair of rates for all species with the label error rates,
        then the species and season terms with the error rates held: with few
        positive labels per species the two are confounded (a display with
        labels missing from it looks like several one-day displays)."""
        by_species, by_season, exact = self.by_species, self.by_season, self.exact
        self.by_species = self.by_season = False
        self.season, self.dev = np.zeros(4), np.zeros_like(self.dev)
        self._fit(lab, max_gap)
        if by_species or by_season:
            self.by_species, self.by_season, self.exact = by_species, by_season, True
            self._fit(lab, max_gap)
        self.by_species, self.by_season, self.exact = by_species, by_season, exact
        return self

    def _fit(self, lab, max_gap):
        """lab: tag, date, species, y, sorted by tag and date. Likelihood of
        the label sequences by the forward recursion."""
        # crowns with most labels first, so that step i needs only the first
        # live[i] columns
        lab = lab.assign(n=lab.groupby('tag')['y'].transform('size')).sort_values(
            ['n', 'tag', 'date'], ascending=[False, True, True])
        k = lab.groupby('tag', sort=False).cumcount().values
        row = pd.factorize(lab['tag'])[0]
        K, N = k.max() + 1, row.max() + 1

        def pad(v, fill=0.):
            m = np.full((K, N) + np.shape(v)[1:], fill)
            m[k, row] = v
            return m
        t = pad(lab['date'].values.astype('M8[D]').astype(float), np.nan)
        dt = np.diff(t, axis=0, prepend=np.nan)
        # a long gap restarts the sequence from the stationary share
        new = ~(dt <= max_gap)
        dt = np.where(new, 0, dt)
        doy = pad(lab['date'].dt.dayofyear.values.astype(float)) - dt / 2
        T = lambda x: torch.tensor(x, dtype=torch.float64)
        live = np.isfinite(t).sum(1)
        y, h = T(pad(lab['y'].values.astype(float))), T(harmonics(doy))
        dt, new = T(dt), torch.tensor(new)
        sp = torch.tensor(lab.groupby('tag', sort=False)['species'].first().map(self.index).values)
        n = len(self.index)

        def loss(x):
            base, season, dev = x[:2], x[2:6], x[8:].reshape(n, 2)
            on = torch.exp(base[0] + dev[sp, 0] + h @ season)
            off = torch.exp(base[1] + dev[sp, 1])
            pi, e = on / (on + off), torch.exp(-(on + off) * dt)
            q0, q1 = torch.sigmoid(x[6]), torch.sigmoid(x[7])
            l0, l1 = torch.where(y > 0, q0, 1 - q0), torch.where(y > 0, q1, 1 - q1)
            f, ll = torch.zeros(N, dtype=torch.float64), []
            for i, m in enumerate(live):
                p = pi[i, :m]
                pred = torch.where(new[i, :m], p, p + (f[:m] - p) * e[i, :m])
                num = pred * l1[i, :m]
                tot = num + (1 - pred) * l0[i, :m]
                ll.append(torch.log(tot).sum())
                f = num / tot
            ll = torch.stack(ll).sum()
            pen = (dev ** 2).sum() / (2 * self.shrink ** 2) + (season ** 2).sum() / (2 * 2 ** 2)
            return -ll + pen

        def fun(x):
            xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
            v = loss(xt)
            v.backward()
            g = xt.grad.numpy().copy()
            for off, part in ((not self.by_season, slice(2, 6)), (self.exact, slice(6, 8)),
                              (not self.by_species, slice(8, None))):
                if off:
                    g[part] = 0
            return v.item(), g
        x0 = np.concatenate([self.base, self.season, logit6([self.false, self.hit]), self.dev.ravel()])
        # rates between 1 per 100 years and 1 per day; a state must be held for
        # more than a day to mean anything on weekly flights
        lim = [(np.log(1 / 36500), 0), (np.log(1 / 730), 0)] + [(-5, 5)] * 4 + [(-15, -1), (-1, 15)] + \
            [(-5, 5)] * (2 * n)
        r = optimize.minimize(fun, x0, jac=True, method='L-BFGS-B', bounds=lim, options={'maxiter': 300, 'ftol': 1e-8})
        x = r.x
        self.evaluations = r.nfev
        self.base, self.season, self.dev = x[:2], x[2:6], x[8:].reshape(n, 2)
        self.false, self.hit = expit(x[6:8])

    def label_prob(self, post):
        """Chance of a positive hand label given the chance of the state."""
        return self.false + (self.hit - self.false) * post

    def rates(self, species, dates):
        """Start and end rate, each (dates, crowns)."""
        sp = np.array([self.index.get(s, -1) for s in species])
        dev = np.where(sp[:, None] >= 0, self.dev[sp], 0)
        h = harmonics(pd.DatetimeIndex(dates).dayofyear) @ self.season
        on = np.exp(self.base[0] + h[:, None] + dev[None, :, 0])
        return on, np.broadcast_to(np.exp(self.base[1] + dev[None, :, 1]), on.shape)


# ----------------------------------------------------------------- decoding

def step_probs(chain, species, dates):
    """Stationary chance of the event on each flight (dates, crowns), and the
    chance of the event at the next flight from each state."""
    dates = pd.DatetimeIndex(dates)
    on, off = chain.rates(species, dates)
    prior = on / (on + off)
    mid = dates[:-1] + (dates[1:] - dates[:-1]) / 2
    on, off = chain.rates(species, mid)
    dt = np.diff(dates.values).astype('m8[D]').astype(float)[:, None]
    pi, e = on / (on + off), np.exp(-(on + off) * dt)
    return prior, pi * (1 - e), pi + (1 - pi) * e


def smooth(llr, prior, p01, p11):
    """Smoothed chance of the event; llr is (dates, crowns), 0 where missing."""
    T, N = llr.shape
    like = np.exp(np.clip(llr, -30, 30))
    f = np.empty((T, N))
    pred = prior[0]
    for t in range(T):
        if t:
            pred = f[t - 1] * p11[t - 1] + (1 - f[t - 1]) * p01[t - 1]
        num = pred * like[t]
        f[t] = num / (num + 1 - pred)
    post = f.copy()
    b = np.ones(N)                      # beta(event) / beta(no event)
    for t in range(T - 2, -1, -1):
        w = like[t + 1] * b
        b = (p11[t] * w + 1 - p11[t]) / (p01[t] * w + 1 - p01[t])
        post[t] = f[t] * b / (f[t] * b + 1 - f[t])
    return post


def viterbi(llr, prior, p01, p11):
    T, N = llr.shape
    L = lambda x: np.log(np.maximum(x, 1e-300))
    v0, v1 = L(1 - prior[0]), L(prior[0]) + llr[0]
    back = np.zeros((T, 2, N), bool)
    for t in range(1, T):
        a0, a1 = v0 + L(1 - p01[t - 1]), v1 + L(1 - p11[t - 1])
        b0, b1 = v0 + L(p01[t - 1]), v1 + L(p11[t - 1])
        back[t, 0], back[t, 1] = a1 > a0, b1 > b0
        v0, v1 = np.maximum(a0, a1), np.maximum(b0, b1) + llr[t]
    s = np.zeros((T, N), bool)
    s[-1] = v1 > v0
    for t in range(T - 1, 0, -1):
        s[t - 1] = np.where(s[t], back[t, 1], back[t, 0])
    return s


def edit_runs(P, rule):
    """Threshold calls with short runs dropped ('min2') or with one flight cut
    from each end of runs of three or more ('trim1')."""
    M = P.copy()
    for j in range(P.shape[1]):
        i = np.nonzero(np.isfinite(P[:, j]))[0]
        e = np.diff(np.concatenate([[0], (P[i, j] > .5).astype(int), [0]]))
        for a, b in zip(np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]):
            if rule == 'min2' and b - a == 1:
                M[i[a], j] = 0
            elif rule == 'trim1' and b - a >= 3:
                M[i[[a, b - 1]], j] = 0
    return M


def neighbors(X, lab, fold, reach):
    """Cross-validated logistic regression of the label on logit(p) of the
    flight and of `reach` flights on each side: what a model free of the
    Markov assumption gains from the neighboring flights."""
    F = pd.DataFrame(X).ffill().bfill().values
    pad = np.pad(F, ((reach, reach), (0, 0)), mode='edge')
    Z = np.stack([pad[lab['it'].values + k, lab['ic'].values] for k in range(2 * reach + 1)], 1)
    out, y = np.empty(len(lab)), lab['y'].values
    for k in np.unique(fold):
        out[fold == k] = LogisticRegression(C=10).fit(Z[fold != k], y[fold != k]).predict_proba(Z[fold == k])[:, 1]
    return out


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.mean(np.where(y, np.log(p), np.log(1 - p)))


class Model:
    """Chain and emission line, fitted to labels `lab` (tag, date, species, y,
    it, ic: row and column in the probability matrix)."""

    def __init__(self, species_list, variant, shrink, max_label_gap):
        by_species, by_season, exact = VARIANTS[variant]
        self.chain = Chain(species_list, by_species, by_season, shrink, exact)
        self.max_label_gap = max_label_gap

    def fit(self, X, species, dates, lab, start=None):
        if start is not None:           # begin from another fit, to save time
            c, o = self.chain, start.chain
            c.base, c.season, c.dev, c.false, c.hit = o.base, o.season, o.dev, o.false, o.hit
        self.chain.fit(lab, self.max_label_gap)
        cols = np.unique(lab['ic'].values)
        pos = np.searchsorted(cols, lab['ic'].values)
        steps = step_probs(self.chain, species[cols], dates)
        x, it, y = X[:, cols], lab['it'].values, lab['y'].values

        def loss(ab, chain=True):
            llr = np.nan_to_num(ab[0] + ab[1] * x)
            if chain:
                p = smooth(llr, *steps)
            else:
                p = expit(logit(steps[0]) + llr)
            return log_loss(y, self.chain.label_prob(p[it, pos]))
        o = dict(method='Nelder-Mead', options=dict(xatol=.01, fatol=1e-6, maxiter=300))
        self.flat = optimize.minimize(loss, [1.0, 1.5], args=(False,), **o).x
        self.ab = optimize.minimize(loss, self.flat * .7, **o).x
        return self

    def decode(self, X, species, dates):
        steps = step_probs(self.chain, species, dates)
        miss = ~np.isfinite(X)
        out = {}
        llr = np.nan_to_num(self.ab[0] + self.ab[1] * X)
        out['posterior'] = smooth(llr, *steps)
        out['viterbi'] = viterbi(llr, *steps).astype(float)
        out['flat'] = expit(logit(steps[0]) + np.nan_to_num(self.flat[0] + self.flat[1] * X))
        for v in out.values():
            v[miss] = np.nan
        for k in ('posterior', 'flat'):
            out[f'{k}_label'] = self.chain.label_prob(out[k])
        return out

    def describe(self, species):
        c = self.chain
        on, off = np.exp(c.base)
        d = dict(label_yes_in_event=c.hit, label_yes_outside=c.false,
                 start_per_year=on * 365.25, mean_days_in_event=1 / off,
                 season_harmonics=c.season.tolist(), emission=self.ab.tolist(),
                 emission_flight_by_flight=self.flat.tolist(), species={})
        for s in species:
            if s in c.index:
                u = c.dev[c.index[s]]
                d['species'][s] = dict(start_per_year=on * np.exp(u[0]) * 365.25,
                                       mean_days_in_event=1 / (off * np.exp(u[1])))
        return d


def cross_decode(P, species, dates, lab, fold, variant, shrink, max_label_gap):
    """Decode every crown; labeled crowns with the fit that leaves them out."""
    X = logit(P)
    names = sorted(set(species))
    full = Model(names, variant, shrink, max_label_gap).fit(X, species, dates, lab)
    out = full.decode(X, species, dates)
    ab = []
    for k in np.unique(fold):
        m = Model(names, variant, shrink, max_label_gap).fit(X, species, dates, lab[fold != k], full)
        ab.append(m.ab)
        cols = np.unique(lab['ic'].values[fold == k])
        for name, v in m.decode(X[:, cols], species[cols], dates).items():
            out[name][:, cols] = v
    return out, full, np.array(ab)


# ------------------------------------------------------------------ scoring

def add_confirmed(ep, lab):
    """Hand labels between the first and last positive flight, and whether any
    of them is positive (as in drone_event_durations.py check)."""
    by = {t: (g['date'].values, g['y'].values) for t, g in lab.groupby('tag')}
    n, c = [], []
    for r in ep.itertuples():
        dts, y = by.get(r.tag, (np.array([], 'M8[ns]'), np.array([], bool)))
        inside = (dts >= r.first.to_datetime64()) & (dts <= r.last.to_datetime64())
        n.append(int(inside.sum()))
        c.append(float(y[inside].any()) if inside.any() else np.nan)
    ep['labels_inside'], ep['confirmed'] = n, c
    return ep


def episode_scores(ep):
    e = ep[ep['labels_inside'] > 0]
    n = e['span_flights']
    r = dict(episodes=len(ep), closed=int((~ep['open']).sum()),
             single_flight_share=(ep.loc[~ep['open'], 'span_flights'] == 1).mean(),
             episodes_with_label=len(e), confirmed=e['confirmed'].mean())
    for name, m in (('1', n == 1), ('2_3', (n >= 2) & (n <= 3)), ('4plus', n >= 4)):
        r[f'n_{name}'], r[f'confirmed_{name}'] = int(m.sum()), e.loc[m, 'confirmed'].mean()
    return r


def prf(call, y):
    tp = (call & y).sum()
    p, r = tp / max(call.sum(), 1), tp / max(y.sum(), 1)
    return p, r, 2 * p * r / max(p + r, EPS)


def boot_prf(calls, y, tags, draws, seed=0):
    """Bootstrap over crowns: {decoder: (draws, 3)} on the same resamples."""
    codes, u = pd.factorize(tags)
    counts = {k: np.stack([np.bincount(codes, w, len(u)) for w in
                           ((c & y).astype(float), c.astype(float), y.astype(float))], 1)
              for k, c in calls.items()}
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=draws)
    out = {}
    for k, c in counts.items():
        tp, ca, tr = (W @ c).T
        p, r = tp / np.maximum(ca, 1), tp / np.maximum(tr, 1)
        out[k] = np.stack([p, r, 2 * p * r / np.maximum(p + r, EPS)], 1)
    return out


def matched_precision(score, y, recall):
    """Precision at the highest cutoff that reaches the recall."""
    o = np.argsort(-score, kind='stable')
    tp = np.cumsum(y[o])
    i = min(np.searchsorted(tp, recall * y.sum() - 1e-9), len(o) - 1)
    return tp[i] / (i + 1), score[o][i]


def label_spans(d, lab, states, kind):
    """Crown-seasons with at least two labeled positive flights: span of the
    labels and, for each decoder, of the calls on the same labeled flights
    (<decoder>_span) and on all flights (<decoder>_span_all)."""
    lab = lab.assign(season=de.season_year(lab['date'], kind))
    rows = []
    for (tag, season), g in lab.groupby(['tag', 'season']):
        if g['y'].sum() < 2:
            continue
        yd = g.loc[g['y'], 'date']
        r = dict(tag=tag, season=season, species=g['species'].iloc[0], labels=len(g),
                 label_first=yd.min(), label_last=yd.max(),
                 label_span=(yd.max() - yd.min()).days)
        for k, s in states.items():
            c = s.loc[tag]
            c = c[c.values & (de.season_year(c.index, kind) == season)].index
            # only the run(s) that overlap the labeled display, within 60 days
            c = c[(c >= yd.min() - pd.Timedelta(days=60)) & (c <= yd.max() + pd.Timedelta(days=60))]
            r[f'{k}_span_all'] = (c.max() - c.min()).days if len(c) else np.nan
            c = c[c.isin(g['date'])]
            hit = len(c) and c.min() <= yd.max() and c.max() >= yd.min()
            r[f'{k}_span'] = (c.max() - c.min()).days if hit else np.nan
            r[f'{k}_early'] = (yd.min() - c.min()).days if hit else np.nan
            r[f'{k}_late'] = (c.max() - yd.max()).days if hit else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def own_season(ep):
    """Season labels that split the year half a year away from the species'
    mean date, so that a display is not cut in two. The July 1 cut of
    drone_event_durations.season_year goes through the leafless period of
    Cordia alliodora (May to August)."""
    out = pd.Series(0, ep.index)
    for _, g in ep.groupby('species'):
        a = np.repeat(g['doy'].values, g['span_flights'].values) * 2 * np.pi / 365.25
        mean = np.arctan2(np.sin(a).mean(), np.cos(a).mean()) % (2 * np.pi) * 365.25 / (2 * np.pi)
        out[g.index] = (g['mid_date'] - pd.Timedelta(days=mean - 182.6)).dt.year
    return out


def own_crown_seasons(ep):
    g = ep.assign(season=own_season(ep)).groupby(['species', 'tag', 'season'])
    c = g.agg(episodes=('lo', 'size'), flights=('flights', 'sum'), any_open=('open', 'any')).reset_index()
    return c[~c['any_open']].assign(trap=lambda t: 7 * t['flights'])


def durations(eps, lab, spans, kind, leaf_events):
    """Days in event per crown and season for each decoder, and the leaf-cover
    series of 2014-2015 for leaf loss."""
    ref = None
    if kind == 'decid':
        ref = pd.read_csv(leaf_events)
        ref['species'] = ref['species'].map(trap_latin())
    rows, shared, shared_own, seasons = [], {}, {}, {}
    for k, ep in eps.items():
        e = ep.copy()
        e['species'] = e['species'].replace(de.SYNONYMS)
        # days in event counts filled flights too: a bridged or smoothed-over
        # flight is a day the rule puts in the event
        e['flights'] = e['span_flights']
        cs = de.crown_seasons(e, kind)
        cs = cs[~cs['any_open']]
        seasons[k] = cs
        own = own_crown_seasons(e)
        g = own.groupby('species')
        own_days, own_eps = g['trap'].median(), g['episodes'].mean()
        for sp, c in cs.groupby('species'):
            rows.append(dict(decoder=k, species=sp, crowns=c['tag'].nunique(), crown_seasons=len(c),
                             days=c['trap'].median(), q25=c['trap'].quantile(.25),
                             q75=c['trap'].quantile(.75), span=c['span'].median(),
                             episodes_per_season=c['episodes'].mean(),
                             single_flight=(c['flights'] == 1).mean(), days_own_season=own_days.get(sp),
                             episodes_own_season=own_eps.get(sp)))
        if ref is not None:
            j = cs.groupby('tag')['trap'].median().rename('drone').to_frame().join(
                ref.set_index('tag')['event_length'].rename('leafcover'), how='inner')
            shared[k] = j
            shared_own[k] = own.groupby('tag')['trap'].median().rename('drone').to_frame().join(
                ref.set_index('tag')['event_length'].rename('leafcover'), how='inner')
    t = pd.DataFrame(rows)
    if ref is not None:
        g = ref.groupby('species')['event_length']
        t = t.merge(pd.DataFrame(dict(leafcover=g.median(), leafcover_crowns=g.size())),
                    left_on='species', right_index=True, how='left')
    if len(spans):
        s = spans.assign(species=spans['species'].replace(de.SYNONYMS))
        for k in eps:
            ok = s[s[f'{k}_span'].notna()]
            g = ok.groupby('species')
            m = pd.DataFrame(dict(label_seasons=g.size(), label_span=g['label_span'].median(),
                                  call_span=g[f'{k}_span'].median(),
                                  call_span_all=g[f'{k}_span_all'].median(), early=g[f'{k}_early'].median(),
                                  late=g[f'{k}_late'].median()))
            for c in m:
                t.loc[t['decoder'] == k, c] = t.loc[t['decoder'] == k, 'species'].map(m[c])
    return t, shared, shared_own, seasons


def split_check(P, lab, tags, species, dates, states, seasons, leaf_events):
    """Why is the drone's leafless time short? For the crowns of a species:
    share of labeled leafless flights called, where the missed ones lie, and
    how many days filling every gap inside a season would add."""
    ref = pd.read_csv(leaf_events)
    ref['species'] = ref['species'].map(trap_latin())
    names = pd.Series(species, tags).replace(de.SYNONYMS)
    raw = pd.Series(P[lab['it'].values, lab['ic'].values], lab.index)
    rows = []
    for sp in DURATION_SPECIES['decid']:
        g = lab[lab['tag'].map(names) == sp]
        y = g[g['y']]
        cs = seasons['threshold']
        cs = cs[cs['species'] == sp]
        call = states['threshold']
        inside = []
        for r in y.itertuples():
            c = call.loc[r.tag]
            c = c[c.values].index
            near = c[abs((c - r.date).days) <= 90]
            inside.append(len(near) > 0 and near.min() <= r.date <= near.max())
        miss = (raw[y.index] <= .5).values
        inside = np.array(inside, bool)
        rows.append(dict(
            species=sp, leafcover=ref.loc[ref.species == sp, 'event_length'].median(),
            days=cs['trap'].median(), span=cs['span'].median() + 7,
            split_seasons=(cs['episodes'] > 1).mean(),
            labels_leafless=len(y), label_crowns=y['tag'].nunique(), called=1 - miss.mean() if len(y) else np.nan,
            missed_inside_run=(miss & inside).mean() if len(y) else np.nan,
            missed_outside_run=(miss & ~inside).mean() if len(y) else np.nan,
            missed_median_p=raw[y.index][miss].median(),
            leaf_when_called=g.loc[raw[g.index] > .5, 'leaf'].median()))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures

def caption(outdir, name, text):
    (outdir / f'{name}_caption.md').write_text(
        f'# {name}\n\nMade by `scripts/hmm_event_episodes.py`.\n\n## Caption\n\n{text}\n')


def plot_series(P, post, lab, tags, species, dates, kind, picks, outdir, name, months=None):
    """Raw probability, HMM posterior and hand labels of single crowns."""
    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 1.35 * len(picks) + .6), sharex=True,
                             squeeze=False)
    col = {t: i for i, t in enumerate(tags)}
    for ax, tag in zip(axes[:, 0], picks):
        i = col[tag]
        ax.plot(dates, P[:, i], '.-', color='#8a8a8a', lw=1, ms=4, label='classifier probability')
        ax.plot(dates, post[:, i], color=de.COLOR[kind], lw=1.6, label='HMM probability')
        ax.axhline(.5, color=dp.INK, lw=.6, ls=':')
        g = lab[lab['tag'] == tag]
        for v, m, lb in ((True, 'v', f'labeled {de.NAME[kind]}'), (False, '|', f'labeled not {de.NAME[kind]}')):
            s = g[g['y'] == v]
            ax.plot(s['date'], np.full(len(s), 1.08), m, color=de.COLOR[kind] if v else '#999999',
                    ms=5, ls='', label=lb)
        ax.set_ylim(0, 1.17)
        ax.set_yticks([0, .5, 1])
        dp.style(ax)
        ax.set_title(f'$\\it{{{species[i].replace(" ", chr(92) + " ")}}}$, crown {tag}', fontsize=9,
                     loc='left', pad=2)
    axes[0, 0].set_xlim(*(months or (dates[0], dates[-1])))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, fontsize=9, frameon=False, loc='lower center',
               bbox_to_anchor=(.5, 1.0))
    fig.supylabel(f'Probability {de.NAME[kind]}', fontsize=10)
    fig.tight_layout()
    dp.save(fig, outdir, name)


def plot_pr(res, outdir):
    """Precision and recall of each rule, and of every cutoff."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    mark = {'matched': 'P', 'min2': 'v', 'trim1': 'X', 'threshold': 'o', 'bridge1': 's', 'posterior': 'D', 'viterbi': '^'}
    for ax, kind in zip(axes, KINDS):
        r = res[kind]
        for score, c, lb in (('raw', '#8a8a8a', 'classifier probability, all cutoffs'),
                             ('flat', '#2a78d6', 'calibrated, no memory between flights, all cutoffs'),
                             ('posterior', de.COLOR[kind], 'HMM probability, all cutoffs')):
            y = r['y'][np.argsort(-r['scores'][score], kind='stable')]
            tp, n = np.cumsum(y), np.arange(1, len(y) + 1)
            keep = tp >= 5
            ax.plot(tp[keep] / y.sum(), tp[keep] / n[keep], color=c, lw=1.6, label=lb)
        for k in DECODERS:
            t = r['table'].loc[k]
            ax.plot(t['recall'], t['precision'], mark[k], ms=8, mec='white',
                    color='#8a8a8a' if k in ('threshold', 'bridge1', 'min2', 'trim1') else dp.INK, label=DEC_NAME[k])
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Recall', ylabel='Precision')
        ax.set_title({'flower': 'Flowering', 'decid': 'Leafless'}[kind], loc='left', fontsize=11)
        dp.style(ax)
    h, l = axes[0].get_legend_handles_labels()
    h2, _ = axes[1].get_legend_handles_labels()
    h[2] = (h[2], h2[2])
    from matplotlib.legend_handler import HandlerTuple
    fig.legend(h, l, ncol=3, fontsize=8.5, frameon=False, loc='upper center', bbox_to_anchor=(.5, 0.02),
               handler_map={tuple: HandlerTuple(ndivide=None)})
    fig.tight_layout()
    dp.save(fig, outdir, 'hmm_precision_recall')


# --------------------------------------------------------------------- main

@click.command()
@click.option('--nc4', 'nc4s', multiple=True, default=dp.NC4S, show_default=True,
              help='Drone classification tables; repeat for each.')
@click.option('--labels', default=mk.LABELS, show_default=True, help='Hand labels (CSV).')
@click.option('--paulino', default=mk.PAULINO, show_default=True,
              help='Second hand-label file (GeoPackage), or "" for none.')
@click.option('--dated-crowns', default=mk.DATED_CROWNS, show_default=True,
              help='Dated crown map that ties label ids to crown tags.')
@click.option('--train-gpkg', default=mk.TRAIN_GPKG, show_default=True,
              help='Labels that trained the drone classifier; left out here.')
@click.option('--leaf-events', default=str(de.LEAF_EVENTS), show_default=True)
@click.option('--kind', 'kinds', multiple=True, type=click.Choice(KINDS), default=KINDS, show_default=True)
@click.option('--species', multiple=True, help='Only these species (default: all).')
@click.option('--start', default=str(de.WEEKLY_START.date()), show_default=True)
@click.option('--variant', type=click.Choice(['best', *VARIANTS]), default='best', show_default=True,
              help='Transition model; "best" takes the lowest cross-validated log loss among those '
                   'that allow for label errors.')
@click.option('--shrink', default=1.0, show_default=True, help='Prior SD of species log rates.')
@click.option('--max-label-gap', default=45, show_default=True)
@click.option('--leafless-below', default=50.0, show_default=True)
@click.option('--mask-train', is_flag=True,
              help='Hide the classifier probabilities on flights whose label trained the classifier.')
@click.option('--max-gap', default=14, show_default=True, help='As in drone_event_durations.py.')
@click.option('--folds', default=5, show_default=True)
@click.option('--draws', default=2000, show_default=True)
@click.option('--seed', default=0, show_default=True)
@click.option('--outdir', type=click.Path(path_type=Path), required=True)
def main(nc4s, labels, paulino, dated_crowns, train_gpkg, leaf_events, kinds, species, start, variant,
         shrink, max_label_gap, leafless_below, mask_train, max_gap, folds, draws, seed, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    d = dp.load_drone_crowns(nc4s)
    d = d[d['date'] >= pd.Timestamp(start)]
    if species:
        d = d[d['species'].isin(species)]
    lab_all = mk.load_manual_labels(labels, paulino or None, dated_crowns, train_gpkg)
    lab_all['date'] = pd.to_datetime(lab_all['date'])
    lab_all = lab_all.merge(d[['tag', 'date', 'species']], on=['tag', 'date'])
    trained = lab_all[lab_all['train'] == 1]
    held = lab_all[lab_all['train'] == 0].sort_values(['tag', 'date']).reset_index(drop=True)
    print(f'{d.date.nunique()} flights, {d.tag.nunique()} crowns; {len(held)} labeled crown-flights not used '
          f'for training on {held.tag.nunique()} crowns; {len(trained)} used for training left out')
    out_ds, res = {}, {}
    for kind in kinds:
        print(f'\n================ {de.NAME[kind]}')
        prob = d.pivot(index='date', columns='tag', values=de.PCOL[kind])
        dates, tags = pd.DatetimeIndex(prob.index), prob.columns.values
        sp = d.drop_duplicates('tag').set_index('tag')['species'].reindex(tags).values.astype(str)
        P = prob.values.astype(float)
        it = lambda x: dates.get_indexer(x['date'])
        ic = lambda x: pd.Index(tags).get_indexer(x['tag'])
        P_in = P.copy()
        if mask_train:
            P_in[it(trained), ic(trained)] = np.nan
        lab = held.assign(it=it(held), ic=ic(held),
                          y=(held['fl'] == 2) if kind == 'flower' else (held['leaf'] < leafless_below))
        pos_tag = lab.groupby('tag')['y'].transform('any')
        fold = np.zeros(len(lab), int)
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        for k, (_, te) in enumerate(cv.split(lab, pos_tag, lab['tag'])):
            fold[te] = k
        y = lab['y'].values
        at = lambda M: M[lab['it'].values, lab['ic'].values]
        raw = at(P)

        # transition variants, by cross-validated log loss
        rows, runs = [], {}
        for v in (VARIANTS if variant == 'best' else [variant]):
            runs[v] = cross_decode(P_in, sp, dates, lab, fold, v, shrink, max_label_gap)
            for score in ('flat', 'posterior'):
                s = np.nan_to_num(at(runs[v][0][score]))
                sl = np.nan_to_num(at(runs[v][0][f'{score}_label']))
                rows.append(dict(transitions=v, memory=score == 'posterior', log_loss=log_loss(y, sl),
                                 ap=average_precision_score(y, s),
                                 **dict(zip(('precision', 'recall', 'f1'), prf(s > .5, y)))))
        # Taylor & Browning as published: p as the emission, 0.95 to stay
        T, N = P_in.shape
        tb = smooth(np.nan_to_num(logit(P_in)), np.full((T, N), .5), np.full((T - 1, N), .05),
                    np.full((T - 1, N), .95))
        rows.append(dict(transitions='fixed 0.95, raw p', memory=True, log_loss=log_loss(y, at(tb)),
                         ap=average_precision_score(y, at(tb)),
                         **dict(zip(('precision', 'recall', 'f1'), prf(at(tb) > .5, y)))))
        for reach in (0, 1, 3):
            s = neighbors(logit(P_in), lab, fold, reach)
            rows.append(dict(transitions=f'regression, {reach} flights each side', memory=reach > 0,
                             log_loss=log_loss(y, s), ap=average_precision_score(y, s),
                             **dict(zip(('precision', 'recall', 'f1'), prf(s > .5, y)))))
        vt = pd.DataFrame(rows)
        vt.to_csv(outdir / f'variants_{kind}.csv', index=False)
        print(vt.round(4).to_string(index=False))
        fitted = vt[vt['memory'] & vt['transitions'].isin([v for v in VARIANTS if not VARIANTS[v][2]])] \
            if variant == 'best' else vt[vt['transitions'] == variant]
        best = fitted.loc[fitted['log_loss'].idxmin(), 'transitions']
        dec, model, ab = runs[best]
        print(f'transitions used: {best}')
        info = dict(variant=best, emission_by_fold=ab.tolist(), **model.describe(sorted(set(sp))))
        (outdir / f'parameters_{kind}.json').write_text(json.dumps(info, indent=1))
        print(f"pooled: {info['start_per_year']:.2f} starts per year, {info['mean_days_in_event']:.0f} days in "
              f"event; emission {np.round(info['emission'], 2)}, flight by flight "
              f"{np.round(info['emission_flight_by_flight'], 2)}; label positive in {info['label_yes_in_event']:.2f} of "
              f"flights in the event and {info['label_yes_outside']:.4f} outside")

        # cutoff that gives the recall of the threshold rule, from other folds
        post_lab = np.nan_to_num(at(dec['posterior']))
        base_recall = lambda m: (y & (raw > .5))[m].sum() / y[m].sum()
        cut_of = lambda m: matched_precision(post_lab[m], y[m], base_recall(m))[1]
        cut = np.full(len(tags), cut_of(np.ones(len(y), bool)))
        for k in np.unique(fold):
            cut[np.unique(lab['ic'].values[fold == k])] = cut_of(fold != k)
        print(f'matched cutoffs on the HMM probability: {np.unique(cut.round(3))}')
        dec['matched'] = expit(logit(dec['posterior']) - logit(cut) + 1e-9)

        # episodes of each decoder
        eps, states = {}, {}
        for k in DECODERS:
            M = P if k in ('threshold', 'bridge1') else edit_runs(P, k) if k in ('min2', 'trim1') else dec[k]
            long = pd.DataFrame({'date': np.repeat(dates, len(tags)), 'tag': np.tile(tags, len(dates)),
                                 'species': np.tile(sp, len(dates)), de.PCOL[kind]: M.ravel()})
            ep = de.find_episodes(long, kind, .5, int(k == 'bridge1'), max_gap)
            col = {t: i for i, t in enumerate(tags)}
            S = np.zeros_like(P, bool)
            mx, mn = [], []
            for r in ep.itertuples():
                a, b = dates.get_loc(r.first), dates.get_loc(r.last)
                S[a:b + 1, col[r.tag]] = True
                w = P[a:b + 1, col[r.tag]]
                mx.append(np.nanmax(w)); mn.append(np.nanmean(w))
            ep['raw_max_p'], ep['raw_mean_p'] = mx, mn
            ep = add_confirmed(ep, lab)
            ep.to_csv(outdir / f'episodes_{kind}_{k}.csv', index=False)
            eps[k], states[k] = ep, pd.DataFrame(S.T, index=tags, columns=dates)

        # calls against held-out labels
        calls = {k: at(states[k].values.T) for k in DECODERS}
        boot = boot_prf(calls, y, lab['tag'].values, draws, seed)
        rows = []
        r0 = prf(calls['threshold'], y)[1]
        never = ~lab['tag'].isin(set(trained['tag'])).values
        for k in DECODERS:
            p, r, f = prf(calls[k], y)
            q = np.percentile(boot[k], [2.5, 97.5], axis=0)
            dq = np.percentile(boot[k] - boot['threshold'], [2.5, 97.5], axis=0)
            p2, r2, _ = prf(calls[k][never], y[never])
            rows.append(dict(decoder=k, called=int(calls[k].sum()), truth=int(y.sum()), precision=p, recall=r,
                             f1=f, precision_lo=q[0, 0], precision_hi=q[1, 0], recall_lo=q[0, 1],
                             recall_hi=q[1, 1], f1_diff_lo=dq[0, 2], f1_diff_hi=dq[1, 2],
                             **episode_scores(eps[k]), precision_untrained_crowns=p2,
                             recall_untrained_crowns=r2))
        table = pd.DataFrame(rows).set_index('decoder')
        table.to_csv(outdir / f'decoders_{kind}.csv')
        print(table.round(2).T.to_string())
        scores = {'raw': raw, 'flat': np.nan_to_num(at(dec['flat'])), 'posterior': np.nan_to_num(at(dec['posterior']))}
        for s, v in scores.items():
            mp, cut = matched_precision(v, y, r0)
            print(f'{s}: average precision {average_precision_score(y, v):.3f}; precision {mp:.2f} at the '
                  f'recall of the threshold rule ({r0:.2f}), cutoff {cut:.3f}')
        res[kind] = dict(y=y, scores=scores, table=table)

        rows = []
        for s, g in lab.groupby('species'):
            i = g.index.values
            for k in DECODERS:
                p, r, _ = prf(calls[k][i], y[i])
                rows.append(dict(species=s, decoder=k, labels=len(i), truth=int(y[i].sum()),
                                 called=int(calls[k][i].sum()), precision=p, recall=r))
        t = pd.DataFrame(rows)
        t = t[t.groupby('species')['called'].transform('max').ge(5) | t['truth'].ge(5)]
        t.to_csv(outdir / f'species_{kind}.csv', index=False)
        w = t[t.decoder.isin(['threshold', 'posterior'])].pivot(
            index='species', columns='decoder', values=['truth', 'called', 'precision', 'recall'])
        print(w.sort_values(('truth', 'threshold'), ascending=False).head(18).round(2).to_string())

        # durations
        # timing against labels, with the ones that trained the classifier: too
        # few crowns have two positive labels without them
        lt = lab_all.assign(y=(lab_all['fl'] == 2) if kind == 'flower' else (lab_all['leaf'] < leafless_below))
        spans = label_spans(d, lt.sort_values(['tag', 'date']), states, kind)
        spans.to_csv(outdir / f'label_spans_{kind}.csv', index=False)
        t, shared, shared_own, seasons = durations(eps, lab, spans, kind, leaf_events)
        for k, cs in seasons.items():
            cs.to_csv(outdir / f'crown_seasons_{kind}_{k}.csv', index=False)
        t.to_csv(outdir / f'durations_{kind}.csv', index=False)
        order = {s: i for i, s in enumerate(DURATION_SPECIES[kind])}
        show = t[t['species'].isin(order)].assign(o=lambda x: x['species'].map(order)).sort_values(
            ['o', 'decoder']).drop(columns='o')
        print(show.round(2).to_string(index=False))
        if shared:
            common = set.intersection(*(set(j.index) for j in shared.values()))
            for k, j in shared.items():
                c = j.loc[sorted(common)]
                print(f'{k}: {len(j)} crowns also in the leaf-cover series, Spearman r '
                      f'{stats.spearmanr(j.drone, j.leafcover)[0]:.2f}, median {j.drone.median():.0f} d against '
                      f'{j.leafcover.median():.0f} d; on the {len(c)} crowns that all rules call, r '
                      f'{stats.spearmanr(c.drone, c.leafcover)[0]:.2f}')
            for k, j in shared_own.items():
                print(f'{k}, seasons cut by species: {len(j)} crowns, Spearman r '
                      f'{stats.spearmanr(j.drone, j.leafcover)[0]:.2f}')
            allc = pd.read_csv(leaf_events)[['tag', 'event_length']].drop_duplicates('tag').set_index('tag')
            allc = allc[allc.index.isin(tags)]
            for k, j in shared.items():
                x = j['drone'].reindex(allc.index).fillna(0)
                print(f'{k}: all {len(allc)} shared crowns, 0 days where no closed season is called: '
                      f'Spearman r {stats.spearmanr(x, allc.event_length)[0]:.2f}')
            sc = split_check(P, lab, tags, sp, dates, states, seasons, leaf_events)
            sc.to_csv(outdir / 'split_check_decid.csv', index=False)
            print(sc.round(2).to_string(index=False))

        out_ds[kind] = pd.DataFrame(dec['posterior'], index=dates, columns=tags)
        # crowns to look at: the labeled ones with most labeled event flights
        for s in DURATION_SPECIES[kind][:3]:
            g = lab[(lab['species'] == s)].groupby('tag')['y'].agg(['sum', 'size']).sort_values(
                ['sum', 'size'], ascending=False)
            if len(g):
                plot_series(P, dec['posterior'], lab, tags, sp, dates, kind, list(g.index[:8]), outdir,
                            f'series_{kind}_{s.lower().replace(" ", "_")}')

        if kind == 'decid':
            picks = []
            for s in DURATION_SPECIES[kind][:3]:
                g = lab[lab['species'] == s].groupby('tag')['y'].agg(['sum', 'size'])
                picks += list(g.sort_values(['sum', 'size'], ascending=False).index[:2])
            if picks:
                plot_series(P, dec['posterior'], lab, tags, sp, dates, kind, picks, outdir, 'hmm_example_series')
                caption(outdir, 'hmm_example_series', (
                    'Weekly drone classifier output and its hidden Markov smoothing for six crowns of three species '
                    'whose leafless periods look short in the drone record: the classifier probability that the '
                    'crown is leafless (gray line and points, mean over the crown of the pixel probabilities on each '
                    'flight), the smoothed probability from a two-state hidden Markov model (green line, value on '
                    'each flight given all flights, with parameters fitted to other crowns), and hand labels of the '
                    'same crown (green triangles, less than '
                    f'{leafless_below:.0f}% of the crown in leaf; gray ticks, {leafless_below:.0f}% or more). The '
                    'dotted line is a probability of 0.5, above which a flight is called leafless. The two crowns of '
                    'each species are those with the most leafless labels, not a random sample. No other smoothing '
                    f'is applied. Flights run from {dates[0].date()} to {dates[-1].date()}; the hand labels shown '
                    f'were not used to train the classifier and run from {lab.date.min().date()} to '
                    f'{lab.date.max().date()}, most of them before April 2024.'))

    if set(kinds) == set(KINDS):
        plot_pr(res, outdir)
        n = len(res['flower']['y'])
        caption(outdir, 'hmm_precision_recall', (
            'Agreement of drone flowering calls (left) and leafless calls (right) with hand labels of the same crown '
            'on the same flight, before and after smoothing over time. Precision is the share of called '
            'crown-flights that are labeled as the event, and recall the share of labeled event crown-flights that '
            'are called. Lines sweep the cutoff on the classifier probability (gray), on a probability recalibrated '
            'flight by flight with the rates of each species but no memory between flights (blue), and on the '
            'probability from a two-state hidden Markov model over the flights of each crown (orange for flowering, '
            'green for leafless). Markers are rules with a fixed cutoff: gray for rules on runs of flights with a '
            'classifier probability above 0.5 (circle, all runs; square, single missed flights filled; downward '
            'triangle, runs of one flight dropped; cross, one flight cut from each end of runs of three or more), '
            'black for the hidden Markov model (diamond, probability above 0.5; upward triangle, most likely state '
            'sequence; plus, the cutoff that gives the recall of the 0.5 rule on other crowns). '
            f'The {n:,} labeled crown-flights ({res["flower"]["y"].sum():,} flowering, {res["decid"]["y"].sum():,} '
            f'with less than {leafless_below:.0f}% of the crown in leaf) were not used to train the classifier, and '
            f'the models were fitted in {folds} folds that hold out whole crowns. Lines start at the fifth correct '
            f'call. Labels run from {held.date.min().date()} to {held.date.max().date()}, most of them before April '
            '2024.'))
        import xarray as xr
        f = out_ds['flower']
        ds = xr.Dataset(dict(
            flowering_probability=(('tag', 'date'), f.values.T),
            deciduous_probability=(('tag', 'date'), out_ds['decid'].reindex_like(f).values.T),
            species=(('tag',), sp.astype(object))), coords=dict(tag=tags, date=dates))
        ds.attrs['description'] = ('Smoothed state probabilities from scripts/hmm_event_episodes.py, not '
                                   'classifier output')
        ds.to_netcdf(outdir / 'hmm_classifications.nc4')


if __name__ == '__main__':
    main()
