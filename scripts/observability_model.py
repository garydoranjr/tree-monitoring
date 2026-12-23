#!/usr/bin/env python
"""Chance that Planet sees an event at least n times, from pass rates and the chance of clear sky.

For an average year the model needs, for each day of year:

  passes   the distribution of the number of usable passes that day: P(K = 0), P(1), P(2), ...
           Passes count separately when they are at least an hour apart.
  clear    the chance p that the target is free of cloud in one pass.
  rho      how alike the sky is in two passes on one day (0 unrelated, 1 always the same).

Given K passes on a day, the number of clear views is beta-binomial with mean K p and intraclass
correlation rho: the day has its own chance of clear sky, which varies around p. With one pass this
is a plain Bernoulli trial. Days are independent. The number of views during an event is then the
sum over its days, whose exact distribution comes from convolving the daily ones, so no simulation
is needed.

An event of w days centered on day s covers days s - w//2 to s + w - w//2 - 1, the same window as
plot_ocm_observability.py, and wraps around the end of the year.

`check` compares these probabilities with Monte Carlo simulation of the same process:

    python scripts/observability_model.py check
"""
import click
import numpy as np
from scipy.stats import betabinom, binom

DAYS = 365


def clear_given_passes(p, rho, k):
    """P(j clear views | k passes), j = 0..k, for each p: array (len(p), k + 1)."""
    p = np.clip(np.atleast_1d(np.asarray(p, float)), 1e-9, 1 - 1e-9)[:, None]
    j = np.arange(k + 1)[None]
    if k <= 1 or rho <= 0:
        return binom.pmf(j, k, p)
    if rho >= 1:
        out = np.zeros((len(p), k + 1))
        out[:, 0], out[:, k] = 1 - p[:, 0], p[:, 0]
        return out
    s = (1 - rho) / rho
    return betabinom.pmf(j, k, p * s, (1 - p) * s)


def daily_views(passes, p, rho):
    """P(j clear views on a day): array (days, kmax + 1).

    passes: (days, kmax + 1) or (kmax + 1,), each row summing to 1; p: (days,).
    """
    p = np.atleast_1d(np.asarray(p, float))
    passes = np.broadcast_to(np.asarray(passes, float), (len(p), np.shape(passes)[-1]))
    if not np.allclose(passes.sum(1), 1) or (passes < 0).any():
        raise ValueError('pass probabilities must be non-negative and sum to 1')
    out = np.zeros((len(p), passes.shape[1]))
    for k in range(passes.shape[1]):
        out[:, :k + 1] += passes[:, [k]] * clear_given_passes(p, rho, k)
    return out


def event_days(center, duration):
    """Days of year (0-based) covered by an event."""
    return (np.arange(duration) - duration // 2 + center) % DAYS


def views_pmf(daily, center, duration, nmax):
    """P(N = 0..nmax-1) and, last, P(N >= nmax) for one event."""
    pmf = np.zeros(nmax + 1)
    pmf[0] = 1
    for d in event_days(center, duration):
        full = np.convolve(pmf[:-1], daily[d])
        pmf = np.append(full[:nmax], pmf[-1] + full[nmax:].sum())
    return pmf


def at_least(daily, duration, n):
    """P(N >= n) for events of one duration centered on each day of year."""
    pmf = np.zeros((DAYS, n))  # P(N = 0..n-1); anything more is a success
    pmf[:, 0] = 1
    centers = np.arange(DAYS)
    for offset in range(duration):
        q = daily[(centers + offset - duration // 2) % DAYS]
        new = np.zeros_like(pmf)
        for j in range(min(q.shape[1], n)):
            new[:, j:] += pmf[:, :n - j] * q[:, [j]]
        pmf = new
    return 1 - pmf.sum(1)


def simulate(passes, p, rho, center, duration, trials, rng):
    """Clear views in each of `trials` simulated events, drawn pass by pass."""
    total = np.zeros(trials, int)
    for d in event_days(center, duration):
        k = rng.choice(passes.shape[1], size=trials, p=passes[d])
        if rho > 0:
            s = (1 - rho) / rho
            day_p = rng.beta(p[d] * s, (1 - p[d]) * s, size=trials)
        else:
            day_p = np.full(trials, p[d])
        for i in range(1, passes.shape[1]):
            total += (k >= i) & (rng.random(trials) < day_p)
    return total


@click.group()
def cli():
    pass


@cli.command()
@click.option('--trials', default=100_000, show_default=True)
@click.option('--cases', default=60, show_default=True)
@click.option('--seed', default=0, show_default=True)
def check(trials, cases, seed):
    """Compare the exact probabilities with Monte Carlo for random settings."""
    rng = np.random.default_rng(seed)
    t = 2 * np.pi * np.arange(DAYS) / DAYS
    z, worst = [], 0
    for _ in range(cases):
        p = np.clip(rng.uniform(0.1, 0.6) + rng.uniform(0, 0.3) * np.cos(t - rng.uniform(0, 6)),
                    0.02, 0.98)
        base = rng.dirichlet([4, 5, 1, 0.3])
        passes = np.tile(base, (DAYS, 1))
        passes[:, 0] *= 1 + 0.4 * np.sin(t)
        passes /= passes.sum(1, keepdims=True)
        rho = rng.choice([0, 0.2, 0.5, 0.8])
        center, duration = rng.integers(DAYS), rng.integers(1, 71)
        daily = daily_views(passes, p, rho)
        sim = simulate(passes, p, rho, center, duration, trials, rng)
        exact = views_pmf(daily, center, duration, 6)
        for n in (1, 2, 3, 5):
            a, b = exact[n:].sum(), (sim >= n).mean()
            if not np.isclose(a, at_least(daily, duration, n)[center]):
                raise click.ClickException('the two exact calculations disagree')
            se = np.sqrt(a * (1 - a) / trials)
            worst = max(worst, abs(a - b))
            if a * trials > 20 and (1 - a) * trials > 20:
                z.append((b - a) / se)
    z = np.array(z)
    click.echo(f'{len(z)} comparisons, {trials:,} simulated events each\n'
               f'largest difference {worst:.4f}\n'
               f'differences in standard errors: mean {z.mean():.2f}, sd {z.std():.2f} '
               f'(0 and 1 expected), largest {abs(z).max():.1f}')
    if abs(z).max() > 4.5:
        raise click.ClickException('simulation and calculation disagree')


if __name__ == '__main__':
    cli()
