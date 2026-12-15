"""Illustrative power scenarios. No observed endpoint is used to choose margins."""
import numpy as np
from common import P, table


def simulate():
    rng = np.random.default_rng(42123)
    # Exact upper tails conditional on the number of nonzero continuous effects.
    tails = {0: np.array([1.0])}
    mass = tails[0]
    for n in range(1, 33):
        mass = 0.5 * (np.pad(mass, (n, 0)) + np.pad(mass, (0, n)))
        tails[n] = mass[::-1].cumsum()[::-1]
    rows = []
    for question in ("H2", "H3"):
        m = P[question]["family"]
        for n in (6, 8, 9, 12, 18, 24, 32):
            for delta in (0.0, 0.5, 1.0):
                # Standardized site effects with shared site random effect,
                # continuous nonzero changes and 10 percent structural zeros.
                d = delta + (
                    rng.normal(size=(2000, n, 1)) + rng.normal(size=(2000, n, m))
                ) / np.sqrt(2)
                d[rng.random(d.shape) < 0.1] = 0
                x = np.take_along_axis(d, np.argsort(abs(d), axis=1), axis=1)
                ranks = (x != 0).cumsum(axis=1)
                stat = ((x > 0) * ranks).sum(axis=1)
                k = ranks[:, -1, :]
                p = np.ones_like(stat, float)
                for count in np.unique(k):
                    p[k == count] = tails[count][stat[k == count]]
                passes = np.sort(p, axis=1) * np.arange(m, 0, -1) < P["alpha"]
                rows.append(
                    dict(
                        simulated=True,
                        question=question,
                        sites=n,
                        tests=m,
                        replicates=len(p),
                        standardized_shift=delta,
                        latent_correlation=0.5,
                        zero_probability=0.1,
                        probability_any=passes[:, 0].mean(),
                        probability_all=passes.all(axis=1).mean(),
                        min_attainable_one_sided=2.0 ** (-n),
                        first_holm_threshold=P["alpha"] / m,
                    )
                )
    table("illustrative_power", rows)
