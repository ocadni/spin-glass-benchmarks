import argparse
import random
from pathlib import Path

import numpy as np

if __package__:
    from ._file_writer import (
        append_couplings,
        format_instance_number,
        instance_file_path,
        normalize_distribution,
        write_pairwise_text_file,
    )
else:
    from _file_writer import (
        append_couplings,
        format_instance_number,
        instance_file_path,
        normalize_distribution,
        write_pairwise_text_file,
    )


def sample_couplings(rng, count, mean=0.0, std=1.0, distribution="gaussian"):
    if distribution == "gaussian":
        return rng.normal(mean, std, size=count)
    if distribution in {"rademacher", "radamacher"}:
        return mean + std * rng.choice([-1.0, 1.0], size=count)
    raise ValueError("distribution must be 'gaussian' or 'rademacher'")


def resample_rounded_zeros(rng, values, mean=0.0, std=1.0, distribution="gaussian"):
    """Redraw Gaussian couplings that would be written to file as exactly 0.

    Instance files store couplings with five decimals, so a Gaussian value
    with |J| < 5e-6 would be written as 0 and silently delete its edge (the
    graph would no longer be regular for the energy function).  Such values
    are redrawn, after all original draws, so instances without them are
    unchanged.  Discrete distributions are returned unchanged: a zero there
    is a deliberate value (e.g. Rademacher with mean = +-std).
    """
    if distribution != "gaussian":
        return values
    values = np.array(values, dtype=float, copy=True)
    while True:
        candidates = np.flatnonzero(np.abs(values) < 1e-5)
        zeros = [idx for idx in candidates if format_instance_number(values[idx]) == "0"]
        if not zeros:
            return values
        values[zeros] = rng.normal(mean, std, size=len(zeros))


def _random_regular_edges(N, degree, seed=None, max_attempts=1000, switch_sweeps=10):
    if degree < 0:
        raise ValueError("degree must be non-negative")
    if degree >= N:
        raise ValueError("degree must be smaller than N")
    if (N * degree) % 2 != 0:
        raise ValueError("N * degree must be even")

    if degree == 0:
        return []

    rng = random.Random(seed)
    stubs = [node for node in range(N) for _ in range(degree)]

    # Rejection sampling from the configuration model: exactly uniform over
    # simple regular graphs, but a pairing is simple only with probability
    # ~exp(-(degree**2 - 1) / 4), which is tiny for degree >= 5.
    for _ in range(max_attempts):
        rng.shuffle(stubs)
        edges = set()
        failed = False
        for pos in range(0, len(stubs), 2):
            i = stubs[pos]
            j = stubs[pos + 1]
            if i == j:
                failed = True
                break
            edge = (min(i, j), max(i, j))
            if edge in edges:
                failed = True
                break
            edges.add(edge)
        if not failed:
            return sorted(edges)

    # Fallback (only reached where earlier versions raised, so every graph
    # they produced is reproduced unchanged): Steger-Wormald pairing, which
    # succeeds quickly for any fixed degree but is only asymptotically
    # uniform, followed by degree-preserving edge switches to remove the
    # residual bias.
    for _ in range(max_attempts):
        edges = _steger_wormald_attempt(N, degree, rng)
        if edges is not None:
            return sorted(_switch_chain(edges, rng, sweeps=switch_sweeps))

    raise RuntimeError("could not sample a simple random regular graph")


def _switch_chain(edges, rng, sweeps):
    """Randomize a simple graph with ``sweeps * len(edges)`` double-edge swaps.

    Each step picks two edges {a, b}, {c, d} uniformly and proposes
    {a, c}, {b, d} (the orientation of the second edge is random); proposals
    creating a self-loop or a repeated edge are rejected.  The proposal is
    symmetric, so the chain leaves the uniform distribution over simple
    graphs with the given degree sequence invariant.
    """
    edge_list = list(edges)
    edge_set = set(edge_list)
    num_edges = len(edge_list)
    if num_edges < 2:
        return edge_set
    for _ in range(sweeps * num_edges):
        p = rng.randrange(num_edges)
        q = rng.randrange(num_edges)
        if p == q:
            continue
        a, b = edge_list[p]
        c, d = edge_list[q]
        if rng.random() < 0.5:
            c, d = d, c
        if a == c or b == d:
            continue
        new1 = (a, c) if a < c else (c, a)
        new2 = (b, d) if b < d else (d, b)
        if new1 in edge_set or new2 in edge_set:
            continue
        edge_set.remove(edge_list[p])
        edge_set.remove(edge_list[q])
        edge_set.add(new1)
        edge_set.add(new2)
        edge_list[p] = new1
        edge_list[q] = new2
    return edge_set


def _steger_wormald_attempt(N, degree, rng):
    """One Steger-Wormald attempt; returns a set of edges or None on a dead end.

    Free stubs are paired at random; a pair that would create a self-loop or
    a repeated edge is put back and paired again in the next round.  The
    attempt fails only if no valid pair is left among the remaining stubs.
    """
    edges = set()
    stubs = [node for node in range(N) for _ in range(degree)]
    while stubs:
        rng.shuffle(stubs)
        leftover = []
        for pos in range(0, len(stubs), 2):
            i, j = sorted((stubs[pos], stubs[pos + 1]))
            if i != j and (i, j) not in edges:
                edges.add((i, j))
            else:
                leftover.extend((i, j))
        if not leftover:
            return edges
        nodes = sorted(set(leftover))
        if not any(
            (a, b) not in edges for idx, a in enumerate(nodes) for b in nodes[idx + 1:]
        ):
            return None
        stubs = leftover
    return edges


def generate_rrg(
    N,
    degree=3,
    mean_j=0.0,
    distribution="gaussian",
    field=0.0,
    seed=None,
):
    """
    Generate a random regular graph instance on N spins.

    Couplings have standard deviation 1.
    """
    if N < 1:
        raise ValueError("N must be positive")

    edges = _random_regular_edges(N, degree, seed=seed)
    rng = np.random.default_rng(seed)
    values = sample_couplings(
        rng,
        len(edges),
        mean=mean_j,
        std=1.0,
        distribution=distribution,
    )
    values = resample_rounded_zeros(rng, values, mean=mean_j, std=1.0,
                                    distribution=normalize_distribution(distribution))

    fields = [(i, float(field)) for i in range(N)]
    couplings = [(i, j, float(values[index])) for index, (i, j) in enumerate(edges)]
    return fields, couplings


def save_rrg(
    N,
    *,
    degree=3,
    mean_j=0.0,
    distribution="gaussian",
    field=0.0,
    seed=None,
    outdir: str | Path = "instances",
    include_family_dir: bool = True,
):
    """Generate and write an RRG instance directly to disk."""
    if N < 1:
        raise ValueError("N must be positive")

    distribution = normalize_distribution(distribution)
    edges = _random_regular_edges(N, degree, seed=seed)
    rng = np.random.default_rng(seed)
    values = sample_couplings(
        rng,
        len(edges),
        mean=mean_j,
        std=1.0,
        distribution=distribution,
    )
    values = resample_rounded_zeros(rng, values, mean=mean_j, std=1.0,
                                    distribution=normalize_distribution(distribution))
    i_idx = np.fromiter((i for i, _ in edges), dtype=np.int64, count=len(edges))
    j_idx = np.fromiter((j for _, j in edges), dtype=np.int64, count=len(edges))
    path = instance_file_path(
        root=outdir,
        family="rrg",
        num_spins=N,
        mean_j=mean_j,
        seed=seed,
        include_family_dir=include_family_dir,
    )
    write_pairwise_text_file(
        path=path,
        family="rrg",
        num_spins=N,
        mean_j=mean_j,
        seed=seed,
        distribution=distribution,
        field=field,
        num_couplings=len(edges),
        extra_metadata={
            "graph": "random_regular",
            "degree": degree,
            "graph_seed": "none" if seed is None else seed,
        },
    )
    append_couplings(path, i_idx, j_idx, values)
    return path


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a random regular graph instance.")
    parser.add_argument("N", type=int, help="Number of spins.")
    parser.add_argument("--degree", "-k", type=int, default=3, help="RRG degree.")
    parser.add_argument("--seed", type=int, required=True, help="Random seed.")
    parser.add_argument("--outdir", type=Path, default=Path("instances"))
    parser.add_argument("--meanJ", "--mean-j", dest="mean_j", type=float, default=0.0)
    parser.add_argument("--distribution", choices=["gaussian", "rademacher", "radamacher"], default="gaussian")
    parser.add_argument("--field", type=float, default=0.0)
    return parser.parse_args()


def main():
    args = parse_args()
    path = save_rrg(
        args.N,
        degree=args.degree,
        mean_j=args.mean_j,
        distribution=args.distribution,
        field=args.field,
        seed=args.seed,
        outdir=args.outdir,
    )
    print(path)


if __name__ == "__main__":
    main()
