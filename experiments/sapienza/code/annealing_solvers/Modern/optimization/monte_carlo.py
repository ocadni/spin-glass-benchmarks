#Code to perform standard Metropolis MC, with optimization for parallelization
#In particular, we use a checkerboard update, where we update even and odd indices separately

import torch
import numpy as np
import os
import sys
import time
import warnings
from collections import deque
from functools import partial

_OPTIMIZATION_DIR = os.path.dirname(os.path.abspath(__file__))
_LEGACY_PACKAGES_DIR = os.path.join(_OPTIMIZATION_DIR, "..", "..", "Legacy", "packages")
for _path in (_LEGACY_PACKAGES_DIR, _OPTIMIZATION_DIR):
    if _path not in sys.path:
        sys.path.append(_path)
from utilities import compute_energy as _compute_energy_zero_field
from device_utils import synchronize

def get_num_spins(J):
    """Infer the system size from a square coupling matrix."""
    if J.ndim != 2 or J.shape[0] != J.shape[1]:
        raise ValueError("J must be a square coupling matrix")
    return J.shape[0]


def normalize_external_fields(J, fields=None):
    """Validate fields and return ``None`` for the zero-field case.

    ``None`` is the representation used throughout the annealers for an
    instance with no effective external field.  This keeps the original
    zero-field implementations on their existing code path.
    """
    if fields is None:
        return None
    if fields.ndim != 1 or fields.numel() != get_num_spins(J):
        raise ValueError("fields must be a vector with one entry per spin")
    fields = fields.to(device=J.device, dtype=J.dtype)
    return fields if bool(torch.count_nonzero(fields).item()) else None


def compute_energy_zero_field(population, J, take_mean=False):
    """Compute the original pairwise-only Ising energy."""
    return _compute_energy_zero_field(population, J, take_mean=take_mean)


def compute_energy_with_fields(population, J, fields, take_mean=False):
    """Compute ``-1/2 s^T J s - h^T s`` for each population member."""
    fields = normalize_external_fields(J, fields)
    if fields is None:
        return compute_energy_zero_field(population, J, take_mean=take_mean)
    energy = compute_energy_zero_field(population, J, take_mean=False)
    energy = energy - torch.einsum("ki,i->k", population, fields)
    return energy.mean() if take_mean else energy


def select_energy_function(J, fields=None):
    """Return the zero-field or field-aware energy function for an instance."""
    fields = normalize_external_fields(J, fields)
    if fields is None:
        return compute_energy_zero_field, None
    return partial(compute_energy_with_fields, fields=fields), fields


def check_bipartite(J, atol=0.0, return_coloring=False):
    """Check whether the nonzero off-diagonal couplings in ``J`` are bipartite.

    The coupling matrix is interpreted as an undirected graph: an edge connects
    spins ``i`` and ``j`` when either ``J[i, j]`` or ``J[j, i]`` is nonzero
    (up to ``atol``).  A breadth-first two-colouring detects an edge whose
    endpoints would need the same colour, in which case the graph is not
    bipartite.  Diagonal entries are ignored because they are constant for
    Ising spins.

    With ``return_coloring=True``, return ``(is_bipartite, colors)``.  Colors
    is a CPU tensor containing 0 or 1 for each spin when successful, and None
    otherwise.
    """
    get_num_spins(J)
    if atol < 0:
        raise ValueError("atol must be non-negative")

    # Copy the adjacency relation to CPU once; this avoids a device
    # synchronization for every vertex during the graph traversal.
    adjacency = (J.detach().abs() > atol).to(device="cpu")
    adjacency = torch.logical_or(adjacency, adjacency.T)
    adjacency.fill_diagonal_(False)

    num_spins = J.shape[0]
    colors = torch.full((num_spins,), -1, dtype=torch.int8)
    for start in range(num_spins):
        if colors[start] != -1:
            continue

        colors[start] = 0
        queue = deque([start])
        while queue:
            spin = queue.popleft()
            neighbor_indices = torch.nonzero(adjacency[spin], as_tuple=False).flatten().tolist()
            for neighbor in neighbor_indices:
                if colors[neighbor] == -1:
                    colors[neighbor] = 1 - colors[spin]
                    queue.append(neighbor)
                elif colors[neighbor] == colors[spin]:
                    if return_coloring:
                        return False, None
                    return False

    if return_coloring:
        return True, colors
    return True


def get_bipartite_spin_groups(J, atol=0.0):
    """Return two independent spin groups, or ``(None, None)`` if impossible."""
    is_bipartite, colors = check_bipartite(J, atol=atol, return_coloring=True)
    if not is_bipartite:
        return None, None

    even_indices = torch.nonzero(colors == 0, as_tuple=False).flatten().to(J.device)
    odd_indices = torch.nonzero(colors == 1, as_tuple=False).flatten().to(J.device)
    return even_indices, odd_indices


def greedy_coloring(J, atol=0.0):
    """Properly colour the coupling graph of ``J`` with a greedy algorithm.

    Spins ``i`` and ``j`` are adjacent when ``|J[i, j]|`` or ``|J[j, i]|``
    exceeds ``atol``; the diagonal is ignored.  Vertices are coloured in
    Welsh-Powell order (decreasing degree, ties broken by index, so the
    result is deterministic), each receiving the smallest colour not used by
    an already-coloured neighbour.  This uses at most ``max_degree + 1``
    colours, e.g. at most 4 for a 3-regular graph.

    Returns ``(colors, num_colors)``: ``colors`` is a CPU int64 tensor with
    one colour in ``0..num_colors-1`` per spin.
    """
    num_spins = get_num_spins(J)
    if atol < 0:
        raise ValueError("atol must be non-negative")

    adjacency = (J.detach().abs() > atol).to(device="cpu")
    adjacency = torch.logical_or(adjacency, adjacency.T)
    adjacency.fill_diagonal_(False)
    rows, cols = torch.nonzero(adjacency, as_tuple=True)
    del adjacency
    rows = rows.numpy()
    cols = cols.numpy()
    # torch.nonzero is row-major, so the neighbours of spin i are the
    # contiguous slice cols[starts[i]:starts[i + 1]].
    degrees = np.bincount(rows, minlength=num_spins)
    starts = np.concatenate(([0], np.cumsum(degrees)))

    colors = np.full(num_spins, -1, dtype=np.int64)
    order = np.argsort(-degrees, kind="stable")
    for spin in order.tolist():
        used = set(colors[cols[starts[spin]:starts[spin + 1]]].tolist())
        color = 0
        while color in used:
            color += 1
        colors[spin] = color

    num_colors = int(colors.max()) + 1 if num_spins else 0
    return torch.from_numpy(colors), num_colors


def get_color_spin_groups(J, atol=0.0):
    """Partition the spins into independent sets with ``greedy_coloring``.

    Returns a list with one index tensor (on ``J.device``) per colour.  No two
    spins in the same group are coupled, so each group can be updated in
    parallel.
    """
    colors, num_colors = greedy_coloring(J, atol=atol)
    return [
        torch.nonzero(colors == color, as_tuple=False).flatten().to(J.device)
        for color in range(num_colors)
    ]


def _metropolis_group_sweep(pop, J, beta, spin_groups, fields=None):
    """Metropolis sweep updating each independent spin group in parallel.

    ``spin_groups`` is a sequence of index tensors, visited in order.  Within
    a group no two spins may be coupled; every spin of the group is then
    proposed for a flip simultaneously, which is equivalent to updating them
    one after the other.  ``fields`` is None for the zero-field energy.
    """
    population = pop.clone()
    pop_size, _ = population.shape

    for indices in spin_groups:
        # Propose flips for the entire population at selected indices
        proposed_population = population.clone()
        proposed_population[:, indices] *= -1

        # Compute energy difference for each single-spin flip
        delta_E = -2* torch.einsum("ki, ki->ki",proposed_population[:, indices], torch.einsum("kj, ji->ki", population, J[indices, :].T))
        if fields is not None:
            delta_E = delta_E + 2 * population[:, indices] * fields[indices]

        # Metropolis acceptance criterion for each spin
        acceptance_prob = torch.exp(-beta * delta_E)
        random_vals = torch.rand(pop_size, len(indices), device=population.device)
        accept = (delta_E < 0) | (random_vals < acceptance_prob)

        # Apply accepted flips only for accepted positions
        population[:, indices] = torch.where(accept, proposed_population[:, indices], population[:, indices])

    return population


def monte_carlo_update_colored_zero_field(pop, J, beta, even_indices=None,
                                          odd_indices=None, *, spin_groups):
    """Zero-field Metropolis sweep over the colour groups of a graph colouring.

    Generalizes the two-group checkerboard sweep to any number of independent
    spin groups (see ``get_color_spin_groups``).  ``even_indices`` and
    ``odd_indices`` only give this function the common updater signature and
    are ignored; bind ``spin_groups`` with ``functools.partial``.
    """
    del even_indices, odd_indices
    return _metropolis_group_sweep(pop, J, beta, spin_groups)


def monte_carlo_update_colored_with_fields(pop, J, beta, even_indices=None,
                                           odd_indices=None, *, spin_groups, fields=None):
    """Colour-group Metropolis sweep including ``-h^T s``."""
    del even_indices, odd_indices
    fields = normalize_external_fields(J, fields)
    return _metropolis_group_sweep(pop, J, beta, spin_groups, fields=fields)


def monte_carlo_update_fast_zero_field(pop, J, beta, even_indices, odd_indices):
    """Perform the original zero-field checkerboard Metropolis sweep."""
    return _metropolis_group_sweep(pop, J, beta, (even_indices, odd_indices))


def monte_carlo_update_fast_with_fields(pop, J, beta, even_indices, odd_indices, fields):
    """Perform a checkerboard Metropolis sweep including ``-h^T s``."""
    return _metropolis_group_sweep(pop, J, beta, (even_indices, odd_indices), fields=fields)


def monte_carlo_update_random_zero_field(pop, J, beta, even_indices=None, odd_indices=None):
    """Perform one random-order, sequential single-spin Metropolis sweep.

    Each spin is considered once in a fresh random order.  Updates remain
    sequential, so this is valid even if every pair of spins is coupled.  The
    optional group arguments give this function the same call signature as the
    checkerboard updater and are intentionally ignored.
    """
    del even_indices, odd_indices
    population = pop.clone()
    pop_size, num_spins = population.shape

    # Spin order as Python ints (CPU RNG): indexing with a 0-d GPU tensor
    # would force a GPU->CPU copy, i.e. a device sync, on every spin.
    for spin in torch.randperm(num_spins).tolist():
        # This is the energy difference E(-s_i) - E(s_i) for the convention
        # used by monte_carlo_update_fast.
        local_field = torch.matmul(population, J[spin, :])
        delta_E = 2 * population[:, spin] * local_field
        acceptance_prob = torch.exp(-beta * delta_E)
        accept = (delta_E < 0) | (
            torch.rand(pop_size, device=population.device) < acceptance_prob
        )
        population[:, spin] = torch.where(accept, -population[:, spin], population[:, spin])

    return population


def monte_carlo_update_random_with_fields(pop, J, beta, even_indices=None,
                                          odd_indices=None, fields=None):
    """Perform a random-order sequential Metropolis sweep with fields."""
    del even_indices, odd_indices
    fields = normalize_external_fields(J, fields)
    if fields is None:
        return monte_carlo_update_random_zero_field(pop, J, beta)

    population = pop.clone()
    pop_size, num_spins = population.shape
    # Spin order as Python ints (CPU RNG): indexing with a 0-d GPU tensor
    # would force a GPU->CPU copy, i.e. a device sync, on every spin.
    for spin in torch.randperm(num_spins).tolist():
        local_field = torch.matmul(population, J[spin, :]) + fields[spin]
        delta_E = 2 * population[:, spin] * local_field
        acceptance_prob = torch.exp(-beta * delta_E)
        accept = (delta_E < 0) | (
            torch.rand(pop_size, device=population.device) < acceptance_prob
        )
        population[:, spin] = torch.where(accept, -population[:, spin], population[:, spin])

    return population


# Backward-compatible names for direct zero-field callers.
monte_carlo_update_fast = monte_carlo_update_fast_zero_field
monte_carlo_update_random = monte_carlo_update_random_zero_field


def get_parallel_spin_groups(J, atol=0.0):
    """Return independent spin groups for a parallel sweep, or None.

    Bipartite graphs return the two groups of ``get_bipartite_spin_groups``
    (the checkerboard of the EA lattices, unchanged).  Sparse non-bipartite
    graphs, defined as maximum degree below ``N / 2`` (e.g. random regular
    graphs), return the colour groups of ``get_color_spin_groups``; greedy
    colouring then uses at most ``max_degree + 1 <= N / 2`` groups.  Dense
    graphs such as SK return None: a colouring would need close to N groups,
    so there is nothing to parallelize, and computing it would cost O(N^2).
    """
    even_indices, odd_indices = get_bipartite_spin_groups(J, atol=atol)
    if even_indices is not None:
        return [even_indices, odd_indices]
    num_spins = get_num_spins(J)
    adjacency = J.detach().abs() > atol
    adjacency = torch.logical_or(adjacency, adjacency.T)
    adjacency.fill_diagonal_(False)
    max_degree = int(adjacency.sum(dim=1).max()) if num_spins else 0
    del adjacency
    if 2 * max_degree >= num_spins:
        return None
    return get_color_spin_groups(J, atol=atol)


def _select_monte_carlo_update(J, fast_update, colored_update, random_update, atol=0.0):
    """Select a graph-valid local updater from a zero- or field-aware triple.

    Returns ``(update, even_indices, odd_indices, spin_groups)``.
    """
    spin_groups = get_parallel_spin_groups(J, atol=atol)
    if spin_groups is None:
        return random_update, None, None, None
    if len(spin_groups) == 2:
        even_indices, odd_indices = spin_groups
        return fast_update, even_indices, odd_indices, spin_groups
    return partial(colored_update, spin_groups=spin_groups), None, None, spin_groups


def _select_monte_carlo_update_zero_field(J, atol=0.0):
    return _select_monte_carlo_update(
        J,
        monte_carlo_update_fast_zero_field,
        monte_carlo_update_colored_zero_field,
        monte_carlo_update_random_zero_field,
        atol,
    )


def _select_monte_carlo_update_with_fields(J, fields, atol=0.0):
    fields = normalize_external_fields(J, fields)
    if fields is None:
        return _select_monte_carlo_update_zero_field(J, atol=atol)
    return _select_monte_carlo_update(
        J,
        partial(monte_carlo_update_fast_with_fields, fields=fields),
        partial(monte_carlo_update_colored_with_fields, fields=fields),
        partial(monte_carlo_update_random_with_fields, fields=fields),
        atol,
    )


def select_monte_carlo_update_zero_field(J, atol=0.0, return_spin_groups=False):
    """Select the zero-field local Metropolis implementation."""
    result = _select_monte_carlo_update_zero_field(J, atol=atol)
    return result if return_spin_groups else result[:3]


def select_monte_carlo_update_with_fields(J, fields, atol=0.0, return_spin_groups=False):
    """Select a field-aware local Metropolis implementation."""
    result = _select_monte_carlo_update_with_fields(J, fields, atol=atol)
    return result if return_spin_groups else result[:3]


def select_monte_carlo_update(J, fields=None, atol=0.0, return_spin_groups=False):
    """Select zero-field or field-aware local MC and its spin groups.

    Returns ``(update_function, first_group, second_group)``, all called as
    ``update_function(population, J, beta, first_group, second_group)``:

    * bipartite coupling graphs (EA lattices) use the parallel checkerboard
      updater and return its two groups;
    * other sparse graphs (e.g. random regular graphs) are split into
      independent sets by a greedy graph colouring and use the colour-group
      updater, with the groups bound into the function; both returned groups
      are None;
    * dense graphs (max degree >= N/2, e.g. SK) use random-order sequential
      single-spin updates, and both returned groups are None.

    With ``return_spin_groups=True`` a fourth element is appended: the list of
    parallel spin groups (two for the checkerboard), or None for sequential
    updates.  Pass it to ``run_zero_temperature_quench``.
    """
    fields = normalize_external_fields(J, fields)
    if fields is None:
        return select_monte_carlo_update_zero_field(
            J, atol=atol, return_spin_groups=return_spin_groups
        )
    return select_monte_carlo_update_with_fields(
        J, fields, atol=atol, return_spin_groups=return_spin_groups
    )


class SparseCouplings:
    """CSR copies of a sparse coupling matrix for fast colour-group dynamics.

    Used for sparse non-bipartite graphs (random regular graphs), where the
    dense ``J`` makes every sweep and every energy evaluation cost
    O(pop * N^2) although the graph has only O(N) edges.  The local fields of
    a colour group are computed as ``J[group, :] @ s^T`` with cuSPARSE, which
    is fast only when the population is stored transposed (spins along rows).
    Sweeps therefore run in blocks: the population is transposed once, all
    sweeps of the block are done in that layout, and it is transposed back.

    ``energy`` has the signature of the dense energy functions
    ``(population, J, take_mean=False)``; ``J`` is ignored.
    """

    def __init__(self, J, spin_groups, fields=None, atol=0.0):
        mask = J.detach().abs() > atol
        mask.fill_diagonal_(False)
        J_sparse = torch.where(mask, J, torch.zeros((), dtype=J.dtype, device=J.device))
        self.num_spins = get_num_spins(J)
        self.spin_groups = list(spin_groups)
        self.fields = normalize_external_fields(J, fields)
        with warnings.catch_warnings():
            # torch flags sparse CSR support as beta; the operations used here
            # (construction and CSR @ dense) are validated in the tests.
            warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
            self.csr = J_sparse.to_sparse_csr()
            self.group_csr = [J_sparse[group, :].to_sparse_csr() for group in self.spin_groups]
        if self.fields is None:
            self.group_fields = [None] * len(self.spin_groups)
        else:
            self.group_fields = [self.fields[group].unsqueeze(1) for group in self.spin_groups]
        del J_sparse

    def energy(self, population, J=None, take_mean=False):
        """Return ``-1/2 s^T J s - h^T s`` for every population member."""
        del J
        population_t = population.T.contiguous()
        energy = -0.5 * (population_t * (self.csr @ population_t)).sum(dim=0)
        if self.fields is not None:
            energy = energy - population @ self.fields
        return energy.mean() if take_mean else energy

    def sweeps(self, population, beta, num_sweeps=1):
        """Apply ``num_sweeps`` colour-group Metropolis sweeps; returns a new tensor."""
        population_t = population.T.contiguous()
        pop_size = population_t.shape[1]
        for _ in range(num_sweeps):
            for group, group_csr, group_fields in zip(
                self.spin_groups, self.group_csr, self.group_fields
            ):
                local_field = group_csr @ population_t
                if group_fields is not None:
                    local_field = local_field + group_fields
                spins = population_t[group]
                delta_E = 2 * spins * local_field
                accept = (delta_E < 0) | (
                    torch.rand(len(group), pop_size, device=population_t.device)
                    < torch.exp(-beta * delta_E)
                )
                population_t[group] = torch.where(accept, -spins, spins)
        return population_t.T.contiguous()

    def quench(self, population, max_sweeps=1000):
        """Zero-temperature colour-group quench; see ``quench_zero_temperature``."""
        population_t = population.T.contiguous()
        for sweep in range(1, max_sweeps + 1):
            flips = torch.zeros((), dtype=torch.long, device=population_t.device)
            for group, group_csr, group_fields in zip(
                self.spin_groups, self.group_csr, self.group_fields
            ):
                local_field = group_csr @ population_t
                if group_fields is not None:
                    local_field = local_field + group_fields
                spins = population_t[group]
                flip = spins * local_field < 0  # delta_E = 2 s h < 0
                population_t[group] = torch.where(flip, -spins, spins)
                flips += flip.sum()
            if int(flips) == 0:
                return population_t.T.contiguous(), sweep, True
        return population_t.T.contiguous(), max_sweeps, False


def monte_carlo_update_sparse(pop, J, beta, even_indices=None, odd_indices=None, *,
                              sparse, num_sweeps=1):
    """Colour-group Metropolis sweep(s) using ``SparseCouplings``.

    Same signature as the other updaters (``J`` and the group arguments are
    ignored); ``num_sweeps`` lets ``apply_sweeps`` run a whole block of
    sweeps with a single pair of transposes.
    """
    del J, even_indices, odd_indices
    return sparse.sweeps(pop, beta, num_sweeps=num_sweeps)


def apply_sweeps(mc_update, population, J, beta, even_indices, odd_indices, num_sweeps):
    """Apply ``num_sweeps`` local sweeps with ``mc_update``.

    Updaters that can run several sweeps per call (``supports_num_sweeps``,
    the sparse colour-group updater) get a single call; all others are
    called once per sweep exactly as before, so their results do not change.
    """
    if num_sweeps <= 0:
        return population
    if getattr(mc_update, "supports_num_sweeps", False):
        return mc_update(population, J, beta, even_indices, odd_indices, num_sweeps=num_sweeps)
    for _ in range(num_sweeps):
        population = mc_update(population, J, beta=beta, even_indices=even_indices,
                               odd_indices=odd_indices)
    return population


class LocalDynamics:
    """Everything an annealer needs for local moves on one instance.

    Attributes: ``energy_function`` and ``fields`` (as returned by
    ``select_energy_function``), ``mc_update``, ``even_indices``,
    ``odd_indices``, ``spin_groups`` (as returned by
    ``select_monte_carlo_update(..., return_spin_groups=True)``), and
    ``sparse`` (a ``SparseCouplings`` or None).
    """

    def __init__(self, energy_function, fields, mc_update, even_indices, odd_indices,
                 spin_groups, sparse):
        self.energy_function = energy_function
        self.fields = fields
        self.mc_update = mc_update
        self.even_indices = even_indices
        self.odd_indices = odd_indices
        self.spin_groups = spin_groups
        self.sparse = sparse
        self.scheme = (
            "sequential" if spin_groups is None
            else "checkerboard" if sparse is None and len(spin_groups) == 2
            else f"colour groups ({len(spin_groups)}), sparse" if sparse is not None
            else f"colour groups ({len(spin_groups)})"
        )


def select_local_dynamics(J, fields=None, atol=0.0, use_sparse=True):
    """Select the energy function and local Metropolis dynamics for ``J``.

    Bipartite graphs (checkerboard) and dense graphs (sequential) use exactly
    the same functions as ``select_energy_function`` and
    ``select_monte_carlo_update``.  Sparse non-bipartite graphs (colour
    groups) additionally switch, with ``use_sparse=True``, to the CSR-based
    ``SparseCouplings`` for sweeps, energies and the final quench.
    """
    energy_function, fields = select_energy_function(J, fields)
    mc_update, even_indices, odd_indices, spin_groups = select_monte_carlo_update(
        J, fields, atol=atol, return_spin_groups=True
    )
    sparse = None
    if use_sparse and spin_groups is not None and len(spin_groups) > 2:
        sparse = SparseCouplings(J, spin_groups, fields=fields, atol=atol)
        mc_update = partial(monte_carlo_update_sparse, sparse=sparse)
        mc_update.supports_num_sweeps = True
        energy_function = sparse.energy
    return LocalDynamics(energy_function, fields, mc_update, even_indices, odd_indices,
                         spin_groups, sparse)


def quench_zero_temperature(pop, J, fields=None, even_indices=None, odd_indices=None,
                            max_sweeps=1000, spin_groups=None, sparse=None):
    """Quench a population to a local energy minimum at zero temperature.

    Every proposed single-spin flip is accepted only if it strictly lowers
    the energy (``delta_E < 0``).  Without spin groups, each sweep visits the
    spins one at a time in a fresh random order, so every update sees the
    previous ones and the energy never increases; this is valid for any
    coupling graph.  With independent spin groups (``spin_groups``, as
    returned by ``select_monte_carlo_update(..., return_spin_groups=True)``,
    or the two groups of a bipartite graph as ``even_indices`` and
    ``odd_indices``), each group is updated in parallel, which is equivalent
    because spins of one group are not coupled to each other.

    Sweeps are repeated until a full sweep flips no spin in any population
    member, at which point every member is stable against all single-spin
    flips.  Returns ``(population, num_sweeps, converged)``; ``num_sweeps``
    includes that final sweep without flips, and ``converged`` is False only
    if ``max_sweeps`` was reached first.
    """
    if sparse is not None:
        return sparse.quench(pop, max_sweeps=max_sweeps)
    fields = normalize_external_fields(J, fields)
    population = pop.clone()
    num_spins = population.shape[1]
    if spin_groups is None and even_indices is not None and odd_indices is not None:
        spin_groups = (even_indices, odd_indices)

    for sweep in range(1, max_sweeps + 1):
        flips = torch.zeros((), dtype=torch.long, device=population.device)
        if spin_groups is not None:
            for indices in spin_groups:
                local_field = torch.matmul(population, J[indices, :].T)
                if fields is not None:
                    local_field = local_field + fields[indices]
                flip = population[:, indices] * local_field < 0  # delta_E = 2 s h < 0
                population[:, indices] = torch.where(
                    flip, -population[:, indices], population[:, indices]
                )
                flips += flip.sum()
        else:
            # Spin order as Python ints (CPU RNG): indexing with a 0-d GPU tensor
            # would force a GPU->CPU copy, i.e. a device sync, on every spin.
            for spin in torch.randperm(num_spins).tolist():
                local_field = torch.matmul(population, J[spin, :])
                if fields is not None:
                    local_field = local_field + fields[spin]
                flip = population[:, spin] * local_field < 0  # delta_E = 2 s h < 0
                population[:, spin] = torch.where(flip, -population[:, spin], population[:, spin])
                flips += flip.sum()
        if int(flips) == 0:
            return population, sweep, True

    return population, max_sweeps, False


def run_zero_temperature_quench(population, J, energy_function, fields=None,
                                even_indices=None, odd_indices=None, max_sweeps=1000,
                                spin_groups=None, sparse=None):
    """Quench the final population of an annealer and summarize the result.

    Returns a dict with the wall-clock time of the quench, the number of
    sweeps, whether it converged, and the minimum and mean energy per spin
    of the quenched population.  The population passed in is not modified.
    """
    synchronize(population.device)
    start_time = time.time()
    quenched, num_sweeps, converged = quench_zero_temperature(
        population, J, fields=fields, even_indices=even_indices,
        odd_indices=odd_indices, max_sweeps=max_sweeps, spin_groups=spin_groups,
        sparse=sparse,
    )
    energies = energy_function(quenched, J, take_mean=False)
    num_spins = get_num_spins(J)
    min_energy = float(energies.min()) / num_spins
    mean_energy = float(energies.mean()) / num_spins
    synchronize(population.device)
    return {
        "seconds": time.time() - start_time,
        "sweeps": num_sweeps,
        "converged": converged,
        "min_energy_per_spin": min_energy,
        "mean_energy_per_spin": mean_energy,
    }

def read_couplings(file, *, start_from_one=False, return_fields=False,
                   device=None, dtype=torch.float32):
    """Load a benchmark instance into a dense coupling matrix.

    Benchmark files begin with a ``#`` metadata header containing ``N`` and
    ``num_fields``.  The next ``num_fields`` rows are ``spin_index h_i`` field
    entries; all remaining rows are ``spin_i spin_j J_ij`` couplings.  ``N`` is
    therefore inferred from the file, never supplied by the caller.

    By default, return the symmetric coupling matrix ``J``.  Set
    ``return_fields=True`` to return ``(J, h)``.  Here ``h`` is ``None`` when
    every field is zero, and otherwise is the external-field vector.  This
    lets callers select the original zero-field implementation without a
    per-update field check.  ``start_from_one`` supports non-standard one-based
    files; repository instances are zero-based.
    """
    with open(file, encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    if not lines:
        raise ValueError(f"empty instance file: {file}")
    if not lines[0].startswith("#"):
        raise ValueError("instance files must begin with a metadata header")

    metadata = {}
    for token in lines[0][1:].strip().split():
        if "=" in token:
            key, value = token.split("=", 1)
            metadata[key] = value
    try:
        num_spins = int(metadata["N"])
    except KeyError as error:
        raise ValueError("instance metadata must specify N") from error
    except ValueError as error:
        raise ValueError("instance metadata N must be an integer") from error
    if num_spins <= 0:
        raise ValueError("instance metadata N must be positive")

    try:
        num_fields = int(metadata.get("num_fields", num_spins))
    except ValueError as error:
        raise ValueError("instance metadata num_fields must be an integer") from error
    if num_fields < 0 or len(lines) - 1 < num_fields:
        raise ValueError("file has fewer field rows than declared in its metadata")

    field_lines = lines[1:1 + num_fields]
    coupling_lines = lines[1 + num_fields:]
    expected_couplings = metadata.get("num_couplings")
    if expected_couplings is not None and len(coupling_lines) != int(expected_couplings):
        raise ValueError(
            f"expected {expected_couplings} coupling rows, found {len(coupling_lines)}"
        )

    index_offset = 1 if start_from_one else 0
    fields = torch.zeros(num_spins, dtype=dtype)
    seen_fields = set()
    for line in field_lines:
        values = line.split()
        if len(values) != 2:
            raise ValueError(f"invalid field row: {line!r}")
        spin = int(values[0]) - index_offset
        if spin < 0 or spin >= num_spins:
            raise ValueError(f"field index out of range: {spin + index_offset}")
        if spin in seen_fields:
            raise ValueError(f"duplicate field for spin {spin + index_offset}")
        seen_fields.add(spin)
        fields[spin] = float(values[1])

    J = torch.zeros((num_spins, num_spins), dtype=dtype)
    seen_edges = set()
    for line in coupling_lines:
        values = line.split()
        if len(values) != 3:
            raise ValueError(f"invalid coupling row: {line!r}")
        first = int(values[0]) - index_offset
        second = int(values[1]) - index_offset
        if first < 0 or first >= num_spins or second < 0 or second >= num_spins:
            raise ValueError(f"coupling index out of range: {line!r}")
        if first == second:
            raise ValueError(f"self-couplings are not supported: {line!r}")
        edge = tuple(sorted((first, second)))
        if edge in seen_edges:
            raise ValueError(f"duplicate coupling for edge {edge}")
        seen_edges.add(edge)
        coupling = float(values[2])
        J[first, second] = coupling
        J[second, first] = coupling

    if device is not None:
        J = J.to(device)
        fields = fields.to(device)
    if return_fields:
        return J, normalize_external_fields(J, fields)
    return J

def schedule_temperatures(Tstart, Tend, num_temps, schedule="linearBeta"):
    """Define a temperature schedule with an explicit number of temperatures."""
    if schedule == "custom":
        temperatures = np.asarray(num_temps)
        if temperatures.ndim != 1 or len(temperatures) == 0:
            raise ValueError("For the custom schedule, num_temps must be a non-empty 1D temperature list")
        return temperatures

    if not isinstance(num_temps, (int, np.integer)) or isinstance(num_temps, bool) or num_temps <= 0:
        raise ValueError("num_temps must be a positive integer")

    if schedule == "linearT":
        temperatures = np.linspace(Tstart, Tend, num_temps)
    elif schedule == "linearBeta":
        temperatures = [1/x for x in np.linspace(1/Tstart, 1/Tend, num_temps)]
    elif schedule == "logT":
        temperatures = np.logspace(np.log10(Tstart), np.log10(Tend), num=num_temps)
    else:
        raise ValueError("Invalid schedule; choose linearT, linearBeta, logT, or custom")
    return temperatures

class Observables:
    """The class of the observables we want to track during training. In this case, we are interested in the mean and minimum energies.
    If we are interested in other observables, we can create use another Observables class.
    
    The observables class needs an observables dictionary to store the values and a method 'update' to update the observables."""
    def __init__(self, J, N, energy_function=compute_energy_zero_field):
        """
        Initialize the Observables class with hard-coded observables.
        """
        self.observables = {
            "min_energy": [],       
            "mean_energy": [],
            "elapsed_time": [],
        }
        self.J = J
        self.N = N
        self.energy_function = energy_function
        self._start_time = None

    def set_start_time(self):
        """Record the wall-clock reference time for elapsed-time tracking."""
        self._start_time = time.time()

    def update(self, population):
        """
        Update the list of observables using the population and temperature.
        
        Parameters:
        population (list or array-like): The population data.
        temperature (float or int): The temperature value.
        """
        energies = self.energy_function(population, self.J, take_mean=False)
        energy_min = energies.min()/self.N
        energy_mean = energies.mean()/self.N
        self.observables["min_energy"].append(float(energy_min))
        self.observables["mean_energy"].append(float(energy_mean))
        if self._start_time is not None:
            self.observables["elapsed_time"].append(time.time() - self._start_time)

    def __repr__(self):
        return f"Observables({self.observables})"

    def get_observable_history(self, observable_name):
        """
        Get the history of a specific observable.
        
        Parameters:
        observable_name (str): The name of the observable to retrieve.
        
        Returns:
        list: The history of the specified observable.
        """
        if observable_name not in self.observables:
            raise ValueError(f"Observable '{observable_name}' not found.")
        
        return self.observables[observable_name]

    def get_elapsed_times(self):
        """Return the list of elapsed times recorded at each update."""
        return self.observables["elapsed_time"]

    def get_running_min_energy(self):
        """Return the cumulative (running) minimum of the per-step min energies."""
        mins = self.observables["min_energy"]
        running = []
        current_min = float("inf")
        for m in mins:
            current_min = min(current_min, m)
            running.append(current_min)
        return running
