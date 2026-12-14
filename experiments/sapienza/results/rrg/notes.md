**Instances**

Spin glasses on random 3-regular graphs, with Gaussian couplings (zero mean,
unit variance) and no external field: $N = 32, 64, 128, 256, 512, 1024$,
100 instances per size. The spin-glass transition of this ensemble is at
$T_c \approx 0.748$.

**Success probability and TTS**

There are no proven ground states for the RRG instances, so every row
(Greedy, Random, Reluctant, Population Annealing and Global Annealing)
measures success against the same reference: the lowest energy per spin
found for that instance by any of our runs. This includes runs not listed
here, such as timing pilots and a second Global Annealing run at
$N = 1024$; none of them went below the energies found by the listed runs.
A run succeeds if its energy is within $1.5 \times 10^{-6}$ per spin of the
reference. Up to $N = 512$ Population Annealing and Global Annealing reach
the reference on every instance. At $N = 1024$ both reach it on 98 of the
100 instances, and each of the two misses it on one instance; the row of the
algorithm that misses it has success probability 0 and an infinite TTS.

The zero-temperature descents reach the reference only at the two smallest
sizes: at $N = 32$ Greedy and Random on all 100 instances and Reluctant on
87, at $N = 64$ Greedy on 78, Random on 31 and Reluctant on 10. No descent
reaches it at $N \ge 128$. Rows whose best energy is above the reference have
success probability 0 and an infinite TTS. Success probabilities are
rounded to 3 decimals, so a descent that reaches the reference in fewer than
1 run in 2000 shows a success probability of 0 with a finite TTS.

**Zero-temperature descents**

Greedy, Random and Reluctant run on one core of an Intel Xeon Gold 6248
(`greedy.c`, see `code/greedy_solvers/`). Each instance is run 10,000 times
per descent, each run being a single descent from an independent, uniformly
random configuration. The time of a run is the time of that descent, and the
success probability is the fraction of the 10,000 runs that reach the
reference.

**Population Annealing and Global Annealing**

Both run on one NVIDIA Tesla V100-SXM2-32GB, with a population of $10^5$
replicas, a `logT` schedule from $T = 1.0$ to $T = 0.25$, 50 thermalization
sweeps at $T = 1.0$, and a final $T = 0$ quench of the population
(single-spin flips accepted only if they lower the energy, until none does).
Each instance is run 10 times. A run's energy is the lowest one it reaches,
during the anneal or in the quench, and its runtime includes the
thermalization, the quench and, for Global Annealing, the training of the
MADE network.

| | Per temperature |
|---|---|
| Population Annealing | 10 local sweeps, systematic resampling |
| Global Annealing | 5 global (MADE) steps, each followed by 15 local sweeps |

Global Annealing trains the MADE network for 40 epochs at the start and 1
epoch at each new temperature (batch size 256, Adam, learning rate
$10^{-3}$).

The graphs are not bipartite, so the local sweeps update the spins in colour
groups: a greedy colouring of the graph splits the spins into 3 or 4 groups
with no couplings inside a group, and the spins of each group are updated in
parallel.

**Number of temperatures**

Population Annealing and Global Annealing were each run at several numbers of
temperatures on all 100
instances, and each row reports, for that instance, the number of
temperatures with the lowest TTS (tuned per instance, as in the Parameters
column). An instance that an algorithm never solves reports the number of
temperatures that gave its lowest energy. Numbers of temperatures run:

| $N$ | Population Annealing | Global Annealing |
|---|---|---|
| 32 | 2, 3, 5, 8 | 3, 6 |
| 64 | 2, 3, 5, 8 | 3, 6 |
| 128 | 2, 3, 5, 8, 12 | 3, 6 |
| 256 | 3, 5, 8, 12, 20 | 3, 4, 6, 8 |
| 512 | 10, 15, 20, 30, 40, 60, 80, 120 | 4, 6, 8, 12 |
| 1024 | 60, 80, 120, 160, 240, 320, 480 | 16, 24, 32, 48 |

For Population Annealing at $N \le 64$ and Global Annealing at
$N \le 128$, every run already reaches the reference at the smallest number
of temperatures, so the TTS is the time of a single run. For Global
Annealing that time is mostly the initial training of the MADE network
(about 15 s).

**Parameters column**

| Displayed as | Raw name in `summary.csv` | Meaning |
|---|---|---|
| $\theta_g$ | `global_steps_per_temperature` (Global Annealing only) | Number of global (population-level) Monte Carlo steps performed at each temperature |
| $\theta_l$ | `MCS_per_global_steps` (Global Annealing) / `MCS_per_temperature` (Population Annealing) | Number of local (single-spin) Monte Carlo sweeps performed between global steps (Global Annealing) or at each temperature |
| Num. temp. | `number_of_temperatures` | Number of temperatures in the annealing schedule |
| Schedule | `schedule` | Name of the temperature schedule (e.g. `logT` for logarithmic spacing) |
