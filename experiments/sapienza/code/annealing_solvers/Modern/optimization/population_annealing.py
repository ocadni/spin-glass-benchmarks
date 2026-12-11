import torch
import numpy as np
import os
import sys
import argparse
import time

_OPTIMIZATION_DIR = os.path.dirname(os.path.abspath(__file__))
_LEGACY_PACKAGES_DIR = os.path.join(_OPTIMIZATION_DIR, "..", "..", "Legacy", "packages")
for _path in (_LEGACY_PACKAGES_DIR, _OPTIMIZATION_DIR):
    if _path not in sys.path:
        sys.path.append(_path)
from geometry import *
from utilities import *
from data_loads import *
from monte_carlo import *
from device_utils import synchronize

def systematic_resampling(probabilities: torch.Tensor, num_samples: int) -> torch.Tensor:
    """
    Perform systematic resampling of particles based on their probabilities.
    
    Args:
    - probabilities (torch.Tensor): A 1D tensor of probabilities of shape (N,). 
                                    The probabilities should be normalized to sum to 1.
    - num_samples (int): Number of samples to draw.
    
    Returns:
    - indices (torch.Tensor): The indices of resampled particles.
    """
    N = probabilities.size(0)  # Number of particles
    
    # Compute the cumulative sum of probabilities (CDF)
    cumulative_sum = torch.cumsum(probabilities, dim=0)
    
    # Generate a random starting point in the interval [0, 1/num_samples)
    start = torch.rand(1, device=probabilities.device) / num_samples
    
    # Create the positions where we will sample from the CDF
    positions = start + torch.arange(num_samples, dtype=torch.float32, device=probabilities.device) / num_samples
    
    # Find the indices corresponding to the positions in the cumulative sum
    indices = torch.searchsorted(cumulative_sum, positions)
    
    return indices

def population_annealing(J, pop_size, num_steps_MC, Tstart, Tend, Observables,
                                schedule="linearBeta", num_temps=100,
                                high_temp_thermalization_steps=200,
                                reweight_mode="multinomial", fields=None,
                                return_thermalization_time=False,
                                zero_temperature_quench=False):
    """Run population annealing.

    Returns ``(temperatures, observables, elapsed_time)``, where
    ``elapsed_time`` covers the annealing loop only.  With
    ``return_thermalization_time=True`` the wall-clock time of the
    high-temperature thermalization sweeps is appended as a fourth element.
    With ``zero_temperature_quench=True`` the final population
    is quenched with ``run_zero_temperature_quench`` (after the timers stop,
    so the times above exclude it) and its summary dict is appended last.
    The observables history is not changed by the quench.
    """

    device = J.device

    # The coupling graph determines both the number of spins and whether a
    # checkerboard update is valid.
    N = get_num_spins(J)
    dynamics = select_local_dynamics(J, fields)
    energy_function, fields = dynamics.energy_function, dynamics.fields
    mc_update, spin_groups = dynamics.mc_update, dynamics.spin_groups
    even_indices, odd_indices = dynamics.even_indices, dynamics.odd_indices
    
    #set the temperature schedule
    temperatures = schedule_temperatures(Tstart, Tend, num_temps, schedule)

    #initialize the population
    population = torch.randint(0, 2, (pop_size,N), device=device).float() * 2 - 1
    
    #initialize the observables
    observ = Observables(J, N, energy_function=energy_function)

    # Thermalize the high temperature population
    synchronize(device)
    thermalization_start_time = time.time()
    oldT = temperatures[0]
    population = apply_sweeps(mc_update, population, J, 1/oldT, even_indices, odd_indices,
                              high_temp_thermalization_steps)
    observ.update(population) #save the minimum and mean energies


    start_time = time.time()
    observ.set_start_time()
    #perform the simulated annealing
    for T in temperatures[1:]: #we exclude the first temperature, as it was already thermalized

        # Perform the lowering themperature step
        DeltaB = 1/T - 1/oldT
        energies = energy_function(population, J)
        energies = energies - torch.min(energies)
        #weights = torch.exp(-energies*DeltaB)
        probabilities = torch.softmax(-energies * DeltaB, dim=0)
        if reweight_mode == "multinomial":
            resampled_indices = torch.multinomial(probabilities, num_samples=pop_size, replacement=True)
        elif reweight_mode == "systematic":
            resampled_indices = systematic_resampling(probabilities, num_samples=pop_size) 
        else:
            raise ValueError(f"reweight_mode {reweight_mode} not supported")
        resampled_population = population[resampled_indices]
        population = resampled_population

        # Monte Carlo updates
        population = apply_sweeps(mc_update, population, J, 1/T, even_indices, odd_indices,
                                  num_steps_MC)
        observ.update(population)
    
        # Set T as oldT
        oldT = T
    end_time = time.time()
    elapsed_time = end_time - start_time
    results = (temperatures, observ, elapsed_time)
    if return_thermalization_time:
        results += (start_time - thermalization_start_time,)
    if zero_temperature_quench:
        results += (run_zero_temperature_quench(
            population, J, energy_function, fields=fields,
            spin_groups=spin_groups, sparse=dynamics.sparse,
        ),)
    return results
