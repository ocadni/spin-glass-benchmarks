# Example notebooks

| Notebook | Contents |
|----------|----------|
| [`tutorial.ipynb`](tutorial.ipynb) | **Start here.** How to read and download the benchmark instances, compile and run the zero-temperature descents, run SA, PA, and GA with `solver.py`, and reproduce some of the published results. |
| [`notebook_old/example_notebook.ipynb`](notebook_old/example_notebook.ipynb) | Older, self-contained notebook that reproduces the SA/PA/GA comparison figure of [arXiv:2510.19544](https://arxiv.org/abs/2510.19544) on a 3D spin glass. It runs on its own frozen copy of the solver code in `notebook_old/Code/`, which differs from the current solvers in [`experiments/sapienza/code/annealing_solvers/`](../experiments/sapienza/code/annealing_solvers/). Kept for reference. |

## Running the tutorial

1. Create a solver environment (see [`environments/`](../environments/)) and
   install the notebook dependencies in it:

   ```bash
   pip install jupyter matplotlib huggingface_hub
   ```

2. Start Jupyter from that environment and open `tutorial.ipynb`. The notebook
   moves to the repository root by itself, so it can be opened from anywhere
   inside the repository. The descents need a C compiler (`cc`); a GPU is
   optional.

Compiled programs and raw run outputs are written to `example_notebook/output/`,
which is ignored by git.
