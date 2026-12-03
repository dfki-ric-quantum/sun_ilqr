# Iterative linear quadratic regulator including Lie-group structure of SU(N) for multi-qubit gate synthesis
This repository contains code to optimize pulse amplitudes for quantum gate synthesis. Configs, settings and data for the figures in the paper are provided together with an explanation of how to work with the codebase. The paper is currently under review and a preprint is available at [arXiv:2608.03656](https://arxiv.org/abs/2608.03656).

## Docker setup
After cloning the repository, go to the root folder `sun_ilqr/`.
All following steps can be executed from that root folder.
Build the Docker image with
```
./docker/build_docker.sh
```
To be able to execute the code, the Docker container can be run by
```
./docker/run_docker.sh
```

Additionally, a Singularity file can be created and tested based on the Docker image previously created:
```
sudo singularity build singularity/sun_ilqr.sif singularity/sun_ilqr.def
```

We recommend executing all runs and scripts in the Docker or Singularity environment, e.g. via `./docker/run_docker.sh`.

## Testing
A test set of different runs is provided that can be used to validate the installation.
First store the quick references for your computer:
```
python reproduction/quick_test.py save
```
Afterwards, changes can be compared to your local reference:
```
python reproduction/quick_test.py
```

Examples if you want to see the optimization for one gate over one or many seeds:
```
python main.py -b bo_none_ns1 -c example_ryd_ccz_g --skip-bo -r 1
python main.py -b bo_none_ns25 -c example_ryd_ccz_g --skip-bo -r 1
python main.py -b bo_2params_irr2_100_ns1 -c xz_conj_ibm_lie -p configs.ibm.best. --skip-bo -r 1
```
where the last line produces smooth controls for the two-qubit two-level fixed-frequency transmon Hamiltonian with the best Lie iLQR parameters from the paper.

## Reproduction
The `reproduction/reproduce.py` file is used to rerun the paper settings for the 2-local and Rydberg models.
`reproduction/regression.py` compares local reruns to the paper results.
The full regression reproduces the runs and compares them to the paper results:
```
python reproduction/reproduce.py 1 --with-5q
python reproduction/regression.py 1 --with-5q
```
The new results have a `1` attached to the original run IDs. The 3q gates `python reproduction/reproduce.py 1 3q2l` take several minutes. Including the 4q gates, `python reproduction/reproduce.py 1` takes roughly half an hour, and with the 5-qubit gates `python reproduction/reproduce.py 1 --with-5q` it can take several hours.

Execute the following commands if you want to reproduce all four Bayesian optimization settings for all three iLQR methods, or only the shown runs with their best weights:
```
python reproduction/reprod_smoothed_bo.py 2
python reproduction/reprod_smoothed_best.py 1
```

Plots and tables. If you start the commands as lists below (n = 0), they reproduce all tables and plots based on the data used in the paper
By selecting n > 0, you can select reproduction data n for table sand plots:
```
python postprocessing/postprocess.py
python postprocessing/plots_smoothed.py
python postprocessing/plots_smoothed.py --selected
```
You can specify the run `[n]` and reproduce only a certain cluster via `python postprocessing/postprocess.py 0 "2local 3q"`. `--gate-plots` adds the plots per gate.
The first `plots_smoothed.py` call plots the four BO settings per method, the second the summary of the runs selected in `RUNS_IBM` in `reproduction/paper_runs.py`.
For reproduced runs, choose a run in `settings_<method>_reprod<n>.pdf`, enter its paper run ID in `RUNS_IBM` and call `python postprocessing/plots_smoothed.py <n> --selected`.

## GEOPE
We do not provide code for the GEOPE and L-BFGS GRAPE, but we include our final data.
The best GEOPE/GRAPE hyperparameters per gate are in `results/geope/<q>/<gate>/<model>/<BO config>/<method>/<run ID>/*_best.json`.

## License
Licensed under the BSD 3-Clause license, see `LICENSE` for details.

## References
* [1] Heimann D., Wiebe F., Mounzer E. & Kumar S. (2026). *Iterative linear quadratic regulator including Lie-group structure of SU(N) for multi-qubit gate synthesis*. (under review). arXiv preprint [arXiv:2608.03656](https://arxiv.org/abs/2608.03656).

## Acknowledgments
We thank the author of https://github.com/Emile-Aquila/ddp_jax for publishing the DDP code in JAX, which was a helpful starting point for this JAX Lie-group iLQR implementation.

D.H. acknowledges the use of Claude Opus 5.5 (Anthropic, https://claude.com/) for restructuring the code base,
analyzing the convergence behavior of iLQR, generating ideas to reduce the execution time, and for the data
postprocessing (statistics, tables and plots). The authors reviewed and edited all output and take full
responsibility for the content of this repository.

This work was funded by the German Ministry of Research, Technology and Space (BMFTR) in the project Data4Quantum: Datenvorverarbeitungen für Quantentechnologien under Grant No. 03DPS1134A as well as in the project QuaSa under Grant No. 13N17300 and 13N17301 administered by the VDI/VDE Innovation + Technik GmbH (VDI).

<a href="https://www.hs-bremen.de/en/"><img src="docs/logos/hs_logo.jpg" height="30px" /></a>
<a href="https://www.uni-bremen.de/en/"><img src="docs/logos/uhb.png" height="30px" /></a>
<a href="https://robotik.dfki-bremen.de/en/"><img src="docs/logos/dfki.jpg" height="30px" /></a>
<a href="https://www.chalmers.se/en/"><img src="docs/logos/chalmers_logo.png" height="30px" /></a>
<a href="https://www.bmftr.bund.de/EN/Home/home_node.html"><img src="docs/logos/BMFTR.png" height="30px" /></a>
<a href="https://www.vditz.de/"><img src="docs/logos/vdi.jpg" height="30px" /></a>
<a href="https://www.hs-bremen.de/en/research/research-and-transfer-profile/research-project/datipilot-sprint-data4quantum-datenvorverarbeitungen-fuer-quantentechnologien-tp-a/#overview"><img src="docs/logos/data4quantum.png" height="30px" /></a>
<a href="https://robotik.dfki-bremen.de/de/forschung/projekte/quasa"><img src="docs/logos/quasa.png" height="30px" /></a>
