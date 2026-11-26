# Quaternionic Superconductivity

Calculations, numerical data and figures for *Quaternionic superconductivity links spinful pairing, topology, and charge-4e order*. The project contains the square-lattice Rashba model, a prescribed quartet vortex, finite-chain DMRG calculations, and Josephson and SQUID illustrations.

## Installation and reproduction

From the repository root, create the environment and run the numerical tests:

```bash
conda env create -f environment.yml
conda activate quaternion-sc
make test
```

Regenerate all nine manuscript figures (eleven PDF/PNG pairs) with:

```bash
make figures
```

This recomputes the bulk gap, Wilson loops, strip spectra, vortex and junction curves. For the two chain figures it reads the deposited TeNPy measurements from `DMRG/results/`. The commands below also run individually without Make. Rendered figures are in `Figures/`. Bulk, vortex, topology and junction tables are in `results/`. Poppler supplies the `pdftocairo` executable. Font and rendering libraries can affect pixel-level antialiasing across platforms.

## Figure map

| Manuscript | Calculation | Command | Output in `Figures/` (PDF and PNG) |
| --- | --- | --- | --- |
| Fig. 1 | Spinful BdG excitation gap | `python make_fig1_fig2.py --figure gap` | `fig1_bdg_gapmap_nt_hd` |
| Fig. 2 | Occupied-state Wilson loops | `python rashba_wilson.py` | `rashba_wilson` |
| Fig. 3 | Prescribed quartet vortex | `python make_fig1_fig2.py --figure vortex` | `fig2_Q_mag_nt_cb_hd`, `fig2_Q_phase_nt_cb_hd` |
| Fig. 4 | Local slopes and full-tail ratios | `python plot_correlations.py` | `fig_dmrg` |
| Fig. 5 | Prescribed current–phase relation and AC harmonics | `python make_fig3_ac_and_cpr.py` | `fig3_CPR_nt2_hd`, `josephson_ac` |
| Fig. 6 | Symmetric SQUID critical current | `python make_fig4_squid_ic_flux.py` | `squid_harmonics` |
| Fig. 7 | Integer and half-integer Shapiro voltage positions | `python make_fig5_Shapiro.py` | `fig5_Shapiro_steps_nt` |
| Fig. 8 | Open-strip spectra and projected bulk gap | `python rashba_strip.py` | `rashba_strip` |
| Fig. 9 | Bond-dimension dependence of chain correlators | `python plot_chi_convergence_correlators_SM.py` | `fig_chi_convergence_corr_U4.0_L80_dmrg_quartet` |

## Bulk and edge calculations

`rashba_model.py` defines the spinful Bogoliubov–de Gennes Hamiltonian in the Kramers-hole basis. All three Rashba calculations use hopping units $t=1$, lattice spacing $a=1$, chemical potential $\mu/t=-2$, Rashba coupling $\alpha/t=0.6$ and singlet amplitude $\Delta_s/t=0.25$.

- The $501\times501$ mesh gives minimum excitation energies $0.20305822t$ and $0.15000000t$ for $\Delta_t/t=0.35$ and $0.80$, respectively.
- The Wilson loops traverse the periodic $k_x$ direction for $0\le k_y\le\pi$. The occupied-state crossing parities are $\nu=0$ and $\nu=1$, respectively. `results/rashba/` contains the refined gaps, eigenphases and convergence diagnostics.
- The spectra use $N_y=80$ rows with open boundaries along $y$. The common colour scale measures probability in the outer six rows at each edge, summed over the two edges. Grey lines give the projected bulk-gap boundaries. The same command writes the width dependence and projected edge velocities.

Figure 3 uses the prescribed profile $|Q|=0.42\tanh[r/(8\sqrt{2})]$ and the polar angle around the vortex centre on a $256\times256$ grid.

## Chain calculations

The main comparison uses $L=80$, $N=160$, $U/t=4$, $t_\perp/t=0.6$, $\mu/t=-1.2$ and $J_p=0$. `DMRG/results/` holds the central-reference correlators, available run logs and structure-factor tables. The seven-point log–log fits in Fig. 4 use common window centres $r=5,\ldots,10$. In the tail-ratio panel, open symbols at $r_0=16,17$ mark separations where at least one channel falls below the pointwise cutoff. The absolute ratio uses the operator normalizations in the driver.

Print the slopes, restricted tail ratios and exponential versus power-law fit residuals:

```bash
python DMRG/slopes.py
```

To run the central-reference calculations at the three production bond dimensions, dispatch one parameter point per MPI rank. The output directory below keeps the new run separate from the deposited inputs.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mpiexec -n 3 python DMRG/run_dmrg_quartet_mpi.py \
  --Ls 80 --Us 4.0 --chis 800,1000,1200 \
  --t 1.0 --t_perp 0.6 --mu -1.2 --conserve N --N_target 160 \
  --out_dir runs/central --out_prefix dmrg_quartet
```

For the origin-averaged analysis, the signed correlator at separation $r$ is averaged over all $L-r$ rung pairs before taking its magnitude. Run one chain with:

```bash
python DMRG/average_rungs.py 32 384 runs/L32_chi384.csv
```

`DMRG/results/origin_averages.csv` contains the six deposited runs. To regenerate the complete table, run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python DMRG/average_rungs.py --all runs/origin_averages.csv
```

The external infinite-chain comparison uses a CSV excerpt from Soldini, Fischer and Neupert. Its source, operator convention and CC BY 4.0 attribution are recorded in [DMRG/benchmarks/README.md](DMRG/benchmarks/README.md).

## Junction calculations

The current–phase relation uses $I(\phi)=I_1\sin\phi+I_2\sin2\phi$. The AC panel plots the two normalized harmonics against $\omega_Jt$. The SQUID calculation maximizes the two-junction current over the common phase at each applied flux. The harmonic amplitudes are prescribed. The Shapiro panel gives voltage positions in units of $hf/(2e)$.

## Citation and licence

Please cite the associated manuscript when using these calculations and acknowledge TeNPy when using the DMRG implementation. The repository code is released under the [MIT licence](LICENSE). The published comparison data carry the separate attribution in [DMRG/benchmarks/README.md](DMRG/benchmarks/README.md).
