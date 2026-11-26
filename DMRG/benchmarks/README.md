# Infinite-chain correlation benchmark

`soldini_bare_correlations.csv` contains the bare interorbital pair and local quartet correlations published by Martina O. Soldini, Mark H. Fischer and Titus Neupert for Fig. A7 of *Charge-4e superconductivity in a Hubbard model*, Phys. Rev. B **109**, 214509 (2024). [Paper](https://doi.org/10.1103/PhysRevB.109.214509) · [Source data and code](https://doi.org/10.6084/m9.figshare.25663788)

The CSV selects distances 2–13 from the deposited `FigA7_BareCorrelations_chi_700.pkl`. Its final two columns give the signed values of `corr2_1[700][r]` and `corr4[700][r]`. The quartet point has `(delta, t, V/U) = (-0.5, 0.6, 0.2)` and the charge-density-wave point has `(0, 1, 0.2)`, in units of `-mu = 1`. The source interorbital pair operator contains a single spin component. The open-chain calculation uses an interorbital singlet and includes rung hopping.

The original data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The excerpt selects two phases and twelve distances and converts those arrays to CSV.
