PYTHON ?= python
export MPLBACKEND = Agg

.PHONY: figures bulk topology correlations junctions test

figures: bulk topology correlations junctions

bulk:
	$(PYTHON) make_fig1_fig2.py

topology:
	$(PYTHON) rashba_wilson.py
	$(PYTHON) rashba_strip.py

correlations:
	$(PYTHON) plot_correlations.py
	$(PYTHON) plot_chi_convergence_correlators_SM.py

junctions:
	$(PYTHON) make_fig3_ac_and_cpr.py
	$(PYTHON) make_fig4_squid_ic_flux.py
	$(PYTHON) make_fig5_Shapiro.py

test:
	$(PYTHON) -m unittest discover -s tests -v
