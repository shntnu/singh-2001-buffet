# singh-2001-buffet

Interactive visualizers, numerical experiments, and research notes revisiting J. P. Singh's 2001 paper on estimating transonic shock-induced buffet onset with an accelerated steady-state Navier-Stokes solver.

## Reference paper

J. P. Singh (2001), "Estimation of shock-induced buffet onset", *Acta Mechanica* 151(3-4), 245-253, National Aerospace Laboratories, Bangalore.
DOI: [10.1007/BF01246921](https://doi.org/10.1007/BF01246921) | PDF: [docs/paper/singh-2001-shock-buffet-onset.pdf](docs/paper/singh-2001-shock-buffet-onset.pdf)

## What is in this repo

- [docs/index.html](docs/index.html) - GitHub Pages landing page linking all interactive views.
- [docs/shock-buffet-explainer.html](docs/shock-buffet-explainer.html) - Interactive NACA 0012 shock-boundary-layer interaction simulator, pseudo-time convergence monitor replicating Figs. 1-7, interactive Fig. 8 buffet onset map, and solver walkthrough.
- [docs/buffet-hopf-lab.html](docs/buffet-hopf-lab.html) - Live in-browser 1D finite-volume transonic SBLI PDE laboratory running three solvers side by side on the same spatial residual (time-accurate unsteady RK5, accelerated steady RK5 + local time stepping + IRS + FAS multigrid, and decoupled large-CFL implicit steady).
- [docs/session-transcript.html](docs/session-transcript.html) - Self-contained HTML transcript of the original research session (rendered Markdown, KaTeX math, and embedded interactive labs).
- [docs/paper/singh-2001-shock-buffet-onset.pdf](docs/paper/singh-2001-shock-buffet-onset.pdf) - Original 2001 *Acta Mechanica* paper PDF.
- [src/buffet_hopf_solver.py](src/buffet_hopf_solver.py) - Standalone Python reference implementation of the 1D finite-volume JST/RK5/LTS/IRS/multigrid PDE solver and eigenvalue comparison across smooth C-grid vs. harshly stretched grids.

## Running locally

### Python solver

Requires [uv](https://docs.astral.sh/uv/):

```bash
./src/buffet_hopf_solver.py
```

Or explicitly:

```bash
uv run --with numpy --with scipy python3 src/buffet_hopf_solver.py
```

### Interactive web demos

Open `docs/index.html` directly in a browser, or serve locally:

```bash
python3 -m http.server -d docs 8000
```

To publish on GitHub Pages, set the repository's Pages source to **Deploy from a branch** -> `main` -> `/docs`.
