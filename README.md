# singh-2001-buffet

Interactive visualizers, numerical experiments, and research notes revisiting J. P. Singh's 2001 paper on estimating transonic shock-induced buffet onset with an accelerated steady-state Navier-Stokes solver.

## Reference paper

J. P. Singh (2001), "Estimation of shock-induced buffet onset", *Acta Mechanica* 151(3-4), 245-253, National Aerospace Laboratories, Bangalore.
DOI: [10.1007/BF01246921](https://doi.org/10.1007/BF01246921) | PDF: [docs/paper/singh-2001-shock-buffet-onset.pdf](docs/paper/singh-2001-shock-buffet-onset.pdf)

## What is in this repo

- [docs/index.html](docs/index.html) - GitHub Pages landing page linking all interactive views.
- [docs/shock-buffet-explainer.html](docs/shock-buffet-explainer.html) - Interactive NACA 0012 shock-boundary-layer interaction simulator, pseudo-time convergence monitor replicating Figs. 1-7, interactive Fig. 8 buffet onset map, and solver walkthrough.
- [docs/buffet-hopf-lab.html](docs/buffet-hopf-lab.html) - Live in-browser 1D finite-volume transonic SBLI PDE laboratory running four solvers side by side on the same spatial residual (time-accurate unsteady RK5, accelerated steady RK5 + local time stepping + IRS + FAS multigrid, decoupled large-CFL implicit, and fully coupled large-CFL implicit), with a slider for cell stretching between the shock and the trailing edge.
- [docs/session-transcript.html](docs/session-transcript.html) - Self-contained HTML transcript of the original research session (rendered Markdown, KaTeX math, and embedded interactive labs). It is kept as a record; a note at the top lists four conclusions that were later corrected.
- [docs/paper/singh-2001-shock-buffet-onset.pdf](docs/paper/singh-2001-shock-buffet-onset.pdf) - Original 2001 *Acta Mechanica* paper PDF.
- [src/buffet_hopf_solver.py](src/buffet_hopf_solver.py) - Standalone Python reference implementation of the 1D finite-volume JST/RK5/LTS/IRS/multigrid PDE solver. It computes the onset tables used by the lab for 14 grids, and the CFL at which a coupled implicit solver stops seeing buffet (about a minute on 4 cores).
- [src/ns2d](src/ns2d/README.md) - 2D Navier-Stokes solver for the NACA 0012, written from the paper's description, and a comparison of buffet onset with and without local time stepping. The two agree within about 0.1° at Mach 0.725 and 0.2° at Mach 0.80. Its own limits are listed there.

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

### Tests

The tests check that the browser lab, the Python solver and the published onset tables agree. They need [Node](https://nodejs.org/) and take about a minute. GitHub Actions runs them on every push.

```bash
uv run --with numpy --with scipy --with pytest pytest tests
```

### Interactive web demos

Open `docs/index.html` directly in a browser, or serve locally:

```bash
python3 -m http.server -d docs 8000
```

To publish on GitHub Pages, set the repository's Pages source to **Deploy from a branch** -> `main` -> `/docs`.
