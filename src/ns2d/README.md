# Does local time stepping move the 2D buffet onset angle?

The paper finds buffet onset with a steady solver that gives every cell its own time step. That shortcut keeps the steady states, but it could in principle change the angle at which they become unstable. This folder tests that on the NACA 0012 at Re = 10 million, with a 2D solver written from the description in the paper.

The two methods share everything except how they march. *Local time stepping* advances each cell with its own step, as the paper does. *True time* advances every cell on the same physical clock.

## Result

The shortcut barely matters: it moves onset by 0 to 0.1° at Mach 0.725 and about 0.2° in the one case at Mach 0.80. Each range runs from the last angle where the oscillation died away to the first where it kept going.

| Mach | Grid | Local time stepping | True time |
|---|---|---|---|
| 0.725 | fine at trailing edge | 4.95–5.0° | 4.95–5.0° |
| 0.725 | fine near shock | 4.6–4.7° | 4.6–4.7° |
| 0.725 | even spacing | 4.7–4.8° | 4.8–4.9° |
| 0.725 | coarse at trailing edge | 4.6–4.7° | 4.7–4.8° |
| 0.80 | fine at trailing edge | 2.6–2.7° | 2.8–2.9° |

- Local time stepping gave the same onset or a slightly lower one, never a higher one. It does not explain why the paper's 4.8° at Mach 0.725 is above the wind tunnel's 4.1° or so.
- The grid moved onset by about 0.3°, more than local time stepping did.
- A small wobble is not always buffet. On the grid that is coarse at the trailing edge, at 4.5°, lift kept wobbling by ±0.0015 with local time stepping and multigrid, and at 4.6° it was still fading slowly at ±0.001 when the run ended. At 4.5° the wobble died out in true time, and also with multigrid switched off. The paper's oscillation at 4.8° is about that size, which does not show that it has the same cause.
- Runs of a few hundred cycles can mislead. At 4.95° the flow settles in the end, but lift was still swinging by ±0.004 between cycles 200 and 400.

[results.csv](results.csv) holds the runs behind the table. The `swing` columns are half the peak-to-peak lift over the second, third and last quarters of each run.

## Limits

These onset angles are not a confirmation of the paper's. The comparison between the two methods is the useful part.

| Mach | Angle | Lift here | Lift in the paper |
|---|---|---|---|
| 0.725 | 3.5° | 0.586 | 0.543 |
| 0.725 | 4.5° | 0.709 | about 0.66 |
| 0.775 | 2.5° | 0.476 | 0.431 |
| 0.80 | 1.4° | 0.299 | 0.264 |

- **Lift is 7–13% above the paper's.** The cause is unknown.
- **The shock sits too far back.** At Mach 0.726 and 3.91° it is near x = 0.44, against 0.30–0.35 in the wind tunnel (NASA TP-2485, Fig. 18f; no wall correction applied).
- **Onset is late at higher Mach.** It is 3.3–3.6° at Mach 0.775 (local time stepping only) against the paper's 2.9°, and 2.6–2.7° at Mach 0.80 against 1.6°. The agreement at Mach 0.725 may be partly luck.
- **The paper does not give its surface spacing,** so none of these grids is known to match it.
- **The true-time runs use 30 inner cycles per step.** Repeating two close calls with more gave the same verdicts: 4.95° and 5.0° on the first grid with 100, and 4.8° on the evenly spaced grid with 80. A smaller time step was tried only at 5.0° on the first grid.
- **Steady states depend on history.** On the first grid at 4.7°, lift settled at values from 0.716 to 0.726 depending on the starting flow.

## Running it

Needs [uv](https://docs.astral.sh/uv/) and g++. It takes about 40 minutes on 4 cores, and it overwrites `results.csv`.

```bash
./src/ns2d/run_onset.py
```

- [ns2d.cpp](ns2d.cpp) is the solver.
- [grid.py](grid.py) makes the four 321×65 grids, so they are not stored here.
- [run_onset.py](run_onset.py) builds both and reruns the first table. The other checks on this page were separate runs of the same solver.
