# DIFCO 1.00

**Differentiable Integrated Farm Co-design (DIFCO)** is a fully differentiable framework for jointly optimizing wind farm layout and active yaw control. It integrates three modules for power, cable length, and blade fatigue loads. The **power module** considers every pair of turbines and smoothly weights their wake interactions so that gradients propagate through the momentum-conserving calculation that combines overlapping wakes. The **cable-length module** uses a graph neural network to estimate the length of the minimum spanning tree connecting the turbines. The **blade-load module** uses a multilayer perceptron trained on rainflow-counted loads to predict blade-root damage-equivalent loads from local inflow and turbine operating conditions. Automatic differentiation through all three modules lets the optimizer adjust turbine positions and yaw settings together under cable and load constraints. In the manuscript benchmarks, optimizing more than 70,000 design variables took about 5 GPU hours with blade loads disabled and 36 GPU hours with them enabled.

## Install

Install DIFCO with Python 3.10 or later by running `python -m pip install .` from the repository root. The examples below use the `difco` command. You can also invoke it as `python -m difco` with the same arguments. DIFCO uses the GPU by default and automatically falls back to the CPU if PyTorch cannot access a CUDA-capable GPU.

## Run the examples

Start by predicting how much energy the 4 × 5 farm produces at its initial layout and zero yaw.

```sh
difco run single-prediction
```

The prediction averages over 36 equally likely wind directions. The command prints the path to `results/01_single_prediction/`. Open `summary.json` and read `aep_mwh` for the farm’s annual energy production (AEP) in MWh. Open `turbines.csv` to see how much each turbine contributes.

Once you have a baseline prediction, Example 2 shows how to tune the wake model against observations. Calibration is optional. Example 3 uses the original coefficients to optimize layout and yaw on the same 4 × 5 farm. Examples 4 and 5 take co-design to Horns Rev, first treating cable length and blade loads as limits, then accounting for their cost.

| Example | Command | What it computes |
|---|---|---|
| 1. [Single prediction](examples/01_single_prediction.py) · [config](configs/single-prediction.yaml) | `difco run single-prediction` | Baseline AEP for the farm and for each turbine at the supplied coordinates and zero yaw. |
| 2. [Parameter tuning](examples/02_wake_parameter_tuning.py) · [config](configs/calibration.yaml) | `difco run calibration --updates 1` | Ranks 16 wake coefficients by their influence on the error against 67 Horns Rev large-eddy simulation (LES) observations. Fits the five most sensitive coefficients with bounded Adam. |
| 3. [Toy co-design](examples/03_toy_aep_co_design.py) · [config](configs/toy-aep.yaml) | `difco run toy-aep --updates 2` | Maximizes AEP subject to the site boundary, minimum turbine spacing and yaw bounds. Cable and load calculations are disabled. |
| 4. [Horns-Rev AEP capped](examples/04_horns_rev_aep_capped.py) · [config](configs/horns-rev-capped.yaml) | `difco run horns-rev-capped --updates 2` | Maximizes AEP for 80 turbines and 36 realistic wind directions. Cable length is capped at its initial value. Each turbine’s annual combined damage-equivalent load (DEL) is capped at the highest turbine DEL in the initial farm. |
| 5. [Horns-Rev LCOE variable](examples/05_horns_rev_lcoe_variable.py) · [config](configs/horns-rev-lcoe.yaml) | `difco run horns-rev-lcoe --updates 2` | Minimizes variable-life levelized cost of energy (LCOE). Cable length affects capital cost, and blade fatigue affects the period over which that cost is recovered. Both explicit caps are off. |

**Calibration and optimization default to 400 updates.** The table uses one or two updates so you can try the workflow. Remove `--updates` for the configured budget, or run the linked Python script directly, for example `python examples/03_toy_aep_co_design.py`.

## Results

Each run creates a case folder under `results/` in the project root, for example `results/03_toy_aep_co_design/`. The CLI prints its path. Repeat runs get a numbered suffix such as `-2`. Outside a checkout, DIFCO writes to `results/` in the current directory. Use `--output PATH` to choose another location.

Open `summary.json` for final metrics and constraint residuals, `history.csv` to compare updates with the baseline, and `settings.json` for the settings used. Farm runs also write turbine positions to `layout.csv`, yaw angles to `yaw.csv`, and per-turbine energy and any computed loads to `turbines.csv`. Calibration writes the coefficient sensitivities to `sensitivities.json` and the fitted wake coefficients to `coefficients.json`.

## Change the design problem

This Horns Rev example maximizes AEP with a blade-load cap and unrestricted cable length.

```sh
difco run horns-rev-capped --task co-design --objective aep --load-cap 100% --cable-cap off --updates 2
```

### Tasks, objectives and caps

Choose the design variables with `--task` (`layout-only`, `yaw-only` or `co-design`). Use `--objective aep` to maximize annual energy, or minimize energy cost with `--objective fixed-life-lcoe` or `--objective variable-life-lcoe`. Fixed-life LCOE uses a common project life. Variable-life LCOE adjusts each turbine’s cost-recovery period according to its blade fatigue load.

Set `--cable-cap` and `--load-cap` independently to `off`, a percentage of the initial zero-yaw baseline, or an absolute limit in metres or MPa, respectively. In the example above, `--load-cap 100%` limits each turbine’s annual combined DEL to the highest turbine DEL in the initial farm.

### Inputs and wake coefficients

Pair any bundled layout (`--farm`) with any [wind rose](#wind-rose) (`--wind-rose`). Select the vertical profile separately with `--inflow uniform` or `--inflow power-law`.

To repeat the single prediction with the coefficients fitted in Example 2, run this command from the project root.

```sh
difco run single-prediction --coefficients results/02_wake_parameter_tuning/coefficients.json
```

### Convection velocity

Run `difco run single-prediction --set convection_iterations=null` to
use Eq. (29). The same option works for calibration and co-design.
The default of two inner updates reproduces the original calculations.
Use `--set convection_iterations=100` for a long fixed iteration and
check convergence before treating it as a reference.

For fixed source wakes, the Gaussian moments $\mathcal M_1$ and
$\mathcal M_2$ in Eq. (27) remain constant during the inner solve.
At convergence both velocities in Eq. (28) equal $U_c$. Multiplying
by $U_c$ gives $U_c^2-U_\infty U_c+\mathcal M_2/\mathcal M_1=0$.
The larger root approaches the ambient speed as the wakes vanish.

$$
U_c=\frac{U_\infty+\sqrt{U_\infty^2-4\mathcal M_2/\mathcal M_1}}{2}
\tag{29}
$$

The analytical solver returns the ambient speed for an empty wake
and rejects a negative discriminant beyond roundoff. Gradients require
a strictly positive discriminant. The outer wake updates are unchanged.

### Configure and run a case

Use `--config FILE.yaml` to load a configuration and `--set KEY=VALUE` to change one setting. The [farm configuration](configs/farm_defaults.yaml) lists the solver options and [economic parameters](src/economics/config.py). This command shows the settings for variable-life LCOE with 360 wind directions and the smooth MST cable model.

```sh
difco run horns-rev-lcoe --wind-rose realistic_360 --cable-model smooth-mst --updates 600 --show-config
```

In Python, pass the same options to `run`. This example keeps the toy farm layout fixed and optimizes yaw.

```python
from difco import run

folder = run("toy-aep", task="yaw-only", updates=2)
```

### Optional final audit

Farm runs finish after saving the solver results by default (`audit: false`). Add `--audit` to evaluate the final layout and yaw settings with the exact minimum spanning tree and analytical blade loads using continuous rainflow counting. The run saves the cable length in metres and each turbine’s annual combined, flapwise and edgewise DELs in MPa to `audit.json`.

```sh
difco run toy-aep --updates 2 --audit
```

### Compute device

To check which device DIFCO selected, run `difco run single-prediction --show-config`. Use `--device cpu` or `--device cuda` to choose explicitly, or `--device cuda:1` to select the second GPU.

## Input data

### Farm layout and boundary

Each farm in `data/farm_layout/` has a `layout.csv` with columns `turbine_id,x_m,y_m` and a `site.csv` with columns `vertex_id,x_m,y_m`. Coordinates are in local east–north metres, and boundary vertices are listed counter-clockwise. To use your own farm, supply both `--layout` and `--site`.

The two bundled layouts are `toy_4x5`, a sheared lattice with four rows of five turbines, and `horns_rev`, the 80-turbine Horns Rev 1 array. In both layouts, the outer turbine centres define the convex site boundary.

### Wind rose

Wind directions specify where the wind comes from, measured clockwise from north. The `uniform_36` and `uniform_360` roses use equally spaced directions starting at 0°. Each direction has one state at 8 m/s with turbulence intensity (TI) of 0.077. These are the `_one_speed.csv` files in `data/wind_rose/`.

The `realistic_36` rose comes from 1999–2000 Horns Rev mast measurements extrapolated to 70 m. Interpolating the measured climate gives `realistic_360`. For each rose, the `_weibull_sectors.csv` file describes the speed distribution by direction. The `_three_speed.csv` file contains the operating states derived using three representative speeds per direction and the V80 power curve. Retaining power-producing states gives 89 states for 36 directions and 900 for 360 directions.

To supply operating states directly, pass `--wind FILE.csv` with columns `state_id,direction_from_deg,speed_mps,probability,turbulence_intensity`. Enter TI as a fraction. The optional `reference_power_mw` column gives the isolated-turbine electrical reference. To generate operating states from sector statistics with your chosen turbine power curve, use `--wind @wind_rose/realistic_36_weibull_sectors.csv --set wind_format=weibull`. The `@` prefix refers to bundled data. Relative input paths in a custom YAML file are resolved beside that file.

### Turbine data and calibration observations

DIFCO accepts turbine data in its turbine YAML format. The [Vestas V80 example file](data/reference_turbines/vestas_v80.yaml) provides blade geometry, operating curves and structural inputs. To use another turbine, set `turbine: my_turbine.yaml` in your case configuration. The [V80 data sources](#data-sources-for-the-vestas-v80-example) document how the example was reconstructed.

Wake calibration uses a separate observational input. The [LES dataset](data/calibration/les.csv) pairs each of the 67 observed wind directions with its Horns Rev farm efficiency.

## Repository guide

```text
src/             Public Python API and command line; installed as difco
  farm.py        Shared evaluation and optimizer for either layout
  calibration.py Wake-coefficient sensitivity and calibration
  wake/          Analytical wake and electrical power model
  cable/         Differentiable cable estimators and exact MST
  loads/         Aerodynamics and fatigue calculations
  economics/     Fixed-life and variable-life LCOE
  core/          Physics settings, wind states, and quadrature
  geometry/      Wind coordinates, spacing, and site boundary
  postpro/       Numerical input and output
configs/         Example configurations, full Horns Rev settings and shared defaults
data/            Farm layouts and boundaries, wind roses, V80 and LES inputs
models/          Pretrained cable_length/ and del/ models
examples/        Five short Python scripts and example acceptance tests
```

To edit the source or bundled configurations, install with `python -m pip install -e ".[test]"` from the repository root. Run `python -m pytest examples` to check the installed package against the examples.

## Citation

If you use DIFCO in your research, please cite the accompanying paper by Haohua Zong and Fernando Porté-Agel, “A fully differentiable wind farm co-design framework integrating power, cabling and blade loads,” *Applied Energy* (in review).

## Third-party data and attribution

The [MIT licence](LICENSE) applies to original DIFCO software. The bundled datasets retain the terms of their respective sources, listed below.

- **Horns Rev climate.** Hansen, Vasiljevic and Sørensen (2021), [Turbulence measurements from the Horns Rev mast](https://doi.org/10.11583/DTU.14381714). DIFCO includes derived 70 m directional sector statistics from 1999–2000 and their operating-state quadrature. The catalogue records [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original NetCDF global attribute records [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The project applies the non-commercial restriction to these derived climate inputs pending clarification from DTU.
- **Horns Rev geometry.** Original array coordinates derive from the [DTU PyWake Horns Rev example](https://gitlab.windenergy.dtu.dk/TOPFARM/PyWake/-/blob/f1c125eaf8384b0fc9ffa7db1c3a0e0eee8f1e61/py_wake/examples/data/hornsrev1.py), translated into local east–north metres. The full-site polygon is the convex hull of the turbine centres. The 20-turbine toy lattice uses five columns and four sheared rows, bounded by their convex hull.
- **LES observations.** The 67 wind-from directions and baseline farm efficiencies represent the Horns Rev LES of Porté-Agel, Wu and Chen (2013), [A numerical study of the effects of wind direction on turbine wakes and power losses in a large wind farm](https://doi.org/10.3390/en6105297). Values were extracted from the data associated with [Zong and Porté-Agel (2021)](https://doi.org/10.1016/j.renene.2021.02.059). The CSV supplies observations for calibration.
- **Economics.** The economic defaults follow Harrison-Atlas et al. (2024) in source-reported USD. Variable-life LCOE uses the assumed fatigue exponent, design life and baseline DEL. [Economic data source](https://doi.org/10.1038/s41560-024-01516-8)

### Data sources for the Vestas V80 example

DIFCO accepts user-supplied turbine data in its turbine YAML format. The examples in this repository use a research reconstruction of the Vestas V80–2 MW with the 70 m hub height used at Horns Rev. The sources below document the geometry, airfoil polars, operating curves and blade-root structural properties of this example turbine.

- **Turbine specifications and power.** Nominal turbine dimensions and precone come from the public Vestas V80 specification. The reference electrical power curve comes from the manufacturer's Mode 0 table at an air density of 1.225 kg/m³ (Vestas document 944406 V19, 22 July 2010). [V80 specifications](https://media.mwps.world/static/2020/10/vestas-specific-datav80.pdf) · [Mode 0 power table](https://www.scribd.com/document/552490597/944406-V19-General-Specification)
- **Blade geometry and operating schedules.** The zEPHYR benchmark supplies spanwise blade geometry, airfoil coordinates and the original rotor-speed and pitch schedules, based on the generic V80 of Churchfield (2012). DIFCO maps the geometry to normalized blade span. The active rotor-speed and pitch schedules were fitted with a blade-element momentum model using the Vestas power curve and published thrust and rotor-speed trends. [zEPHYR dataset, CC BY 4.0](https://doi.org/10.5281/zenodo.8306015) · [Hansen et al.](https://doi.org/10.1002/we.512) · [Moens et al.](https://doi.org/10.3389/fenrg.2022.881532)
- **Airfoil aerodynamics.** FFA-W3 lift and drag tables come from the high-Reynolds-number airfoil database. The NACA section curves were digitized from pages 171 and 175 of Abbott, von Doenhoff and Stivers (1945). [FFA airfoil dataset, CC BY 4.0](https://doi.org/10.5281/zenodo.17639964) · [NACA Report 824](https://ntrs.nasa.gov/citations/19930090976)
- **Structural inputs.** Cylindrical root sections and structural scaling assumptions draw on the NREL 5 MW reference turbine (NREL/TP-500-38060). The YAML identifies the resulting blade-root properties as surrogate estimates. [V80 turbine inputs](data/reference_turbines/vestas_v80.yaml)

Sandia National Laboratories supplied alternative RFOIL data considered during reconstruction. [Sandia licence notice](data/reference_turbines/SANDIA_OSO_LICENSE.txt)
