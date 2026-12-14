# DIFCO 1.00

**Differentiable Integrated Farm Co-design (DIFCO)** is a fully differentiable framework for jointly optimizing wind farm layout and active yaw control. It integrates three modules for power, cable length, and blade fatigue loads. The **power module** considers every pair of turbines and smoothly weights their wake interactions so that gradients propagate through the momentum-conserving calculation that combines overlapping wakes. The **cable-length module** uses a graph neural network to estimate the length of the minimum spanning tree connecting the turbines. The **blade-load module** uses a multilayer perceptron trained on rainflow-counted loads to predict blade-root damage-equivalent loads from local inflow and turbine operating conditions. Automatic differentiation through all three modules lets the optimizer adjust turbine positions and yaw settings together under cable and load constraints. In the manuscript benchmarks, optimizing more than 70,000 design variables took about 5 GPU hours with blade loads disabled and 36 GPU hours with them enabled.

## Install

From the repository root, run `python -m pip install .` with Python 3.10 or later. Use `python -m pip install -e ".[test]"` to edit the source and example configurations and run the acceptance checks. The same commands are available through `difco` and `python -m difco`.

### Compute device

**DIFCO uses the GPU by default when CUDA is available.** For large co-design runs such as Horns Rev, use a CUDA-enabled PyTorch installation to compute wake interactions and their gradients on the GPU. All examples use double precision. The default setting, `device: auto`, selects CUDA when PyTorch detects a compatible GPU and falls back to CPU otherwise.

Run `difco run horns-rev --show-config` to see the selected device before starting. Use `--device cuda` to require a GPU, `--device cuda:1` to select the second GPU, or `--device cpu` to use the CPU. The same values work in the YAML `device` field and the Python API, for example `run("toy-aep", device="cuda")`. Each run records its device in `settings.json`.

## Repository guide

```text
src/             Public Python API and command line; installed as difco
  farm.py        Shared evaluation and optimizer for either layout
  calibration.py Wake-coefficient sensitivity and calibration
  wake/          Analytical wake and electrical power model
  cable/         Differentiable cable estimators and exact MST
  loads/         Aerodynamics and fatigue calculations
  economics/     Fixed-life and variable-horizon LCOE
  core/          Physics settings, wind states, and quadrature
  geometry/      Wind coordinates, spacing, and site boundary
  postpro/       Numerical input and output
configs/         Example configurations, full Horns Rev settings and shared defaults
data/            Farm layouts and boundaries, wind roses, V80 and LES inputs
models/          Pretrained cable_length/ and del/ models
examples/        Five short Python scripts and example acceptance tests
```

## Input data

Choose a farm and a wind rose independently. Coordinates are east–north in metres. Wind directions specify where the wind comes from, measured clockwise from north. Turbulence intensity (TI) is a fraction.

| Farm ID | Coordinates and boundary |
|---|---|
| `toy_4x5` | Four rows of five V80 turbines. Adjacent columns are 560 m apart. Each row adds 68 m east and 556 m north. Its site is the convex hull of the initial outer turbines. |
| `horns_rev` | 80 V80 turbines at Horns Rev 1. The site polygon follows the convex hull of the original centres in the local coordinate system. |

Each directory in `data/farm_layout/` contains `layout.csv` (`turbine_id,x_m,y_m`) and `site.csv` (`vertex_id,x_m,y_m`, counter-clockwise). Custom layout and boundary paths can be supplied together through `--layout` and `--site`.

Four wind roses are available in `data/wind_rose/`. The uniform roses, `uniform_36` and `uniform_360`, use 36 and 360 equally spaced directions starting at 0°, with one operating state per direction at 8 m/s and TI 0.077. The measured-climate roses, `realistic_36` and `realistic_360`, use 36 and 360 directions and contain 89 and 900 operating states, respectively.

All six CSV files are in `data/wind_rose/`. The `_one_speed.csv` files contain the uniform operating states. The `_three_speed.csv` files contain the realistic operating states prepared using three representative speeds per direction and the V80 power curve. Only speeds that produce power are retained. The two `_weibull_sectors.csv` files give the underlying speed distribution for each direction. The 36-direction climate comes from 1999–2000 Horns Rev mast measurements extrapolated to 70 m. Interpolation gives the 360-direction climate used in Section 6.3.

Custom state CSVs require `state_id,direction_from_deg,speed_mps,probability,turbulence_intensity`. An optional `reference_power_mw` gives the isolated-turbine electrical reference. Supply them with `--wind FILE.csv`. To generate states from sector statistics using the selected turbine power curve, use `--wind @wind_rose/realistic_36_weibull_sectors.csv --set wind_format=weibull`. Paths beginning with `@` address bundled data. Relative input paths in custom YAML files are resolved beside that file.

`data/calibration/les.csv` contains only LES directional efficiencies and wind directions for the 67 calibration observations. The [V80 turbine file](data/reference_turbines/vestas_v80.yaml) contains the blade geometry, operating curves and structural inputs. Edit this file in an editable installation, or set `turbine: my_turbine.yaml` in a case configuration to use a copy. The DEL network reads the selected operating schedule and uses weights and scaling parameters from `models/del/model.pt`. To study how changes to blade-root structural properties affect fatigue, select `--load-model analytical`. See [Vestas V80 data provenance](#data-sources-for-the-vestas-v80-example) for the input sources.

## Run the examples

Each row links to a runnable Python script and its YAML settings. The CLI and scripts call the same public API. **Calibration and optimization default to 400 updates.** The walkthrough commands below use short runs. Remove `--updates` for the default budget. Section 6.3 of the paper used 600 updates, 360 realistic directions and smooth MST.

| Example | Command | What it computes |
|---|---|---|
| 1. [Single prediction](examples/01_single_prediction.py) · [config](configs/single-prediction.yaml) | `difco run single-prediction` | AEP by turbine and for the farm at the initial 4 × 5 coordinates, zero yaw, and 36 equally likely wind directions. |
| 2. [Parameter tuning](examples/02_wake_parameter_tuning.py) · [config](configs/calibration.yaml) | `difco run calibration --updates 1` | Rank 16 wake coefficients against 67 Horns Rev LES efficiencies. Fit the five most sensitive with bounded Adam. |
| 3. [Toy co-design](examples/03_toy_aep_co_design.py) · [config](configs/toy-aep.yaml) | `difco run toy-aep --updates 2` | Maximize AEP on the same farm and wind rose as the single prediction example. The site, minimum spacing and yaw bounds apply. Cable and load calculations are disabled. |
| 4. [Horns-Rev AEP capped](examples/04_horns_rev_aep_capped.py) · [config](configs/horns-rev-capped.yaml) | `difco run horns-rev-capped --updates 2` | Maximize AEP on 80 turbines with 36 realistic directions. Cap cable length at its initial value and each turbine’s annual combined DEL at the initial farm maximum. |
| 5. [Horns-Rev LCOE variable](examples/05_horns_rev_lcoe_variable.py) · [config](configs/horns-rev-lcoe.yaml) | `difco run horns-rev-lcoe --updates 2` | Minimize screening LCOE on the same 80 turbines and wind climate. Cable length enters capital cost, and turbine DEL affects capital recovery. Both explicit caps are off. |

After installation, `python examples/03_toy_aep_co_design.py` runs the full update budget in its YAML configuration. Use the CLI commands above for a short run. For the Python API:

```python
from difco import resolve, run

settings = resolve("toy-aep", farm="toy_4x5", wind_rose="realistic_36",
                   task="layout-only", load_cap="100%", cable_cap="off", updates=2)
folder = run("toy-aep", **settings)
```

## Results

Running an example creates `results/` in the DIFCO project root and saves all files for that run directly in a subfolder with the same name as its numbered Python script (without the `.py` extension). The CLI prints the full path, and the Python API returns it. If the folder already exists, a repeat run creates a numbered sibling such as `results/03_toy_aep_co_design-2/`. Use `--output PATH` to choose a different parent directory. With a standalone installation outside a DIFCO checkout, the default is `results/` in the current working directory.

| Example | First run folder | What to look for |
|---|---|---|
| 1. Single prediction | `results/01_single_prediction/` | Farm and per-turbine AEP for the supplied layout at zero yaw. The history contains only the baseline (update 0). |
| 2. Parameter tuning | `results/02_wake_parameter_tuning/` | Sensitivities of the 16 candidate coefficients, the five selected for tuning, fitted coefficient values, and the change in error against the LES observations. |
| 3. Toy co-design | `results/03_toy_aep_co_design/` | Final turbine coordinates and state-dependent yaw, farm and turbine AEP, and the spacing and site-boundary residuals. |
| 4. Horns-Rev AEP capped | `results/04_horns_rev_aep_capped/` | AEP, final layout and yaw, estimated and exact MST cable lengths, per-turbine combined DEL, and any cable or load cap exceedance. |
| 5. Horns-Rev LCOE variable | `results/05_horns_rev_lcoe_variable/` | Variable-horizon LCOE in USD/MWh (`objective` in the summary), AEP, cable length and per-turbine combined DEL for the final design. |

Every case writes `settings.json` (resolved inputs and options), `history.csv` (baseline and subsequent updates), and `summary.json` (final metrics). The four farm cases also write `layout.csv` (turbine ID and east–north coordinates in metres), `yaw.csv` (yaw in degrees and radians for each turbine and wind state), and `turbines.csv` (annual energy in MWh and, when loads are active, annual combined DEL in MPa). For AEP runs, read `aep_mwh` for positive farm energy. The optimizer records negative AEP as its minimization objective. For optimized layouts, check the constraint residuals in `summary.json` before interpreting a short run as a feasible design.

Calibration writes two additional files. `sensitivities.json` gives the signed sensitivity of each candidate, and `coefficients.json` contains the full coefficient set for reuse with `--coefficients results/02_wake_parameter_tuning/coefficients.json`. The `selected` field in `summary.json` names the five tuned coefficients.

## Change the design problem

The general `difco run horns-rev` command uses the full 360-direction Horns Rev climate. Add `--quick` to use 36 directions and two updates.

Select either `--farm toy_4x5` or `--farm horns_rev`, and independently select `--wind-rose uniform_36`, `uniform_360`, `realistic_36`, or `realistic_360`. Each farm loads its own convex boundary. All four roses work with either farm. Vertical inflow is independently selectable with `--inflow uniform` or `--inflow power-law`. See the [Input data](#input-data) for units, conventions and external CSV inputs.

```sh
difco run toy-aep --farm horns_rev --wind-rose uniform_36 --task yaw-only --updates 2
difco run horns-rev-capped --objective aep --load-cap 100% --cable-cap off --show-config
difco run horns-rev-lcoe --wind-rose realistic_360 --cable-model smooth-mst --updates 600 --show-config
```

- **Task and objective.** Choose `layout-only`, `yaw-only`, or `co-design`. Layout-only keeps yaw at zero. Yaw-only freezes the supplied coordinates. Objectives are `aep`, `fixed-life-lcoe`, and `screening-lcoe`. Presets S0–S5 select forward evaluation, AEP, cable-capped AEP, cable- and load-capped AEP, fixed-life LCOE, and variable-horizon LCOE, respectively.
- **Independent caps.** Set either cap to `off`, a baseline percentage, or an absolute value (metres for cable and MPa for combined DEL). DIFCO computes references for the chosen layout, climate and physics at zero yaw. A cable cap is independent of the cable cost in an LCOE objective.
- **Physics.** The farm examples use original wake coefficients, the V80 operating schedule, and power-law shear of 0.14. Use `--coefficients PATH` to apply the calibration runner’s coefficient file. The default cable estimator is the pretrained GNN. Exact MST is evaluated when cable is active. For active loads, `auto` uses the trained DEL network for the supported V80 setup and the analytical load model for uniform inflow, other shear, or custom coefficients. The DEL network was trained under fitted wake coefficients and fixed TSR. Its application to original coefficients and scheduled TSR is a model transfer.
- **Settings.** Use `--config FILE.yaml` to override an example, `--show-config` to inspect the resolved settings, and `--set KEY=VALUE` for individual YAML fields. Shared [farm defaults](configs/farm_defaults.yaml) include the 3D spacing, ±30° yaw bound, learning rates, update budget, penalties, batching, device and thread count. Override cost inputs through the `economics` mapping using the [economic settings](src/economics/config.py).

Run `python -m pytest examples` for the acceptance checks. Please cite DIFCO and the accompanying Applied Energy manuscript when using this software.

## Third-party data and attribution

The [MIT licence](LICENSE) applies to original DIFCO software. Supplied scientific data retain their source terms.

- **Horns Rev climate.** Hansen, Vasiljevic and Sørensen (2021), [Turbulence measurements from the Horns Rev mast](https://doi.org/10.11583/DTU.14381714). DIFCO includes derived 70 m directional sector statistics from 1999–2000 and their operating-state quadrature. The catalogue records [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original NetCDF global attribute records [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The project applies the non-commercial restriction to these derived climate inputs pending clarification from DTU.
- **Horns Rev geometry.** Original array coordinates derive from the [DTU PyWake Horns Rev example](https://gitlab.windenergy.dtu.dk/TOPFARM/PyWake/-/blob/f1c125eaf8384b0fc9ffa7db1c3a0e0eee8f1e61/py_wake/examples/data/hornsrev1.py), translated into local east–north metres. The full-site polygon is the convex hull of the turbine centres. The 20-turbine toy lattice uses five columns and four sheared rows, bounded by their convex hull.
- **LES observations.** The 67 wind-from directions and baseline farm efficiencies represent the Horns Rev LES of Porté-Agel, Wu and Chen (2013), [A numerical study of the effects of wind direction on turbine wakes and power losses in a large wind farm](https://doi.org/10.3390/en6105297). Values were extracted from the data associated with [Zong and Porté-Agel (2021)](https://doi.org/10.1016/j.renene.2021.02.059). The CSV supplies observations for calibration.
- **Economics.** The economic defaults follow [Harrison-Atlas et al. (2024)](https://doi.org/10.1038/s41560-024-01516-8) in source-reported USD. Screening load costs depend on the assumed fatigue exponent, retirement horizon, and baseline DEL.

### Data sources for the Vestas V80 example

DIFCO accepts user-supplied turbine data in its turbine YAML format. The examples in this repository use a research reconstruction of the Vestas V80–2 MW with the 70 m hub height used at Horns Rev. The sources below document the geometry, airfoil polars, operating curves and blade-root structural properties of this example turbine.

- **Turbine specifications and power.** Nominal turbine dimensions and precone come from the public Vestas V80 specification. The reference electrical power curve comes from the manufacturer's Mode 0 table at an air density of 1.225 kg/m³ (Vestas document 944406 V19, 22 July 2010). [V80 specifications](https://media.mwps.world/static/2020/10/vestas-specific-datav80.pdf) · [Mode 0 power table](https://www.scribd.com/document/552490597/944406-V19-General-Specification)
- **Blade geometry and operating schedules.** The zEPHYR benchmark supplies spanwise blade geometry, airfoil coordinates and the original rotor-speed and pitch schedules, based on the generic V80 of Churchfield (2012). DIFCO maps the geometry to normalized blade span. The active rotor-speed and pitch schedules were fitted with a blade-element momentum model using the Vestas power curve and published thrust and rotor-speed trends. [zEPHYR dataset, CC BY 4.0](https://doi.org/10.5281/zenodo.8306015) · [Hansen et al.](https://doi.org/10.1002/we.512) · [Moens et al.](https://doi.org/10.3389/fenrg.2022.881532)
- **Airfoil aerodynamics.** FFA-W3 lift and drag tables come from the high-Reynolds-number airfoil database. The NACA section curves were digitized from pages 171 and 175 of Abbott, von Doenhoff and Stivers (1945). [FFA airfoil dataset, CC BY 4.0](https://doi.org/10.5281/zenodo.17639964) · [NACA Report 824](https://ntrs.nasa.gov/citations/19930090976)
- **Structural inputs.** Cylindrical root sections and structural scaling assumptions draw on the NREL 5 MW reference turbine (NREL/TP-500-38060). The YAML identifies the resulting blade-root properties as surrogate estimates. [V80 turbine inputs](data/reference_turbines/vestas_v80.yaml)

Sandia National Laboratories supplied alternative RFOIL data considered during reconstruction. [Sandia licence notice](data/reference_turbines/SANDIA_OSO_LICENSE.txt)
