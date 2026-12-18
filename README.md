# Reference mass-balance model for Jostedalsbreen

A gridded glacier surface mass-balance model for the Jostedalsbreen ice cap in
Norway. It runs on a 1 km grid with daily temperature and precipitation
(seNorge for the historical period, or climate-model data for future
scenarios), and produces winter, summer and annual mass balance for each
glacier, as well as monthly mass-balance grids.

The default setup is a *reference* surface mass balance (SMB) simulation: the
glacier mask and surface elevation are kept constant through the whole run.

## How it works

For every day of the simulation, the model:

1. **Reads the climate.** Daily temperature and precipitation are loaded for
each grid cell and cached as NumPy files (`temp\_prec\_data/`).
2. **Corrects the climate.** Temperature and precipitation are adjusted for
elevation (lapse rates) and bias. The bias corrections can be single global
values or calibrated grids (`parameters/`).
3. **Calculates accumulation.** Precipitation falls as snow below a threshold
temperature and as rain above it, with a gradual transition in between.
4. **Calculates melt.** Melt uses a temperature-index (degree-day) approach,
classical temperature-index with separate melt factors for snow and ice or enhanced temperature index approach using solar radiation. 
5. **Keeps track of the surface.** Snow builds up and melts away. When the
snow is gone, ice is exposed and melts faster.

At the end of each year the daily results are summed over each glacier's area
to give winter, summer and annual balance in metres water equivalent.
Monthly grids are saved as NetCDF files in the results folder.

## Code overview

|File|What it does|
|-|-|
|`run\_model.py`|Entry point. Holds the configuration, parameters and file paths, and starts a run.|
|`mb\_model.py`|The mass-balance model itself: the daily loop of accumulation and melt.|
|`get\_climate.py`|Loads and caches climate data, and applies the elevation and bias corrections.|
|`preprocessing.py`|Builds the model inputs: crops the DEM and makes glacier and catchment masks from outlines.|
|`postprocessing.py`|Turns daily results into glacier-wide balances and monthly grids.|
|`pot\_rad.py`|Calculates potential solar radiation from the DEM (used by the enhanced temperature-index variant).|
|`update\_glacier\_geometry.py`|Glacier geometry change with the delta-h method (work in progress).|
|`parameter\_optimization.py`|Monte Carlo parameter calibration (outdated, not used).|
|`grid\_reproject\_utm33\_32.py`|Standalone script to reproject grids from UTM33 to UTM32.|

## Input data

The `simulation\_data/JOB\_ref\_SMB/` folder holds the inputs for an historical reference mass balance simulation:

* `dem/`: the 1 km (and 100 m) elevation model of the area
* `fractions/`: how much of each grid cell belongs to each glacier and catchment
* `glacier\_id/`: the list of glaciers to model
* `parameters/`: calibrated temperature and precipitation correction grids
* `temp\_prec\_data/`: cached daily climate for 1957 to 2021

## Running the model

1. Create the Python environment from `environment_minimal.yml` and activate it:

```
   conda env create -f environment_minimal.yml
   conda activate mb\_model
   ```

2. Open `run\_model.py` and set the paths in `config\_model`
(`filepath\_data` and `filepath\_simulation\_files`). Choose the simulation period, the climate source and other
options in the same dictionary. Model parameters are in `parameters`.
3. Run the model: `run\_model.py`
   

Results are written to `simulation\_data/<simulation\_name>/results/`.

## Status of features

The reference SMB run (constant glacier mask, 1 km grid) is the tested setup.
Downscaling to 100 m, geometry change, runoff and discharge are implemented but
not tested. Parameter optimization is outdated.

Calibrated parameters are from Sjursen et al. (2024).

