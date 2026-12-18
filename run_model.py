# -*- coding: utf-8 -*-
"""
Created on Wed Sep 16 11:28:56 2020

@author: kasj

-------------------------------------------------------------------
Mass-balance model
-------------------------------------------------------------------

Configures and runs glacier mass-balance simulations or Monte Carlo parameter optimization.
Loads configured DEM and glacier/catchment masks, optionally initializes
missing model inputs, and passes the inputs and parameters to the mass-balance
model.

"""
    
#%% Libraries %%#

# Standard libraries
import os
import pickle
import time

# External libraries
import numpy as np
import xarray as xr
import pandas as pd

# Internal libraries
from preprocessing import initialize_dem
from preprocessing import get_ice_thickness
from preprocessing import catchment_specific_fraction
from mb_model import mass_balance
from parameter_optimization import optimize_MC
#from postprocessing import get_total_mass_balance
#from postprocessing import get_distributed_mass_balance
from parameter_optimization import evaluate_point_mass_balance
from parameter_optimization import get_glacier_obs

#%% Configure model simulation

# Define mapping years for updating glacier outlines. If 'update_glacier_mask' = True and 'update_mask_type' = 'manual'.
# yr1=1966
# yr2=2006
# yr3=2019
map_yrs = []
# for i in range(1957,2021):
#     if 1957 <= i < 2000:
#         map_yrs.append((i,yr1))
#     elif 2000 <= i < 2013:
#         map_yrs.append((i,yr2))
#     elif 2013 <= i < 2021:
#         map_yrs.append((i,yr3))
#     else:
#         print('year out of range')

# Define model settings. 
# If optimization == False the entries 'calibration_start_date', 'calibration_end_date' and 'number_of_runs' are unused. 
# Model is not set up to run discharge simulations based on catchment IDs.
# Configuration 'get_catchment_discharge' is set to False: the model does not use the outline of the catchment IDs given in the 'catchment_id' file,
# but instead run simulations based on a 'dummy' catchment created for the geographical area with a margin around the (merged) outline(s) 
# of the glacier IDs given in the 'glacier_id' file. 
config_model = {# General setup:
                "simulation_name": 'JOB_ref_SMB',
                "filepath_data": 'C:/Users/kasj/reference_mb_model_Jostedalsbreen/', # Filepath to folder with general data files (Climate data, observations, etc.)
                "filepath_simulation_files": 'C:/Users/kasj/reference_mb_model_Jostedalsbreen/simulation_data/', # Filepath to folder with simulation files (DEM, glacier and catchment masks, etc.)
                "simulation_start_date": '1957-01-01',#'2021-01-01', # Start date (str)
                "simulation_end_date": '2020-12-31',#'2100-12-31', # End date (str)
                "future_sim": False, # Set to true for future simulation
                "rcp": "hist", # Choose 'hist' for historical, 'rcp45' or 'rcp85' for future scenarios.
                "climate_model": 'seNorge', # Set to 'seNorge' if using seNorge as historical climate reference, 'kss' if using data from Klimaservice senter as historical climate reference.
                "time_res": 'monthly', # Temporal resolution, 'monthly' or 'daily'
                "ref_mb": True, # True if running reference smb simulation with constant glacier mask. False if running simulation with updated glacier geometry.
                "model_type": 'cl_ti', # Type of melt model, choose 'cl_ti' for classical temperature-index and 'rad_ti' for temperature-index with radiation term. Default is 'cl-ti'.
                # General parameter settings:
                "distributed_pcorr": True, # If true, use calibrated grid of Pcorr rather than Pcorr in 'Parameters'. Based on calibrated values from Sjursen et al. (2024).
                "distributed_tcorr": True, # If true, use calibrated grid of Tcorr rather than Tcorr in 'Parameters'. Based on calibrated values from Sjursen et al. (2024).
                "parameter_adjust": False, # If true, use different calibrated parameter grids for the 2000-2019 period.
                #"use_temp_lr": False, # If True, use temperature lapse rate from temp_lapse_rates.txt, [C 100m-1] (negative upwards).
                # Geometry settings:
                "use_seNorge_dem": True, # If True, use seNorge DEM for model simulations. If False, use local DEM.
                "use_kss_dem": False, # If True, use KSS DEM for model simulations.
                "initialize_input_if_dem_missing": False, # If True, create missing DEM and mask inputs before simulation.
                "buffer": 6000, # Buffer for initializing masks [m]
                "update_glacier_mask": False, # Constant surface elevation, but update glacier mask from outlines. Set to false if reference smb simualtions.
                "update_mask_type": 'auto', # Only used if 'update_glacier_mask' is True. Automatic update ('auto') for retrieving masks directly from DEM dataset or ('manual') for retrieving masks from DEM datasets based on map_years.
                "map_years": map_yrs, # Only used if 'update_glacier_mask' is 'True' and if 'update_mask_type' is 'manual'. List of tuples with mapping years for updating glacier outlines.
                # Geometry settings - IMPLEMENTED BUT NOT TESTED:
                "downscale_mb": False, # Option to downscale mb from seNorge grid to higher resolution DEM. IMPLEMENTED BUT NOT TESTED. 
                "geometry_change": False, # Run model with full geometry change based on delta-h parameterization. IMPLEMENTED BUT NOT TESTED. 
                "geometry_change_w_downscaling": False, # Run model with full geometry change and downscaling to high-res DEM. IMPLEMENTED BUT NOT TESTED.
                "get_internal_ablation": False,
                # Settings for runoff and discharge simulations - IMPLEMENTED BUT NOT TESTED:
                "get_catchment_discharge": False, # Option to simulate discharge from the catchment IDs given by dir_file_names["filename_catchment_id"] 
                "calculate_runoff": False,
                "calculate_discharge": False,
                # Calibration settings for calibration routine of Engelhardt et al. (2012, 2013) - OUTDATED: 
                # If config["optimize"] = False the following settings are unused.
                "optimize": False, # If True, run model parameter optimization. If False, run model simulation with parameters specified in 'parameters'.
                "calibration_start_date": '1959-01-01',#'2021-01-01', # Start date for calibration period (str)
                "calibration_end_date": '2020-01-01',#'2100-12-31', # End date for calibration period (str)
                "calibration_data": 'gw', # choose gw (glacier-wide) or point (point) mass-balance for calibration
                "multi": False, # For calibration with multiple glaciers:only used if 'update_glacier_mask' is True and 'downscaling=True'.
                "number_of_runs": 10 # Number of calibration runs (int)
                }

#%% Parameter values for model simulation

# If True, get monthly temperature lapse rates from file. 
# Not used for reference mass balance simulations 
#if config_model['use_temp_lr']==True:
with open(config_model['filepath_data'] + 'lapse_rates/temp_lapse_rates.txt', 'rb') as fp:
    temp_m_lr = pickle.load(fp)
    #parameters['temp_lapse_rate'] = temp_m_lr # [C 100m-1] (negative upwards)

# Set parameter values for config["optimize"] = False. 
parameters = {"threshold_temp_snow": 1.0, # Threshold temperature for snow [C].
              "threshold_temp_melt": 0.0, # Threshold temperature for melt [C].
              "rad_coeff_snow": 8.59, # Radiation coefficient for snow for enhanced temperature-index model (rad_ti).
              "rad_coeff_ice": 11.25, # Radiation coefficient for ice for enhanced temperature-index model (rad_ti).
              "melt_factor": 1.54, # Melt factor for enhanced temperature-index model (rad_ti).
              "melt_factor_snow": 3.58, # Melt factor for snow for classical temperature-index model (cl_ti).
              "melt_factor_ice": (3.58/0.7), # Melt factor for ice for classical temperature-index model (cl_ti).
              "storage_coeff_ice": 0.72, # Only used in discharge simulations. 
              "storage_coeff_snow": 0.19, # Only used in discharge simulations. 
              "storage_coeff_firn": 0.66, # Only used in discharge simulations.
              "prec_corr_factor": 1.25, # Global precipitation correction factor (multiplier) for precipitation [-]. Calibrated in Sjursen et al. (2024).
              "prec_lapse_rate": 0.0, # [100m-1] (positive upwards)
              "temp_bias_corr": -0.14, # Correction for global temperature bias [C]. Calibrated in Sjursen et al. (2024).
              "temp_w_bias_corr": 0, # Correction for winter temperature bias [C].
              "temp_lapse_rate": temp_m_lr, #0.0, # Temperature lapse rate [C 100m-1] (negative upwards).
              "density_water": 1000, # [kgm-3]
              "density_ice": 917} # [kgm-3]


#%% Declare filepaths

# Filepaths and filenames for files to be used in model run.
dir_file_names = {# Glacier and catchment ids
                  "filepath_glacier_id": config_model['filepath_simulation_files'] + config_model['simulation_name'] + '/glacier_id/',
                  "filename_glacier_id": 'glacier_id_JOB.txt',
                  "filepath_catchment_id": config_model['filepath_simulation_files'] + config_model['simulation_name'] + '/catchment_id/',
                  "filename_catchment_id": 'catchment_id.txt',
                  # Results
                  "filepath_results": config_model['filepath_simulation_files'] + config_model['simulation_name'] + '/results/',
                  # DEMs
                  "filepath_dem": config_model['filepath_simulation_files'] + config_model['simulation_name'] + '/dem/', # Filepath to local DEM
                  'filename_dem': 'dem_JOB_ref_SMB_1km_dummy.nc', # seNorge DEM with dummy mask for ref smb
                  "filename_high_res_dem": 'dem_JOB_ref_SMB_100m_dummy.nc', # Not used for ref smb
                  "filepath_dem_base": config_model['filepath_data'] + 'dem_base/', # for initializing with custom DEM
                  "filename_dem_base": 'DEM100_JOB_EPSG32633.tif', # Not used for ref smb
                  # Masks (high_res not used in 1km reference smb simulations)
                  "filepath_fractions": config_model['filepath_simulation_files'] + config_model['simulation_name'] + '/fractions/', # Filepath to datasets of initial glacier and catchment fractions
                  "filename_gl_frac": 'glacier_spec_fraction_JOB_ref_SMB_1km_dummy.nc', # dummy mask for ref smb
                  "filename_high_res_gl_frac": 'glacier_spec_fraction_JOB_ref_SMB_100m_dummy.nc', # not used for ref smb
                  "filename_ca_frac": 'catchment_spec_fraction_JOB_ref_SMB_1km_dummy.nc', # dummy mask for ref smb
                  "filename_high_res_ca_frac": 'catchment_spec_fraction_JOB_ref_SMB_100m_dummy.nc', # not used for ref smb
                  # Climate data
                  "filepath_climate_data": config_model['filepath_data'] + 'climate_data/', # Filepath to store/retreive climate data files 
                  "filename_climate_data": 'job_all_seNorge_2018_21.09_ref_smb', # seNorge climate data cropped to ref smb domain
                  #"filename_climate_data": 'job_ref_smb_ECEARTH_CCLM', # climate model data cropped to ref smb domain
                  "filepath_temp_prec_raw": config_model['filepath_simulation_files'] + config_model['simulation_name'] + '/temp_prec_data/', # store temp and prec as numpy arrays
                  # Store parameters from calibration (if optimize=True)
                  "filepath_parameters": config_model['filepath_simulation_files'] + config_model['simulation_name'] + '/parameters_point/', # Filepath to store parameters from calibration
                  # Distributed precipitation bias correction grids (based on calibrated parameters from Sjursen et al. 2024 and used for ref smb simulations)
                  "filename_prec_grid_global": config_model['filepath_simulation_files'] + config_model['simulation_name'] + '/parameters/' + 'pcorr_new_per_glacier_distributed_1km_P&T_no_propagation.nc',
                  "filename_temp_grid_global": config_model['filepath_simulation_files'] + config_model['simulation_name'] + '/parameters/' + 'tcorr_new_per_glacier_distributed_1km_P&T_no_propagation.nc',
                  # Distributed precipitation bias correction grids for 2000s when parameter_adjust is enabled (only tested, not used for final ref smb simulations)
                  "filename_prec_grid": config_model['filepath_simulation_files'] + config_model['simulation_name'] + '/parameters/' + 'pcorr_new_per_glacier_distributed_1km_P&T_no_propagation.nc',
                  "filename_temp_grid": config_model['filepath_simulation_files'] + config_model['simulation_name'] + '/parameters/' + 'tcorr_new_per_glacier_distributed_1km_P&T_no_propagation.nc',
                  # Calibration data (not used)
                  "filepath_obs": config_model['filepath_data'] + 'observations/', # Filepath to files with observations of mass balance and discharge
                  "filename_obs": 'massbalance_gw_JOB.csv',
                  # Shape files for initializing masks:
                  "filepath_shp": config_model['filepath_data'] + 'shape_files/', # Filepath to shape files
                  "filename_shp_overview": 'shp_overview.csv',
                  #"filename_shape_gl": 'cryoclim_GAO_NO_1999_2006/cryoclim_GAO_NO_1999_2006_UTM_33N.shp', # Filename of glacier shape file
                  #"filename_shape_gl": 'NVE_GAO_NO_2018_2019/GlacierAreaOutline_2018_2019_N_EPSG32633.shp',
                  "filename_shape_gl": 'BreF1966_basin_homog/BreF1966_basin_homog.shp',
                  "filename_shape_ca": 'regine_enhet/Nedborfelt_RegineEnhet_1.shp', # Filename of catchment shape file
                  # Ice thickness, not used
                  "filepath_ice_thickness": config_model['filepath_simulation_files'] + config_model['simulation_name'] + '/ice_thickness/', # Filepath to store dataset of ice thickness and bedrock topo
                  "filename_ice_thickness": 'ice_thickness_' + config_model['simulation_name'] + '_100m.nc'
                  } 
#%% Manual runs

#config = config_model
#param = parameters
#name_dir_files = dir_file_names

#%% Function initialize_input()

def initialize_input(config: dict, param: dict, name_dir_files: dict):
    """
    Load or create the DEM and mask datasets required by a model run.

    Selects the configured base DEM, initializes the glacier-specific and
    catchment fractions, and saves missing datasets to the configured paths.

    NOT IN USE:
    When mass-balance downscaling or downscaled geometry change is enabled, it
    also prepares high-resolution DEM and fraction datasets. 
    Ice thickness is initialized when downscaled geometry change is enabled.

    Parameters
    ----------
    config : dict
        Model configuration controlling DEM selection and optional
        high-resolution or geometry inputs.
    param : dict
        Model parameters; accepted for compatibility but not used here.
    name_dir_files : dict
        Paths and filenames for the DEM, fraction, and ice-thickness datasets.

    Returns
    -------
    None
        The initialized datasets are saved to disk for "run_model()" to load.
    """
    
    if config['use_seNorge_dem']==True:
        # Preprocessing of 1km seNorge DEM (cropping) based on catchment IDs and calculation of glacier fraction inside each cell based on glacier IDs. 
        ds_dem, da_gl_spec_frac = initialize_dem(config, name_dir_files, seNorge=True, buffer=config['buffer'])

    # Old kss DEM, not in use
    elif config['use_kss_dem']==True:
        # Preprocessing of 1km kss DEM (cropping) based on catchment IDs and calculation of glacier fraction inside each cell based on glacier IDs. 
        ds_dem, da_gl_spec_frac = initialize_dem(config, name_dir_files, seNorge=False, kss=True, buffer=config['buffer'])

    else:
        # High resolution DEM (no downscaling)
        name_dir_files['filename_high_res_dem'] = name_dir_files['filename_dem']
        name_dir_files['filename_high_res_gl_frac'] = name_dir_files['filename_gl_frac']
        
        ds_dem, da_gl_spec_frac = initialize_dem(config, name_dir_files, seNorge=False)
    
    # Get DataArray of catchment fraction for each catchment ID.
    da_ca_spec_frac = catchment_specific_fraction(ds_dem, config, name_dir_files)

    # If downscaling or geometry update is True, get high-res DEM and masks, in addition to coarse resolution. 
    # Not used
    if config['downscale_mb']==True or config['geometry_change_w_downscaling'] ==True:

        if ds_dem.res != 1000:
            print('Correct DEM?')
        
        Y_coor = ds_dem.Y.values
        X_coor = ds_dem.X.values

        # Preprocessing of high_res DEM (cropping) based on catchment IDs and 
        # calculation of glacier fraction inside each cell based on glacier IDs. 
        ds_dem_hr, da_gl_spec_frac_hr = initialize_dem(config, name_dir_files, seNorge=False, seNorge_bbox=True, Y=Y_coor, X=X_coor)

        # Get DataArray of high res catchment fraction for each catchment ID.
        da_ca_spec_frac_hr = catchment_specific_fraction(ds_dem_hr, config, name_dir_files, hres=True)

        if config['geometry_change_w_downscaling'] == True:
            
            # Set the year of thickness data.
            initialize_year = '1957'
            
            # Get ice thickness from Farinotti 2019 data.
            da_ice_thickness = get_ice_thickness(ds_dem_hr, da_gl_spec_frac_hr, initialize_year, 
                                                 config, name_dir_files)

# End of function initialize_input()

#%% Function run_model()

def run_model(config: dict, param: dict, name_dir_files: dict, glacier_list = None):
    
    """
    Run a mass-balance simulation or optimize model parameters.

    If "config["optimize"]" is True, run the Monte Carlo optimizer, using
    "glacier_list" when multi-glacier optimization is enabled. Otherwise,
    load the configured DEM and glacier/catchment fractions and run the
    mass-balance model. If the DEM is missing and
    "config["initialize_input_if_dem_missing"]" is True, initialize model
    inputs before loading them.

    Parameters
    ----------
    config : dict
        Model configuration, including optimization settings and input paths.
    param : dict
        Mass-balance model parameters.
    name_dir_files : dict
        Paths and filenames for model inputs, outputs, and supporting data.
    glacier_list : sequence of dict, optional
        Per-glacier configurations used for multi-glacier optimization.
        Ignored for a standard simulation and single-glacier optimization.

    Returns
    -------
    pandas.DataFrame or None
        The mass-balance results returned by "mass_balance()" when running a
        simulation. Returns None after parameter optimization.
    """
    
    # If model parameter optimization is chosen, call function optimize_mc()
    # and print when optimization is finished. Parameter sets are saved to 
    # file.
    if config["optimize"] == True and config["multi"] == True:
        
        optimize_MC(config, param, name_dir_files, multi = True, name_list = glacier_list)
        print('Optimization finished.')
    
    elif config["optimize"] == True and config["multi"] == False:
        
        optimize_MC(config, param, name_dir_files, multi = False, name_list = None)
        print('Optimization finished.')
        
    # If model simulation is chosen, run the model with the parameters
    # specified in param. 
    else:

        dem_path = name_dir_files['filepath_dem'] + name_dir_files['filename_dem']
        if (not os.path.isfile(dem_path)
                and config['initialize_input_if_dem_missing'] == True):
            initialize_input(config, param, name_dir_files)

        # Get DEM.
        with xr.open_dataset(dem_path) as ds_dem_out:
            ds_dem = ds_dem_out
               
        # Get DataArray with glacier fraction for each glacier ID. 
        with xr.open_dataset(name_dir_files['filepath_fractions'] 
                             + name_dir_files['filename_gl_frac']) as ds_gl_spec_frac:
            da_gl_spec_frac = ds_gl_spec_frac.glacier_specific_fraction
                
        # Get DataArray of catchment fraction for each catchment ID.
        with xr.open_dataset(name_dir_files['filepath_fractions'] 
                             + name_dir_files['filename_ca_frac']) as ds_ca_spec_frac:
            da_ca_spec_frac = ds_ca_spec_frac.catchment_specific_fraction
            
        # Run mass balance model.
        mass_balance(ds_dem, da_gl_spec_frac, da_ca_spec_frac, config, param, name_dir_files)
        #mb_mod = mass_balance(ds_dem, da_gl_spec_frac, da_ca_spec_frac, config, param, name_dir_files)


        #return mb_mod

# End of function run_model()

#%% Run model

#modelled_mb = run_model(config_model, parameters, dir_file_names, glacier_list = None)
run_model(config_model, parameters, dir_file_names, glacier_list = None)

#%% End of run_model.py