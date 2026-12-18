# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 15:57:21 2020

@author: kasj

-------------------------------------------------------------------
Mass-balance model
-------------------------------------------------------------------

Estimate model parameters based on Monte Carlo simulations.

Note that these functions are outdated and not used in the current version of the model.

"""

#%% Libraries

# Standard libraries
import random as rd
import json
import os
import math as m
from functools import singledispatch

# External libraries
import datetime as dt
import numpy as np
import math as m
import pandas as pd
import xarray as xr

# Internal libraries
from preprocessing import initialize_dem
from preprocessing import glacier_specific_fraction
from preprocessing import catchment_specific_fraction
from mb_model import mass_balance

@singledispatch
def to_serializable(val):
    """Used by default."""
    return str(val)

@to_serializable.register(np.float32)
def ts_float32(val):
    """Used if *val* is an instance of numpy.float32."""
    return np.float64(val)

#%% Function optimize_MC()

def optimize_MC(config_calibration: dict, param_seed: dict, name_dir_files: dict, multi = False, name_list = None):
    
    """
    Function optimize_MC() generates a random (Monte Carlo) parameter set
    based on specified parameter ranges, runs mass balance and discharge 
    simulations with the given parameter set and calculates model performance
    criteria based on a comparison between simulated and observed output.
    Parameter sets and corresponding model performance criteria are stored to
    file. Calibration period and number of runs to be performed is specified
    in config_calibration. Type of mass balance data to be used in calibration
    (glacier-wide or point) is specified in config_calibration.

    THIS FUNCTION IS OUTDATED.

    """

    
    # Multi-glacier
    if multi == True:
        
        if name_list == None:
            raise Exception('Specify list of glacier names.')
            
        # Create filepath to store parameters and performance criteria.
        filepath_store = (config_calibration['filepath_simulation_files'] 
                          + 'calibration/calibration_' + '{time:%Y_%m_%d_%H_%M}'.format(time=dt.datetime.now()))
        os.mkdir(filepath_store)
        
        # Directory of glacier id file containing id of all glaciers in calibration.
        name_dir_files["filepath_glacier_id"] = config_calibration['filepath_simulation_files'] + 'calibration' + '/glacier_id/'
        
        # Get start date and end date for simulations.
        start_time = config_calibration['calibration_start_date']
        end_time = config_calibration['calibration_end_date']
    
        # Get type of observational mass balance data ('gw' or 'point').
        obs_data_type = config_calibration['calibration_data']

        # Get start year and end year for calibration.
        calibration_year_start = dt.datetime.strptime(start_cal, '%Y-%m-%d').year
        calibration_year_end = dt.datetime.strptime(end_cal, '%Y-%m-%d').year
    
        # Get list of calibration years. 
        cal_yrs = list(range(calibration_year_start, calibration_year_end + 1, 2)) 
    
        # Get list of validation years.
        val_yrs = list(range(calibration_year_start+1, calibration_year_end + 1, 2)) 

        # Get all available observations of mass balance and discharge for the 
        # glaciers and catchments in the given area.
        mass_balance_obs = get_glacier_obs(config_calibration, name_dir_files, 
                                           obs_data_type) 
        
        # Get DataFrame with calving calculations for Austdalsbreen.
        df_calving_obs = get_glacier_obs(config_calibration, name_dir_files, 'calving') 
        
        # Get series of calving volumes.        
        calving_obs_vol = df_calving_obs['Bcalv'] # Calving volume [10e6 m3]

        # Get series of glacier area used in mass balance observations.
        area = df_calving_obs['Area']# Area [km2]

        # Get specific calving balance in m w.e.
        calving_spec_balance = calving_obs_vol / area
        
        # Get number of runs/parameter sets to be generated.
        nr_of_runs = config_calibration['number_of_runs']
    
        # Get prepititation correction factor and lapse rates (these parameters
        # are not optimized).
        param_rand = param_seed.copy()
            
        for i in range(nr_of_runs):
            
            # Create random parameters from parameter ranges.
            #param_rand['threshold_temp_snow'] = round(rd.uniform(0.5,3),2)
            #param_rand['threshold_temp_melt'] = round(rd.uniform(-1,1),2)
            param_rand['rad_coeff_snow'] = round(rd.uniform(2,20),2)
            param_rand['rad_coeff_ice'] = round(rd.uniform(4,30),2)
            param_rand['melt_factor'] = round(rd.uniform(1.5,6.5),2)
            #param_rand['melt_factor_snow'] = round(rd.uniform(2,6),2)
            #param_rand['melt_factor_ice'] = round(rd.uniform(3,9),2)
            param_rand['prec_corr_factor'] = round(rd.uniform(0.8,1.5),2)
            #param_rand['temp_bias_corr'] = round(rd.uniform(-1,1),2)
            param_rand['temp_w_bias_corr'] = round(rd.uniform(-2,2),2)
            
            # List of modelled mass balance. 
            mod_list = []

            for j in range(len(name_list)):
                
                config_calibration["simulation_name"] = name_list[j]["simulation_name"]
                config_calibration["simulation_start_date"] = name_list[j]["simulation_start_date"]
                config_calibration["simulation_end_date"] = name_list[j]["simulation_end_date"]
                config_calibration["calibration_start_date"] = name_list[j]["calibration_start_date"]
                config_calibration["calibration_end_date"] = name_list[j]["calibration_end_date"]
                
                config_dirs = {"filepath_glacier_id": config_calibration['filepath_simulation_files'] + config_calibration['simulation_name'] + '/glacier_id/',
                               "filename_glacier_id": 'glacier_id.txt',
                               "filepath_catchment_id": config_calibration['filepath_simulation_files'] + config_calibration['simulation_name'] + '/catchment_id/',
                               "filename_catchment_id": 'catchment_id.txt',
                               "filepath_dem": config_calibration['filepath_simulation_files'] + config_calibration['simulation_name'] + '/dem/', # Filepath to local DEM
                               "filename_dem": 'dem_' + config_calibration['simulation_name'] + '.nc',
                               "filename_high_res_dem": 'dem_' + config_calibration['simulation_name'] + '_100m.nc',
                               "filepath_ice_thickness": config_calibration['filepath_simulation_files'] + config_calibration['simulation_name'] + '/ice_thickness/', # Filepath to store dataset of ice thickness and bedrock topo
                               "filename_ice_thickness": 'ice_thickness_' + config_calibration['simulation_name'] + '_100m.nc',
                               "filepath_fractions": config_calibration['filepath_simulation_files'] + config_calibration['simulation_name'] + '/fractions/', # Filepath to datasets of initial glacier and catchment fractions
                               "filename_gl_frac": 'glacier_spec_fraction_' + config_calibration['simulation_name'] + '.nc',
                               "filename_high_res_gl_frac": 'glacier_spec_fraction_' + config_calibration['simulation_name'] + '_100m.nc',
                               "filename_ca_frac": 'catchment_spec_fraction_' + config_calibration['simulation_name'] + '.nc',
                               "filename_high_res_ca_frac": 'catchment_spec_fraction_' + config_calibration['simulation_name'] + '_100m.nc',
                               "filepath_parameters": config_calibration['filepath_simulation_files'] + config_calibration['simulation_name'] + '/parameters_point/', # Filepath to store parameters from calibration
                               "filepath_results": config_calibration['filepath_simulation_files'] + config_calibration['simulation_name'] + '/results/',
                               "filepath_temp_prec_raw": config_calibration['filepath_simulation_files'] + config_calibration['simulation_name'] + '/temp_prec_data/',
                               "filepath_climate_data": config_calibration['filepath_data'] + 'climate_data/', # Filepath to store/retreive climate data files 
                               "filename_climate_data": 'job_all_seNorge_2018_21.09',
                               "filepath_obs": config_calibration['filepath_data'] + 'observations/', # Filepath to files with observations of mass balance and discharge
                               "filename_obs": 'massbalance_gw_JOB.csv',
                               "filepath_dem_base": config_calibration['filepath_data'] + 'dem_base/',
                               "filename_dem_base": 'DEM100_JOB_EPSG32633.tif',
                               "filepath_shp": config_calibration['filepath_data'] + 'shape_files/', # Filepath to shape files
                               "filename_shp_overview": 'shp_overview.csv',
                               "filename_shape_gl": 'cryoclim_GAO_NO_1999_2006/cryoclim_GAO_NO_1999_2006_UTM_33N.shp', # Filename of glacier shape file
                               #"filename_shape_gl": 'NVE_GAO_NO_2018_2019/GlacierAreaOutline_2018_2019_N_EPSG32633.shp',
                               #"filename_shape_gl_1966": 'BreF1966_basin_homog/BreF1966_basin_homog.shp',
                               "filename_shape_ca": 'regine_enhet/Nedborfelt_RegineEnhet_1.shp'} # Filename of catchment shape file 

                # Preprocessing of DEM based on catchment IDs and calculation of glacier 
                # fraction inside each cell based on glacier IDs. 
                #ds_dem = initializeDEM(config_calibration, name_dir_files, seNorge=False)
                with xr.open_dataset(config_dirs['filepath_dem'] 
                                     + config_dirs['filename_dem']) as ds_dem_out:
                    ds_dem = ds_dem_out
    
                # Get DataArray with glacier fraction for each glacier ID. 
                with xr.open_dataset(config_dirs['filepath_fractions'] 
                                     + config_dirs['filename_gl_frac']) as ds_gl_spec_frac:
                    da_gl_spec_frac = ds_gl_spec_frac.glacier_specific_fraction
                    
                # Get DataArray of catchment fraction for each catchment ID.
                with xr.open_dataset(config_dirs['filepath_fractions'] 
                                     + config_dirs['filename_ca_frac']) as ds_ca_spec_frac:
                    da_ca_spec_frac = ds_ca_spec_frac.catchment_specific_fraction
        
            
                # Run mass balance and discharge calculations.
                mb_mod = mass_balance(ds_dem, da_gl_spec_frac, da_ca_spec_frac, 
                                      config_calibration, param_rand, config_dirs)
                
                # If Austdalsbreen (BREID 2478), add the calculated calving loss (NVE) 
                # to the modelled summer and annual balance. The calving loss is 
                # included in the glaciological summer and annual balance observations by NVE. 
                if name_list[j]["simulation_name"] == 'Austdalsbreen':
        
                    # Add calculated calving balance (loss) to glacier wide summer and annual balance as 
                    # this is not modelled.
                    mb_mod['Bs'].loc[calving_spec_balance.index.values.tolist()] = mb_mod['Bs'].loc[calving_spec_balance.index.values.tolist()] + calving_spec_balance
                    mb_mod['Ba'].loc[calving_spec_balance.index.values.tolist()] = mb_mod['Ba'].loc[calving_spec_balance.index.values.tolist()] + calving_spec_balance

                
                mod_list.append(mb_mod)
                #mod_list[j] = mb_mod.to_dict()
                
            mass_balance_mod = pd.concat(mod_list, axis=0)
            
            #mass_balance_mod = pd.concat([pd.DataFrame.from_dict(dct, orient='index', columns=['Bw','Bs','Ba','Bint']).stack() for dct in mod_list])
            
            #df = pd.DataFrame([{(k,k1): v1 for k, v in x.items() for k1, v1 in v.items()} for x in mod_list])
            #df.columns = pd.MultiIndex.from_tuples(df.columns)
            
            # Evaluate model performance in simulation glacier mass balance over 
            # the calibration period. The function to be used for evaluation 
            # depends on the data type to be used for calibration.
            if obs_data_type == 'gw':
                cv_bs, cv_bw, cv_ba, nse_bs, nse_bw, nse_ba, mbe_bs, mbe_bw, mbe_ba, rmse_bs, rmse_bw, rmse_ba, b_w_mod, b_s_mod, b_w_obs, b_s_obs = evaluate_gw_mass_balance(cal_yrs, 
                                                                                                                                          mass_balance_mod,
                                                                                                                                          mass_balance_obs)
                
                vcv_bs, vcv_bw, vcv_ba, vnse_bs, vnse_bw, vnse_ba, vmbe_bs, vmbe_bw, vmbe_ba, vrmse_bs, vrmse_bw, vrmse_ba, vb_w_mod, vb_s_mod, vb_w_obs, vb_s_obs = evaluate_gw_mass_balance(val_yrs, 
                                                                                                                                                      mass_balance_mod,
                                                                                                                                                      mass_balance_obs)

            elif obs_data_type == 'point':
                raise Exception('Not set up for point calibration.')
                #    cv_bs, cv_bw = evaluate_point_mass_balance(config_calibration,
                #                                            da_acc, mass_balance_obs)
            
            else:
                raise Exception('Please choose data type point (point) or ' +
                                'gw (glacier-wide) for calibration.')
                
            # Add model performance measures to parameter dictionary.
            param_rand["Bw_mod"] = b_w_mod
            param_rand["Bs_mod"] = b_s_mod
            param_rand["Bw_obs"] = b_w_obs
            param_rand["Bs_obs"] = b_s_obs
            param_rand["cv_bw"] = cv_bw
            param_rand["cv_bs"] = cv_bs
            param_rand["cv_ba"] = cv_ba
            param_rand["nse_bw"] = nse_bw
            param_rand["nse_bs"] = nse_bs
            param_rand["nse_ba"] = nse_ba
            param_rand["mbe_bw"] = mbe_bw
            param_rand["mbe_bs"] = mbe_bs
            param_rand["mbe_ba"] = mbe_ba
            param_rand["rmse_bs"] = rmse_bs
            param_rand["rmse_bw"] = rmse_bw
            param_rand["rmse_ba"] = rmse_ba
            param_rand["vBw_mod"] = vb_w_mod
            param_rand["vBs_mod"] = vb_s_mod
            param_rand["vBw_obs"] = vb_w_obs
            param_rand["vBs_obs"] = vb_s_obs
            param_rand["vcv_bw"] = vcv_bw
            param_rand["vcv_bs"] = vcv_bs
            param_rand["vcv_ba"] = vcv_ba
            param_rand["vnse_bw"] = vnse_bw
            param_rand["vnse_bs"] = vnse_bs
            param_rand["vnse_ba"] = vnse_ba
            param_rand["vmbe_bw"] = vmbe_bw
            param_rand["vmbe_bs"] = vmbe_bs
            param_rand["vmbe_ba"] = vmbe_ba
            param_rand["vrmse_bs"] = vrmse_bs
            param_rand["vrmse_bw"] = vrmse_bw
            param_rand["vrmse_ba"] = vrmse_ba
            #param_rand["coefficient of variation_ba"] = cv_ba
            #param_rand["nash_sutcliffe_efficiency"] = nse

            # Save parameter dictionary to file.
            with open(filepath_store+'/{time:%Y_%m_%d_%H_%M_%S}.json'.format(time=dt.datetime.now()), 'w') as fp:
                json.dump(param_rand, fp, default=to_serializable)
                                             
    # Single glacier    
    else:
        
        # Filepath to store parameter files.
        filepath_store = name_dir_files['filepath_parameters']
    
        # Get start date and end date for simulations.
        #start_time = config_calibration['simulation_start_date']
        #end_time = config_calibration['simulation_end_date']
    
        # Start and end date for calibration.
        start_cal = config_calibration['calibration_start_date']
        end_cal = config_calibration['calibration_end_date']

        # Get start year and end year for calibration.
        calibration_year_start = dt.datetime.strptime(start_cal, '%Y-%m-%d').year
        calibration_year_end = dt.datetime.strptime(end_cal, '%Y-%m-%d').year
    
        # Get list of calibration years. 
        cal_yrs = list(range(calibration_year_start, calibration_year_end + 1)) 
    
        # Get type of observational mass balance data ('gw' or 'point').
        obs_data_type = config_calibration['calibration_data']
    
        # Get all available observations of mass balance and discharge for the 
        # glaciers and catchments in the given area.
        mass_balance_obs = get_glacier_obs(config_calibration, name_dir_files, 
                                           obs_data_type) 
        #discharge_obs = get_discharge_obs(config_calibration, name_dir_files) 
    
        # Preprocessing of DEM based on catchment IDs and calculation of glacier 
        # fraction inside each cell based on glacier IDs. 
        #ds_dem = initializeDEM(config_calibration, name_dir_files, seNorge=False)
        with xr.open_dataset(name_dir_files['filepath_dem'] 
                             + name_dir_files['filename_dem']) as ds_dem_out:
                ds_dem = ds_dem_out

        # Get DataArray with glacier fraction for each glacier ID. 
        with xr.open_dataset(name_dir_files['filepath_fractions'] 
                             + name_dir_files['filename_gl_frac']) as ds_gl_spec_frac:
            da_gl_spec_frac = ds_gl_spec_frac.glacier_specific_fraction
                
        # Get DataArray of catchment fraction for each catchment ID.
        with xr.open_dataset(name_dir_files['filepath_fractions'] 
                             + name_dir_files['filename_ca_frac']) as ds_ca_spec_frac:
            da_ca_spec_frac = ds_ca_spec_frac.catchment_specific_fraction
    
        # Get number of runs/parameter sets to be generated.
        nr_of_runs = config_calibration['number_of_runs']
    
        # Get prepititation correction factor and lapse rates (these parameters
        # are not optimized).
        param_rand = param_seed.copy()
    
        for i in range(nr_of_runs):
            # Create random parameters from parameter ranges.
            param_rand['threshold_temp_snow'] = round(rd.uniform(0.5,3),2)
            param_rand['threshold_temp_melt'] = round(rd.uniform(-1,1),2)
            param_rand['rad_coeff_snow'] = round(rd.uniform(2,6),2)
            param_rand['rad_coeff_ice'] = round(rd.uniform(2,6),2)
            param_rand['melt_factor'] = round(rd.uniform(2,6),2)
            param_rand['melt_factor_snow'] = round(rd.uniform(2,6),2)
            param_rand['melt_factor_ice'] = round(rd.uniform(2,6),2)
            param_rand['prec_corr_factor'] = round(rd.uniform(0.9,1.3),2)
            param_rand['temp_bias_corr'] = round(rd.uniform(-1,1),2)
            param_rand['temp_w_bias_corr'] = round(rd.uniform(-1,1),2)
        
            # Run mass balance and discharge calculations.
            mass_balance_mod = mass_balance(ds_dem, da_gl_spec_frac, da_ca_spec_frac, 
                                            config_calibration, param_rand, name_dir_files)

            # Evaluate model performance in simulation glacier mass balance over 
            # the calibration period. The function to be used for evaluation 
            # depends on the data type to be used for calibration.
            if obs_data_type == 'gw':
                cv_bs, cv_bw, cv_ba, nse_bs, nse_bw, nse_ba, mbe_bs, mbe_bw, mbe_ba, rmse_bs, rmse_bw, rmse_ba, b_w_mod, b_s_mod, b_w_obs, b_s_obs = evaluate_gw_mass_balance(cal_yrs, 
                                                                                                                                          mass_balance_mod,
                                                                                                                                          mass_balance_obs)
                
                vcv_bs, vcv_bw, vcv_ba, vnse_bs, vnse_bw, vnse_ba, vmbe_bs, vmbe_bw, vmbe_ba, vrmse_bs, vrmse_bw, vrmse_ba, vb_w_mod, vb_s_mod, vb_w_obs, vb_s_obs = evaluate_gw_mass_balance(val_yrs, 
                                                                                                                                                      mass_balance_mod,
                                                                                                                                                      mass_balance_obs)

            elif obs_data_type == 'point':
                raise Exception('Not set up for point calibration.')
                #    cv_bs, cv_bw = evaluate_point_mass_balance(config_calibration,
                #                                            da_acc, mass_balance_obs)
            
            else:
                raise Exception('Please choose data type point (point) or ' +
                                'gw (glacier-wide) for calibration.')
                                             
            #nse = evaluate_discharge(config_calibration, 
            #                         discharge_mod, 
            #                         discharge_obs)
        
            # Add model performance measures to parameter dictionary.
            param_rand["Bw_mod"] = b_w_mod
            param_rand["Bs_mod"] = b_s_mod
            param_rand["Bw_obs"] = b_w_obs
            param_rand["Bs_obs"] = b_s_obs
            param_rand["cv_bw"] = cv_bw
            param_rand["cv_bs"] = cv_bs
            param_rand["cv_ba"] = cv_ba
            param_rand["nse_bw"] = nse_bw
            param_rand["nse_bs"] = nse_bs
            param_rand["nse_ba"] = nse_ba
            param_rand["mbe_bw"] = mbe_bw
            param_rand["mbe_bs"] = mbe_bs
            param_rand["mbe_ba"] = mbe_ba
            param_rand["rmse_bs"] = rmse_bs
            param_rand["rmse_bw"] = rmse_bw
            param_rand["rmse_ba"] = rmse_ba
            param_rand["vBw_mod"] = vb_w_mod
            param_rand["vBs_mod"] = vb_s_mod
            param_rand["vBw_obs"] = vb_w_obs
            param_rand["vBs_obs"] = vb_s_obs
            param_rand["vcv_bw"] = vcv_bw
            param_rand["vcv_bs"] = vcv_bs
            param_rand["vcv_ba"] = vcv_ba
            param_rand["vnse_bw"] = vnse_bw
            param_rand["vnse_bs"] = vnse_bs
            param_rand["vnse_ba"] = vnse_ba
            param_rand["vmbe_bw"] = vmbe_bw
            param_rand["vmbe_bs"] = vmbe_bs
            param_rand["vmbe_ba"] = vmbe_ba
            param_rand["vrmse_bs"] = vrmse_bs
            param_rand["vrmse_bw"] = vrmse_bw
            param_rand["vrmse_ba"] = vrmse_ba
            #param_rand["coefficient of variation_ba"] = cv_ba
            #param_rand["nash_sutcliffe_efficiency"] = nse

            # Save parameter dictionary to file.
            with open(filepath_store+'/{time:%Y_%m_%d_%H_%M_%S}.json'.format(time=dt.datetime.now()), 'w') as fp:
                json.dump(param_rand, fp, default=to_serializable)

# End of function optimize_MC()

#%% Function evaluate_gw_mass_balance()

def evaluate_gw_mass_balance(yr_list, mb_mod, mb_obs):

    """
    The function evaluate_gw_mass_balance() calculates the coefficient of 
    variation between the modelled and observed glacier-wide mass balances for 
    years and glaciers for which observations are available. 
    
    Calculations:
    cv = sigma/abs(mean(b_meas))
    sigma = sqrt((1/n)sum((b_mod-b_meas)^2)), where n is number of b in series

    Parameters
    ----------
    config : dict
        Dictionary of model/optimization configuration.
    mb_mod : pandas.DataFrame
        Modeled seasonal and annual glacier-wide mass balance.
    mb_obs : pandas.DataFrame
        Observed seasonal and annual glacier-wide mass balance.

    Returns
    -------
    cv_bs : float
        Coefficient of variation between modeled and observed glacier-wide
        summer mass balance.
    cv_bw : float
        Coefficient of variation between modeled and observed glacier-wide 
        winter mass balance.
    """   
    
    #%% Evaluate modeled glacier-wide balances against observed glacier-wide
    # balances.
    
    # Get list of glaciers with available observations.
    #id_list = mb_obs["BREID"].unique().tolist() # Does not work for MultiIndex.
    id_list = mb_obs.index.get_level_values('BREID').unique().tolist()
        
    # Get subsets of modeled and observed mass balance based on the list 
    # of glaciers for which observations are available and the list of 
    # calibration years.
    idx = pd.IndexSlice
    mb_mod_sub = mb_mod.loc[idx[yr_list,id_list],:]
    mb_obs_sub = mb_obs.loc[idx[yr_list,id_list],:]
        
    # Note that mb_mod_sub could contain balances for glaciers with short
    # observation records such that there are years in mb_mod_sub for 
    # which there are no observations for within the calibration period. 
    # Check which index values that are part of mb_mod_sub that are NOT 
    # part of mb_obs_sub.
    idx_diff = mb_mod_sub.index.difference(mb_obs_sub.index)
    
    # Remove rows from mb_mod_sub corresponding to idx_diff.
    mb_mod_sub = mb_mod_sub.drop(idx_diff)
    
    # Get modeled and observed seasonal balances and convert to numpy 
    # arrays.
    b_s_mod = mb_mod_sub['Bs'].to_numpy()
    b_w_mod = mb_mod_sub['Bw'].to_numpy()
    b_a_mod = mb_mod_sub['Ba'].to_numpy()
    b_s_obs = mb_obs_sub['Bs'].to_numpy()
    b_w_obs = mb_obs_sub['Bw'].to_numpy()
    b_a_obs = mb_obs_sub['Ba'].to_numpy()
    
    # Remove nans
    b_s_mod = b_s_mod[~np.isnan(b_s_obs)]
    b_s_obs = b_s_obs[~np.isnan(b_s_obs)]
    b_w_mod = b_w_mod[~np.isnan(b_w_obs)]
    b_w_obs = b_w_obs[~np.isnan(b_w_obs)]
    b_a_mod = b_a_mod[~np.isnan(b_a_obs)]
    b_a_obs = b_a_obs[~np.isnan(b_a_obs)]

    # Number of observations.
    n_bw = len(b_w_obs)
    n_bs = len(b_s_obs)
    n_ba = len(b_a_obs)
    
    # Calculate coefficient of variation between modeled and observed 
    # summer balances.
    sqe_bs = np.square(b_s_mod - b_s_obs)
    sum_sqe_bs = np.sum(sqe_bs)    
    sigma_bs = m.sqrt((1/n_bs)*sum_sqe_bs)
    cv_bs = sigma_bs/abs(b_s_obs.mean())
    
    # NSE
    var_bs = np.sum((np.square(b_s_obs - np.mean(b_s_obs))))
    nse_bs = 1 - (sum_sqe_bs/var_bs)
    
    # RMSE
    rmse_bs = m.sqrt(np.sum((b_s_mod- b_s_obs)**2)/n_bs)
    
    # MBE (mean bias error)
    mbe_bs = (1/n_bs)*np.sum(b_s_mod - b_s_obs)
    
    # Calculate coefficient of variation between modeled and observed 
    # winter balances.
    sqe_bw = np.square(b_w_mod - b_w_obs)
    sum_sqe_bw = np.sum(sqe_bw)    
    sigma_bw = m.sqrt((1/n_bw)*sum_sqe_bw)
    cv_bw = sigma_bw/abs(b_w_obs.mean())
    
    # NSE
    var_bw = np.sum((np.square(b_w_obs - np.mean(b_w_obs))))
    nse_bw = 1 - (sum_sqe_bw/var_bw)
    
    # RMSE
    rmse_bw = m.sqrt(np.sum((b_w_mod- b_w_obs)**2)/n_bw)
    
    # MBE (mean bias error)
    mbe_bw = (1/n_bw)*np.sum(b_w_mod - b_w_obs)
    
    # Calculate coefficient of variation between modeled and observed 
    # annual balances.
    sqe_ba = np.square(b_a_mod - b_a_obs)
    sum_sqe_ba = np.sum(sqe_ba)    
    sigma_ba = m.sqrt((1/n_ba)*sum_sqe_ba)
    cv_ba = sigma_ba/abs(b_a_obs.mean())
    
    # NSE
    var_ba = np.sum((np.square(b_a_obs - np.mean(b_a_obs))))
    nse_ba = 1 - (sum_sqe_ba/var_ba)
    
    # RMSE
    rmse_ba = m.sqrt(np.sum((b_a_mod- b_a_obs)**2)/n_ba)
    
    # MBE (mean bias error)
    mbe_ba = (1/n_ba)*np.sum(b_a_mod - b_a_obs)

    # Return model performance.    
    return cv_bs, cv_bw, cv_ba, nse_bs, nse_bw, nse_ba, mbe_bs, mbe_bw, mbe_ba, rmse_bs, rmse_bw, rmse_ba, b_w_mod, b_s_mod, b_w_obs, b_s_obs

# End of function evaluate_gw_mass_balance()

#%% Function evaluate_point_mass_balance()

def evaluate_point_mass_balance(config: dict, da_accumulation, mb_obs):

    """
    The function evaluate_point_mass_balance() calculates the coefficient of 
    variation between the modelled and observed point mass balances for years 
    and glaciers for which observations are available. 
    
    First, point balance observations are selected based on the start and end
    date of the calibration period. Any observations where coordinates of the
    observation are missing are discarded. For all remaining observations, 
    three accumulation values in the model cell that has a cell center closest
    to the observation coordinate are selected. These values correspond to the 
    time of observation (including last years minimum, the current year 
    minimum and the current year maximum). From these three accumulation
    values the summer, winter and annual point balance in the cell center is 
    calculated. The coefficient of variation between the modelled and observed 
    point balances is calculated using the formula below. 
    
    Calculations:
    cv = sigma/abs(mean(b_meas))
    sigma = sqrt((1/n)sum((b_mod-b_meas)^2)), where n is number of b in series
    
    NOTE! Unsure if we need to bring da_glacier_spec_frac into this 
    function. Currently the function just uses the coordinates of the mass
    balance observations and the year of observation and calculates the mass 
    balance in the cell containing the coordinates of the observations for the
    same year.

    Parameters
    ----------
    config : dict
        Dictionary of model/optimization configuration.
    da_accumulation (time,Y,X) : xarray.DataArray (float)
        DataArray containing total daily accumulation in each cell of the 
        modelled area.
        Coordinates:
        time: datetime64[ns]
            Time index (yearly).
        Y : float
            Y-coordinate of cell centers.
        X : float
            X-coordinate of cell centers.
        Attributes:
        res : float
            Resolution of DEM (cellsize).
    mb_obs : pandas.DataFrame
        Observed seasonal and annual point mass balance.

    Returns
    -------
    cv_bs : float
        Coefficient of variation between modeled and observed point summer 
        mass balance.
    cv_bw : float
        Coefficient of variation between modeled and observed point winter 
        mass balance.
    """   
    
    #%% Evaluate modeled point balances against observed point balances.
    
    # Start and end date for calibration.
    start_time = config['calibration_start_date']
    end_time = config['calibration_end_date']

    # Get start year and end year for calibration.
    calibration_year_start = dt.datetime.strptime(start_time, '%Y-%m-%d').year
    calibration_year_end = dt.datetime.strptime(end_time, '%Y-%m-%d').year
        
    # Get list of glaciers with available observations.
    #id_list = mb_obs["BREID"].unique().tolist() # Does not work for MultiIndex.
    #id_list = mb_obs.index.get_level_values('BREID').unique().tolist() # For MultiIndex
        
    # Get list of calibration years. 
    # NB! For later: This could be a list of non-consecutive years.
    # yr_list = list(range(calibration_year_start, calibration_year_end + 1))
        
    # Get subset of observed point mass balance based on the list 
    # of glaciers for which observations are available and the list of 
    # calibration years. The DataFrame mb_obs is already cropped with the 
    # BREID listed in the glacier_id input text file. 
    #idx = pd.IndexSlice # For Multiindex
    #mb_obs_sub = mb_obs.loc[idx[yr_list,id_list],:] # For Multiindex
    mb_obs_sub = (mb_obs[(mb_obs['Year'] >= calibration_year_start) & 
                         (mb_obs['Year'] <= calibration_year_end)])
    
    # Delete rows from the DataFrame where X and Y coordinates are missing
    # (either equal to inf or nan). Now all point observations remaining in
    # the DataFrame have coordinate values. 
    mb_obs_sub = mb_obs_sub[(mb_obs_sub.X < m.inf) & (mb_obs_sub.Y < m.inf)]
    # Need inplace=True here? Need to test with df containing nan for X & Y. 
    mb_obs_sub = mb_obs_sub.dropna(subset=['X', 'Y'])
    
    # Reset index after slicing DataFrame.
    mb_obs_sub = mb_obs_sub.reset_index(drop=True)
    
    # Initialize DataFrames for storing observed and calculated point balances.
    mb_all = mb_obs_sub.copy()
    mb_all['bw_mod'], mb_all['bs_mod'], mb_all['ba_mod'] = [np.nan, np.nan, 
                                                            np.nan]
    
    # Loop through each entry of the index of mb_obs_sub.
    for i in mb_obs_sub.index:
        
        # Get the coordinates of the point observation.
        x = mb_obs_sub.loc[i]['X']
        y = mb_obs_sub.loc[i]['Y']
        
        # Get the accumulation in the cell with cell center coordinate closest
        # to the point observation coordinates. 
        acc_point = da_accumulation.sel(Y=y, X=x, method="nearest")
    
        # Get the year of the point observation.
        yr = mb_obs_sub.loc[i]['Year']
        
        # Check if dt_prev_year_min_date exists in DataFrame by checking if it
        # is a string. This date does not always exist in the record (e.g. for 
        # the first year of measurements), and will be of type float if nan.
        if type(mb_obs_sub.loc[i]['dt_prev_year_min_date']) == str:
            # If dt_prev_year_min_date exists, get date and convert to 
            # datetime object.
            dt_prev_yr_min = (dt.datetime.strptime(
                mb_obs_sub.loc[i]['dt_prev_year_min_date'], '%d.%m.%Y %H:%M'))     
        else:     
            # If dt_prev_year_min_date does not exist, set to end of previous 
            # hydrological year. 
            dt_prev_yr_min = (dt.datetime.strptime(
                '30.09.' + str(int(yr) - 1) + ' 00:00', '%d.%m.%Y %H:%M'))

        # Get dates of the current year's measurements and convert to 
        # datetime objects.         
        dt_curr_yr_max = (dt.datetime.strptime(
            mb_obs_sub.loc[i]['dt_curr_year_max_date'], '%d.%m.%Y %H:%M'))
        dt_curr_yr_min = (dt.datetime.strptime(
            mb_obs_sub.loc[i]['dt_curr_year_min_date'], '%d.%m.%Y %H:%M'))
        
        # Select value for time stamps.
        min_prev = acc_point.sel(time=dt_prev_yr_min)
        max_curr = acc_point.sel(time=dt_curr_yr_max)
        min_curr = acc_point.sel(time=dt_curr_yr_min)
        
        # Calculate winter balance as the difference between this years
        # maximum and last years mininmum. Convert to m w.e.
        b_w = (max_curr - min_prev)/1e3
        
        # Calculate summer balance as the difference between this years 
        # minimum and this years maximum. Convert to m w.e.
        b_s = (min_curr - max_curr)/1e3
        
        # Calculate annual balance in m w.e.
        b_a = b_w + b_s
        
        # Add modeled point balances to DataFrame.
        mb_all.at[i, 'bw_mod'] = b_w
        mb_all.at[i, 'bs_mod'] = b_s
        mb_all.at[i, 'ba_mod'] = b_a
        
        # *****NOTE*****: Should add model cell coordinate to DataFrame??
        
    # Get modelled and observed summer point balances and remove entries
    # where observed summer point balance does not exist. 
    b_s_obs = mb_all['bs'].to_numpy()
    b_s_mod = mb_all['bs_mod'].to_numpy()
    b_s_mod = b_s_mod[~np.isnan(b_s_obs)]
    b_s_obs = b_s_obs[~np.isnan(b_s_obs)]
        
    # Calculate coefficient of variation between modeled and observed 
    # summer balances.
    ns = len(b_s_obs)
    sqe_bs = np.square(b_s_mod - b_s_obs)
    sum_sqe_bs = np.sum(sqe_bs)    
    sigma_bs = m.sqrt((1/ns)*sum_sqe_bs)
    cv_bs = sigma_bs/abs(b_s_obs.mean())
    
    # Get modelled and observed winter point balances and remove entries
    # where observed winter point balance does not exist. 
    b_w_obs = mb_all['bw'].to_numpy()
    b_w_mod = mb_all['bw_mod'].to_numpy()
    b_w_mod = b_w_mod[~np.isnan(b_w_obs)]
    b_w_obs = b_w_obs[~np.isnan(b_w_obs)]
        
    # Calculate coefficient of variation between modeled and observed 
    # summer balances.
    nw = len(b_w_obs)
    sqe_bw = np.square(b_w_mod - b_w_obs)
    sum_sqe_bw = np.sum(sqe_bw)    
    sigma_bw = m.sqrt((1/nw)*sum_sqe_bw)
    cv_bw = sigma_bw/abs(b_w_obs.mean())
        
    # Get modelled and observed annual point balances and remove entries
    # where observed annual point balance does not exist.   
    #*********************NOTE*********************
    # Perhaps this should be modified such that cv_ba is only
    # calculated for cases where bs AND bw do not exist (or cases where
    # either ba & bs or ba & bw exist). Now this is not an independent 
    # performance measure where bs AND bw exist. 
    b_a_obs = mb_all['ba'].to_numpy()
    b_a_mod = mb_all['ba_mod'].to_numpy()
    b_a_mod = b_a_mod[~np.isnan(b_a_obs)]
    b_a_obs = b_a_obs[~np.isnan(b_a_obs)]
        
    # Calculate coefficient of variation between modeled and observed 
    # annual balances.
    na = len(b_a_obs)
    sqe_ba = np.square(b_a_mod - b_a_obs)
    sum_sqe_ba = np.sum(sqe_ba)    
    sigma_ba = m.sqrt((1/na)*sum_sqe_ba)
    cv_ba = sigma_ba/abs(b_a_obs.mean())
        
    # Return model performance.    
    #return cv_bs, cv_bw, cv_ba
    #return cv_bs, cv_bw
    return b_s_mod, b_w_mod, b_s_obs, b_w_obs

# End of function evaluate_point_mass_balance()

#%% Function evaluate_discharge()

def evaluate_discharge(config: dict, dis_mod, dis_obs):

    """
    The function evaluate_discharge() calculates the Nash-Sutcliffe Efficiency
    between modeled and observed discharge.
    
    First, modelled and observed discharge are selected based on the start and 
    end date of the calibration period. Modelled values are selected based on
    a list of catchment IDs for which observations are available in the given
    time period. The Nash-Sutcliff Efficiency (nse) between the modelled and 
    observed discharge for all available modelled values and the corresponding 
    observations is calculated using the formula below. 

    Calculations:
    nse = 1 - sum((Q_0 - Q_m)^2)/sum((Q_0 - Q_0_mean)^2)

    Parameters
    ----------
    config : dict
        Dictionary of model/optimization configuration.
    dis_mod : panda.DataFrame
        Modeled daily discharge. The index represents time stamps of the 
        modelled discharge. Each column represents daily values for a given
        catchment ID. 
    dis_obs : panda.DataFrame
        Observed daily discharge. The index represents time stamps of the 
        observed discharge. Each column represents daily values for a given
        catchment ID. For time stamps where discharge records are
        not available, the value is nan. 

    Returns
    -------
    nse : float
        Nash-Sutcliffe Efficiency between modeled and observed daily
        discharge.
    """    
    
    #%% Evaluate modeled discharge against observed discharge.
    
    # Start and end date for calibration.
    start_time = config['calibration_start_date']
    end_time = config['calibration_end_date']
    
    # Get subset of modeled and observed discharge to compare to observations.
    # The DataFrames dis_mod and dis_obs are always of equal length (number of
    # rows), and values missing in the discharge record are represented by nan.
    dis_mod_sub = (dis_mod[(dis_mod.index >= start_time) & 
                           (dis_mod.index <= (end_time + ' 12:00:00'))])
    dis_obs_sub = (dis_obs[(dis_obs.index >= start_time) & 
                           (dis_obs.index <= (end_time + ' 12:00:00'))])
    
    # Get list of catchments with available observations. Column names 
    # correspond to catchment IDs. 
    id_list = list(dis_obs_sub.columns)
    
    # Crop DataFrame of modelled discharge to only include modelled discharge
    # for catchments for which there are observations. 
    dis_mod_sub = dis_mod_sub[id_list]
    
    # Get numpy array of values from DataFrames and stack. Shape of arrays is
    # now (number of catchments x number of timesteps, 1).
    dis_mod_flat = np.hstack(np.array(dis_mod_sub.values))
    dis_obs_flat = np.hstack(np.array(dis_obs_sub.values))
    
    # Where observed discharge is nan, drop rows in both arrays.
    dis_mod_flat = dis_mod_flat[~np.isnan(dis_obs_flat)]
    dis_obs_flat = dis_obs_flat[~np.isnan(dis_obs_flat)]
    
    # Calculate Nash-Sutcliffe coefficient between modeled and observed daily 
    # discharge.
    sqe = np.square(dis_obs_flat-dis_mod_flat)
    sum_sqe = np.sum(sqe)
    var_obs = np.sum((np.square(dis_obs_flat-np.mean(dis_obs_flat))))
    nse = 1 - (sum_sqe/var_obs)
    
    return nse

# End of function evaluate_discharge()

#%% Function get_glacier_obs()

def get_glacier_obs(config: dict, name_dir_files: dict, data_type: str):
    
    """
    Function get_glacier_obs() gets observations of mass balance from 
    .csv files based on the type of observation (glacier-wide or point 
    balances) and returns observations as a Pandas DataFrame.
    
    NOTE: get_glacier_obs() currently gets observations for all available years,
    not only simulation period. Change this?
    
    The function gets all available mass balance measurements for all
    glaciers included in the .csv file. It then crops the observations so that
    only the observations of glacier IDs included in 'filename_glacier_id' is
    included in the final DataFrame. It does not crop observations by time
    period, but includes all available observations for the given glaciers. 
    
    Mass balance and discharge observations are read from local files. These 
    files must be stored in the 'filepath_obs' folder. 
    
    Seasonal and annual glacier wide balances for all glaciers in the area
    of interest are stored in a .csv file with name 'massbalance_gw'. Point
    balances (stake measurements) for all glaciers in the area of interest 
    are stored in a .csv file with name 'massbalance_point.csv'. The files 
    must contain the column 'GlacierId'. Glacier-wide mass balance data can be 
    downloaded from NVE glacier portal; 
    http://glacier.nve.no/glacier/viewer/ci/en/. Stake observations can be 
    retreived from NVE upon request.
    
    Parameters
    ----------
    config : dict
        Dictionary of model configuration. 
    name_dir_files : dict
        Dictionary with names of files and directories. 
    data_type : str
        Indicates the type of observation to get. Either point balance 
        ('point') or glacier-wide balances ('gw').

    Returns
    -------
    mb_obs : pandas.DataFrame
        DataFrame of observed winter, summer and annual mass balance.
    """
 
    #%% Get mass balance data from .csv file and format.
    
    # Filepath to observations.
    filepath_obs = name_dir_files['filepath_obs']
    
    # Get list of glacier IDs.
    df_id = pd.read_csv(name_dir_files['filepath_glacier_id'] 
                        + name_dir_files['filename_glacier_id'], sep=';')
    id_list = df_id['BREID'].values.tolist()
    
    if data_type == 'point':
        # Create pandas.DataFrame with year, BREID, location, mass balance 
        # measurements and date of measurements. 'BREID' is the glacier ID. 
        # Stake location is given by 'Y' (UTM north) and 'X' (UTM east), with
        # 'altitude' being the altitude of the stake at measurement. 'Bw' is 
        # the winter balance, 'Bs' is the summer balance and 'Ba' is the
        # annual balance. All balances are point measurements given by a 
        # location (Y, X, altitude). The unit of mass balance is ma-1.
        
        # Get name of file with point balances.
        #filename_mb_obs = 'massbalance_point_UTM33.csv'
        filename_mb_obs = name_dir_files['filename_obs']
        
        # Load all glacier data as pandas.DataFrame. Cells where values are 
        # missing (eg. mass balance measurements or dates) contain nan.
        all_gl_data = pd.read_csv(filepath_obs + filename_mb_obs, sep=';')
        
        # Create column with year of measurment (Year) from column of date of
        # measurement (summer balance).
        all_gl_data['Year'] = pd.DatetimeIndex(
            all_gl_data['dt_curr_year_min_date']).year
        
        # Reorder columns so that 'Year' is the first column.
        cols = all_gl_data.columns.tolist()
        cols = cols[-1:] + cols[:-1]
        all_gl_data = all_gl_data[cols]
        
        # Rename columns.
        all_gl_data = all_gl_data.rename(columns = {'GlacierId': 'BREID',
                                                    'utm_east': 'X',
                                                    'utm_north': 'Y',
                                                    'balance_winter': 'bw',
                                                    'balance_summer': 'bs',
                                                    'balance_netto': 'ba'})
        
        # Crop the DataFrame by selected columns.
        mb_obs = all_gl_data.loc[:,['Year','BREID','X','Y','altitude',
                                    'bw','bs','ba',
                                    'dt_prev_year_min_date',
                                    'dt_curr_year_max_date',
                                    'dt_curr_year_min_date']]
        
        # The DataFrame now consists of observations of several glaciers. 
        # Crop the DataFrame by the given glacier IDs in the area of interest.
        mb_obs = mb_obs[mb_obs.BREID.isin(id_list)]
        
        # Set Year and BREID as index in DataFrame.
        #mb_obs = mb_obs.set_index(['Year','BREID'])
        
    elif data_type == 'gw':
        # Create pandas.DataFrame with year, BREID and mass balance 
        # measurements. # mb_obs has columns 'Year', 'BREID' (glacier ID), and 
        # 'Bw' (winter mass-balance), 'Bs' (summer mass-blance) and 'Ba' 
        # (annual mass-balance). Unit of mass balance is ma-1.
        
        # Get name of file with glacier-wide balances.
        #filename_mb_obs = 'massbalanceData_reference_glaciers.csv'
        filename_mb_obs = name_dir_files['filename_obs']
        
        # Load all glacier data as pandas.DataFrame. Cells where values are 
        # missing (eg. mass balance measurements or dates) contain nan.
        all_gl_data = pd.read_csv(filepath_obs + filename_mb_obs, sep=';')
        
        # Select columns 'Year', 'GlacierId', 'Bw', 'Bs', and 'Ba' from 
        # DataFrame.
        mb_obs = all_gl_data.loc[:,['Year','GlacierId','Bw','Bs','Ba']]
        
        # Rename column GlacierId as BREID. Values in column BREID is of type
        # int.
        mb_obs = mb_obs.rename(columns = {'GlacierId': 'BREID'})
        
        # Sort by year:
        #test_sort = mb_obs.sort_values('Year')
        
        # Convert 'Year' from string to integer (same format as output from 
        # function massBalance()).
        #mb_obs['Year'] = mb_obs['Year'].astype(int)
        
        # Replace ',' in values (str) with '.' and convert from string to float.
        str_cols = ['Bw','Ba','Bs']
        mb_obs[str_cols] = mb_obs[str_cols].replace(',', '.', regex=True)
        mb_obs[str_cols] = mb_obs[str_cols].astype(float)
        
        # The DataFrame now consists of observations of several glaciers. 
        # Crop the DataFrame by the given glacier IDs in the area of interest.
        mb_obs = mb_obs[mb_obs.BREID.isin(id_list)]
        
        # Set Year and BREID as index in DataFrame.
        mb_obs = mb_obs.set_index(['Year','BREID'])
        
        # Note:
        # mb_obs is now on the same form as df_mass_balance, the output 
        # DataFrame of the function massBalance(). Both are MultiIndex 
        # DataFrames with 'Year' as first index and 'BREID' as second index.
    
    # Get calving data for Austdalsbreen.
    elif data_type == 'calving':
        
        # Austdalsbreen (BREID 2478) is the only glacier with calving. 
        id_list = [2478]

        # Create pandas.DataFrame with year, BREID and mass balance 
        # measurements. # mb_obs has columns 'Year', 'BREID' (glacier ID), and 
        # 'Bcalv' (calving loss). Unit of mass balance is ma-1.
        
        # Get name of file with glacier-wide balances.
        #filename_mb_obs = 'massbalanceData_reference_glaciers.csv'
        filename_mb_obs = name_dir_files['filename_obs']
        
        # Load all glacier data as pandas.DataFrame. Cells where values are 
        # missing (eg. mass balance measurements or dates) contain nan.
        all_gl_data = pd.read_csv(filepath_obs + filename_mb_obs, sep=';')
        
        # Select columns 'Year', 'GlacierId', 'Bw', 'Bs', and 'Ba' from 
        # DataFrame.
        mb_obs = all_gl_data.loc[:,['Year','GlacierId','Area','Bcalv']]
        
        # Rename column GlacierId as BREID. Values in column BREID is of type
        # int.
        mb_obs = mb_obs.rename(columns = {'GlacierId': 'BREID'})
        
        # Replace ',' in values (str) with '.' and convert from string to float.
        str_cols = ['Area','Bcalv']
        mb_obs[str_cols] = mb_obs[str_cols].replace(',', '.', regex=True)
        mb_obs[str_cols] = mb_obs[str_cols].astype(float)
        
        # The DataFrame could now consist of observations of several glaciers. 
        # Crop the DataFrame by the given glacier IDs in the area of interest.
        mb_obs = mb_obs[mb_obs.BREID.isin(id_list)]
        
        # Set Year and BREID as index in DataFrame.
        mb_obs = mb_obs.set_index(['Year','BREID'])

    else:
        raise Exception('Please choose data type point (point) or ' +
              'gw (glacier-wide) for calibration.')
    
    # Return observations as pandas.Dataframe.
    return mb_obs

# End of function get_glacier_obs()

#%% Function get_discharge_obs()

def get_discharge_obs(config: dict, name_dir_files: dict):
    
    """
    Function get_discharge_obs() gets observations of discharge from .csv files 
    based on the catchment IDs (vassdragNr) listed in "filename_catchment_id"
    and returns observations as a Pandas DataFrame.
    
    Discharge observations are read from local files. These files must be 
    stored in the 'filepath_obs' folder. Files should be named with the 
    catchment ID (vassdragNr) closest to the discharge station on the form
    "dischargeData_vassdragNr.txt". For example should discharge data for 
    station 	Nigardsbreelv (station ID 76.7.0) which is located in the 
    catchment with catchment ID 076.EZ be stored as 
    'dischargeData_076.EZ.txt'.
    
    The function uses the list of catchments from 'filename_catchment_id' to 
    check if there are discharge observations available for the given 
    catchments. It then selects the available discharge observations for each
    catchment within the simulation period (not only calibration period). 
    
    Discharge data can be downloaded from NVE application Sildre; 
    https://sildre.nve.no/sildre/.
    
    Parameters
    ----------
    config : dict
        Dictionary of model configuration. 
    name_dir_files : dict
        Dictionary with names of files and directories. 
        
    Returns
    -------
    dis_obs : pandas.DataFrame
        DataFrame of observed daily discharge for the given catchments.
    """
 
    #%% Get discharge data from .txt file and format.    

    # Filepath and filename of list of catchment IDs (vassdragNr).
    filedir_id = name_dir_files['filepath_catchment_id']
    id_file = name_dir_files['filename_catchment_id']

    # Read the file with catchment IDs into a DataFrame.
    df_id = pd.read_csv(filedir_id + id_file)
    
    # Get the list of catchment IDs (str).
    id_list = df_id['vassdragNr'].values.tolist()

    # Create a time index of daily timestamps from the start of calibration to 
    # the end of calibration.
    time_idx = pd.date_range(config['simulation_start_date']+' 12:00:00',
                             config['simulation_end_date']+' 12:00:00', 
                             freq='D')#, name='Timestamp')
    
    # Create empty Dataframe with time_idx as index, but with no columns.
    dis_obs = pd.DataFrame(index=time_idx)
    
    # Filepath to observations.
    filepath_obs = name_dir_files['filepath_obs']
    
    # Get the discharge records for the given catchments where available, and
    # add the values for the given time stamp and catchment ID into a Pandas
    # DataFrame. Only catchments that have an available discharge record 
    # (saved as a .txt file in the 'filepath_obs' folder; see function 
    # description) are included, others are omitted from the output DataFrame. 
    for i in range(0, len(id_list)):
    
        # Get the name of the discharge data file from id_list.
        filename_dis_obs = 'dischargeData_' + str(id_list[i]) + '.txt'
        
        # If the filename exists (e.g. the catchment has a discharge record
        # saved as a .txt file in the 'filepath_obs' folder; see function 
        # description), get the available discharge data for the given
        # calibration time period and add it to dis_obs. If a filename does 
        # not exist, move to the next one.
        if os.path.isfile(filepath_obs + filename_dis_obs):
            
            # Add empty column to DataFrame with catchment ID as column name.
            dis_obs[id_list[i]] = np.nan
            
            # Load the discharge data as pandas.Series. The function input 
            # squeeze=True loads the data with one column as a Pandas Series. 
            # If squeeze=False, the data is loaded as a DataFrame.
            dis_series = pd.read_csv(filepath_obs + filename_dis_obs, sep=';', 
                                     index_col = 'Timestamp', squeeze=True)
            
            # Convert index from str to pandas.Timestamp.
            dis_series.index = pd.to_datetime(dis_series.index)
            
            # Get the start and end time of the discharge series.
            dis_series_start = dis_series.index[0]
            dis_series_end = dis_series.index[-1]
            
            # If the discharge series starts before and ends after the 
            # calibration time index, or they are equal.
            if dis_series_start <= time_idx[0] and dis_series_end >= time_idx[-1]:
                start_date = time_idx[0]
                end_date = time_idx[-1]
            # If the discharge series starts before or at the same time, and 
            # ends before the calibration time index.
            elif dis_series_start <= time_idx[0] and dis_series_end < time_idx[-1]:
                start_date = time_idx[0]
                end_date = dis_series_end
            # If the discharge series starts after and ends after or at the 
            # same time as the calibration time index.
            elif dis_series_start > time_idx[0] and dis_series_end >= time_idx[-1]:
                start_date = dis_series_start
                end_date = time_idx[0]
            # If the discharge series starts after and ends before the 
            # calibration time index.
            else:
                start_date = dis_series_start
                end_date = dis_series_end
                
            # Create a list of time stamps from start_date to end_date.
            time_list = pd.date_range(start_date, end_date)
            
            # Fill values from the discharge series for the given time list
            # into the catchment ID column in the output DataFrame. For
            # time stamps where there is no discharge record, the value is 
            # nan.
            dis_obs[id_list[i]].loc[time_list] = dis_series.loc[time_list]
        
    # Return observations as pandas.Dataframe.
    return dis_obs

# End of function get_discharge_obs()

#%% End of parameter_optimization.py
