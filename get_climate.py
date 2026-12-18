# -*- coding: utf-8 -*-
"""
Created on Fri Jan  8 14:34:11 2021

@author: kasj

-------------------------------------------------------------------
Mass-balance model
-------------------------------------------------------------------

Loads and caches gridded climate data for model areas, and provides 
bias and lapse rate corrected temperature and precipitation.

"""

#%% Libraries

# Standard libraries
import os

# External libraries
import numpy as np
import xarray as xr

# Internal libraries

#%% Function get_climate()

def get_climate(Y_coordinates, X_coordinates, mask_ca_1, year: str, name_dir_files: dict, rcp, climate_model='kss', return_model_h=False, future=False):
    
    """
    Load daily temperature and precipitation for the requested model year and area.

    The function loads a cached, cropped climate NetCDF file when available.
    Otherwise, it reads the selected climate source, crops it to the supplied
    coordinates, and saves the cropped data. It then selects the nearest
    climate grid cells for the model coordinates, applies the catchment mask,
    and caches the resulting arrays as NumPy files. The returned temperature
    and precipitation arrays contain only cells inside the catchment mask.
    
    Parameters
    ----------
    Y_coordinates : numpy.ndarray
        Y coordinates of the model-grid cell centers.
    X_coordinates : numpy.ndarray
        X coordinates of the model-grid cell centers.
    mask_ca_1 : numpy.ndarray
        Catchment mask aligned with the model grid. Used to select the cells
        included in the returned arrays.
    year : str
        Calendar year to load, as a string.
    name_dir_files : dict
        Paths and filenames for climate NetCDF files and cached NumPy arrays.
    rcp : str
        Climate scenario identifier, such as "hist", "rcp45", or
        "rcp85".
    climate_model : str, default 'kss'
        Climate data source. "seNorge" uses seNorge data; other values use
        the configured local climate data.
    return_model_h : bool
        If True, include the climate-model elevation as the third returned
        array.
    future : bool, default False
        Select future-simulation climate-file naming and handling.

    Returns
    -------
    tuple of numpy.ndarray
        "(temperature, precipitation, model_elevation)". Temperature and
        precipitation are daily arrays with shape "(n_days, n_masked_cells)".
        "model_elevation" has shape "(n_masked_cells,)" when
        "return_model_h" is True; otherwise the third tuple item is None.
    """

    #%% Get filepath & filename.
    
    # Filepath to file storage.
    filepath_clim_data = name_dir_files['filepath_climate_data']
    
    # Name of netCdf file to load or store.
    if rcp=='hist':
        filename = name_dir_files['filename_climate_data'] + '_' + year + '.nc'
        filename_temp = name_dir_files['filepath_temp_prec_raw'] + 'temp_sn_' + year + '.npy'
        filename_prec = name_dir_files['filepath_temp_prec_raw'] + 'prec_sn_' + year + '.npy'

    elif future==True:
        if int(year) < 2021:
            filename = name_dir_files['filename_climate_data'] + '_' + year + '.nc'
        else:
            filename = 'future_job_all_ref_smb_ECEARTH_CCLM_' + rcp + '_' + year + '.nc'
        # Name of numpy file with temperature to load or store.
        filename_temp = name_dir_files['filepath_temp_prec_raw'] + 'temp_sn_'+rcp+'_' + year + '.npy'
        # Name of numpy file with precipitation to load or store.
        filename_prec = name_dir_files['filepath_temp_prec_raw'] + 'prec_sn_'+rcp+'_' + year + '.npy'
   
    else:
        filename = name_dir_files['filename_climate_data'] + '_'+rcp+'_' + year + '.nc'
        # Name of numpy file with temperature to load or store.
        filename_temp = name_dir_files['filepath_temp_prec_raw'] + 'temp_sn_'+rcp+'_' + year + '.npy'
        # Name of numpy file with precipitation to load or store.
        filename_prec = name_dir_files['filepath_temp_prec_raw'] + 'prec_sn_'+rcp+'_' + year + '.npy'
    
    # Name of numpy file with elevation of seNorge model.
    filename_elev = name_dir_files['filepath_temp_prec_raw'] + 'elev_sn.npy'

    if climate_model == 'seNorge':
        # Name of filepath of seNorge model DEM.
        filepath_dem = 'https://thredds.met.no/thredds/dodsC/senorge/geoinfo/seNorge2018_dem_UTM33.nc'
    else:
        filepath_dem = name_dir_files['filepath_dem_base'] + name_dir_files['filename_dem_base']

    #%% Load (and save) climate Dataset.
    
    # While the filename does not exist in filepath, get the seNorge_2018 
    # dataset for the specified year from thredds.met.no, extract the data 
    # inside coordinates of the center of the corner cells (with buffer) in 
    # ds_geo and save as filename in filepath.
    while not os.path.isfile(filepath_clim_data + filename):
        
        if climate_model == 'kss':
            # Get KSS climate data source file (must be added manually to folder and 
            # updated depending on if hist, rcp45 or rcp85 is used).
            
            if rcp=='rcp45':
                filepath = filepath_clim_data + 'rcp45_ECEARTH_CCLM_' + year + '.nc'
            elif rcp=='rcp85':
                filepath = filepath_clim_data + 'rcp85_ECEARTH_CCLM_' + year + '.nc'
            else:
                filepath = filepath_clim_data + 'hist_ECEARTH_CCLM_' + year + '.nc'
        else:
            # Filepath to seNorge_2018 dataset on thredds.met.no.
            filepath= ('https://thredds.met.no/thredds/dodsC/senorge/seNorge_2018/Archive/seNorge2018_' 
                       + year +'.nc')
            
        # Get the cell center coordinates of the north, south, west and east 
        # corners cell of the area from ds_geo. These coordinates are the 
        # first and last entries in X and Y. 
        bound_n = Y_coordinates.astype(int)[0]
        bound_s = Y_coordinates.astype(int)[(len(Y_coordinates)-1)]
        bound_w = X_coordinates.astype(int)[0]
        bound_e = X_coordinates.astype(int)[(len(X_coordinates)-1)]
    
        # Read the seNorge_2018 file from thredds.met.no into a Dataset.
        with xr.open_dataset(filepath_dem, engine='netcdf4') as ds_model_dem:
            
            if climate_model == 'kss':
                ds_model_dem = ds_model_dem.rename({'elevation':'model_height'})
                ds_model_dem = ds_model_dem.drop_vars(["crs"])
                ds_model_dem = ds_model_dem.drop_vars(["lat","lon"])
                # Fill zeros in cells with nan
                ds_model_dem = ds_model_dem.fillna(0)

            if climate_model == 'seNorge':
                # Rename coordinates of 'elevation' variable in DataSet to 
                # correspond to climate data coordinates.
                ds_model_dem = ds_model_dem.rename({'easting':'X','northing':'Y',
                                                    'elevation':'model_height'})
            
            # Get the cellsize of the climate data.
            cellsize = ds_model_dem.X[1].values - ds_model_dem.X[0].values
            
            # Extract a cropped Dataset by the bounding box coordinates. Add 
            # an extra buffer of cellsize/2 to the coordinates. The method
            # da.sel(x=slice(x1,x2)) choses all inclusive cells (not nearest),
            # so the buffer is needed to ensure that all relevant climate 
            # cells are included. 
            ds_dem_cropped = ds_model_dem.sel(X=slice(bound_w - cellsize/2, 
                                                      bound_e + cellsize/2),
                                              Y=slice(bound_n + cellsize/2, 
                                                      bound_s - cellsize/2))
            # Close files.
            ds_model_dem.close()
        
        # Read the seNorge_2018 file from thredds.met.no into a Dataset.
        with xr.open_dataset(filepath, engine='netcdf4') as ds_clim:
            
            if climate_model == 'kss':
                
                if rcp=='rcp45':
                    ds_clim = ds_clim.drop_vars(["projection_utm",
                                                 "air_temperature__map_rcp45_daily",
                                                 "lat", "lon"])   
                    
                elif rcp=='rcp85':
                    ds_clim = ds_clim.drop_vars(["projection_utm",
                                                 "air_temperature__map_rcp85_daily",
                                                 "lat", "lon"])   
                else:
                    ds_clim = ds_clim.drop_vars(["projection_utm",
                                                 "air_temperature__map_hist_daily",
                                                 "lat", "lon"])              
            
            # Extract a cropped Dataset by the bounding box coordinates. Add 
            # an extra buffer of cellsize/2 to the coordinates. The method
            # da.sel(x=slice(x1,x2)) choses all inclusive cells (not nearest),
            # so the buffer is needed to ensure that all relevant climate 
            # cells are included. 
            ds_clim_cropped = ds_clim.sel(X=slice(bound_w - cellsize/2, 
                                                  bound_e + cellsize/2),
                                          Y=slice(bound_n + cellsize/2, 
                                                  bound_s - cellsize/2))
            
            ds_clim_cropped = xr.merge([ds_clim_cropped, ds_dem_cropped])
            
            # Save as local netCdf file.
            ds_clim_cropped.to_netcdf(filepath_clim_data + filename)

            # Close files.
            ds_clim_cropped.close()
            ds_clim.close()
            ds_model_dem.close()
    
    # If the .npy files of raw temperature and precipitation for the given
    # area and resolution are not on disk, get temperature and precipitation
    # from the netCDF climate files and save as .npy files in the given paths.
    # If the model resolution is higher than the seNorge resolution (1x1 km)
    # the nearest cell climate data is selected for a given model cell. 
    while not os.path.isfile(filename_temp):
    
        # Get Dataset from filepath and return.   
        with xr.open_dataset(filepath_clim_data + filename) as ds_clim_cropped:
        
            ds_clim_cropped.load()
        
            # Get temperature data for the entire year, resampled to DEM grid.
            da_temp_raw = ds_clim_cropped.tg.sel(X=X_coordinates,
                                                 Y=Y_coordinates,
                                                 method = "nearest")
            
            # Get precipitation data for the entire year, resampled to DEM
            # grid.
            da_prec_raw = ds_clim_cropped.rr.sel(X=X_coordinates,
                                                 Y=Y_coordinates,
                                                 method = "nearest")
        
            # Convert seNorge temperature data to numpy array.
            temp_raw_np = np.array(da_temp_raw.values)
            
            # Array of temperature masked with cells part of catchment. All other
            # cells are nan. 
            temp_masked = np.multiply(temp_raw_np, mask_ca_1)
        
            # Create vector of temperatures with nans removed.
            temp_raw_vec = temp_masked[~np.isnan(temp_masked)]
            
            # Get the number of days of the given year (rows) and number of cells in
            # the catchment mask (columns).
            n_rows = temp_masked.shape[0]
            n_cols = int(np.nansum(mask_ca_1))
            
            # Reshape temperature vector to matrix with size n_rows, n_cols.
            temp_raw = np.reshape(temp_raw_vec, (n_rows,n_cols))
            
            # Save raw temperature data as .npy file.
            with open(filename_temp, 'wb') as f_t:
                np.save(f_t, temp_raw, allow_pickle=True)
                f_t.close()
        
            # Convert seNorge precipitation data to numpy array.
            prec_raw_np = np.array(da_prec_raw.values) 
            
            # Array of precipitation masked with cells part of catchment. All other
            # cells are nan. 
            prec_masked = np.multiply(prec_raw_np, mask_ca_1)
        
            # Create vector of precipitation with nans removed.
            prec_raw_vec = prec_masked[~np.isnan(prec_masked)]
            
            # Reshape precipitation vector to matrix with size n_rows, n_cols.
            prec_raw = np.reshape(prec_raw_vec, (n_rows,n_cols))
            
            # Save raw precipitation data as .npy file.
            with open(filename_prec, 'wb') as f_p:
                np.save(f_p, prec_raw, allow_pickle=True)
                f_p.close()
        
            # Return the (resampled) elevation of the seNorge model
            # for later elevation correction of raw temperature and 
            # precipitation to model elevation.
            while not os.path.isfile(filename_elev):
                model_h = np.array(ds_clim_cropped.model_height.sel(X=X_coordinates, 
                                                                    Y=Y_coordinates,
                                                                    method = "nearest").values)
                
                # Array of precipitation masked with cells part of catchment. All other
                # cells are nan. 
                model_h_masked = np.multiply(model_h, mask_ca_1)
        
                # Create vector of precipitation with nans removed.
                model_h_vec = model_h_masked[~np.isnan(model_h_masked)]
                
                # Save elevation data as .npy file.
                with open(filename_elev, 'wb') as f_e:
                    np.save(f_e, model_h_vec, allow_pickle=True)
                    f_e.close()                                                    
            
            ds_clim_cropped.close()
        
    # Get raw temperature data from .npy file.     
    with open(filename_temp, 'rb') as f_t_ret:
        temp_raw_ret = np.load(f_t_ret)
    
    # Get raw precipitation data form .npy file.    
    with open(filename_prec, 'rb') as f_p_ret:
        prec_raw_ret = np.load(f_p_ret)
        
        # If return_model_h is True, return seNorge model elevation,
        # otherwise return only temperature and precipitation.
        # The seNorge model elevation should only be returned in the 
        # first year of simulation.
        if return_model_h == True:
            
            # Get elevation data from .npy file.
            with open(filename_elev, 'rb') as f_e_ret:
                model_h_ret = np.load(f_e_ret)
                                                              
            return(temp_raw_ret, prec_raw_ret, model_h_ret)
       
        else:
            
            return(temp_raw_ret, prec_raw_ret, None)
        
# End of function get_climate()

#%% Function adjust_temp()

def adjust_temp(seNorge_temp, dem_elev, seNorge_elev, temp_bias, temp_w_bias, temp_lr):

    """
    Correct daily seNorge temperatures for bias and DEM-climate model elevation difference.

    Applies global temperature bias correction and a monthly lapse rate to adjust
    temperatures from the seNorge model elevation to the DEM elevation. The winter temperature bias is additionally applied to January,
    February, and December. The lapse-rate correction is
    "temp_lr[month] * (dem_elev - seNorge_elev) / 100".
    
    Parameters
    ----------
    seNorge_temp : numpy.ndarray, shape (n_days, n_cells)
        Daily seNorge temperatures for the area and year.
    dem_elev : numpy.ndarray, shape (n_cells,)
        Elevation of the mass-balance model grid, in metres.
    seNorge_elev : numpy.ndarray, shape (n_cells,)
        Elevation of the seNorge climate model grid, in metres.
    temp_bias : float
        Temperature bias correction applied to all months, in degrees Celsius.
        Global temperature bias correction, in degrees Celsius.
    temp_w_bias : float
        Additional winter temperature bias applied in January, February, and
        December, in degrees Celsius.
    temp_lr : array-like, length 12
        Monthly temperature lapse rates in degrees Celsius per 100 m. Negative
        values indicate lower temperatures at higher elevations.

    Returns
    -------
    numpy.ndarray, shape (n_days, n_cells)
        Daily temperatures corrected for bias and the difference between the
        DEM and seNorge elevations.
    """    
    
    # Get the number of days in each month in the current year based on the total number of days. 
    if seNorge_temp.shape[0]==366:
        days_in_month = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] # If leap year
        jan_feb = 31 + 29
        dec = 31
    else:
        days_in_month = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        jan_feb = 31 + 28
        dec = 31

    # Make array of lapse rate for each day given the month number.
    mask_lr = np.repeat(temp_lr, days_in_month).reshape(seNorge_temp.shape[0])
    mask_lr = np.expand_dims(mask_lr, axis=(1))

    # Elevation difference between DEM and climate model DEM.
    dem_diff = np.subtract(dem_elev, seNorge_elev)
    dem_diff = np.expand_dims(dem_diff, axis=(0))
 
    # Adjust seNorge model temperature to DEM with temperature lapse rate 
    # [C(100m)-1] and elevation difference between DEM and seNorge model.
    temp_adj = seNorge_temp + temp_bias + np.multiply(mask_lr, dem_diff) / 100
    
    # With winter temperature bias correction.
    temp_adj[0:jan_feb,:] = temp_adj[0:jan_feb,:] + temp_w_bias
    temp_adj[-dec,:] = temp_adj[-dec,:] + temp_w_bias
    
    return(temp_adj)

# End of function adjust_temp()

#%% Function adjust_prec()

def adjust_prec(seNorge_prec, dem_elev, seNorge_elev, prec_cf, prec_lr):

    """
    Correct precipitation with global bias correction and the DEM–climate model elevation difference (if any).

    The correction is applied as a global multiplicative bias correction factor and an elevation-dependent lapse rate, according to
    "prec_adj = seNorge_prec * prec_cf * (1 + prec_lr * (dem_elev - seNorge_elev) / 100)".
    The lapse rate is specified per 100 m and is positive when precipitation increases with elevation.
    If seNorge DEM is used, elevation difference is zero and lapse rate correction is not applied.

    Parameters
    ----------
    seNorge_prec : numpy.ndarray
        Precipitation values for the area and time step.
    dem_elev : numpy.ndarray
        Elevation of the mass-balance model grid, in metres.
    seNorge_elev : numpy.ndarray
        Elevation of the seNorge climate model grid, in metres. Must be
        compatible in shape with "dem_elev".
    prec_cf : float
        Multiplicative global precipitation correction factor.
    prec_lr : float
        Precipitation lapse rate per 100 m; positive values increase
        precipitation with elevation.

    Returns
    -------
    numpy.ndarray
        Precipitation corrected for the global factor and elevation
        difference.
    """    
    
    # Get the elevation difference between DEM and climate model DEM.
    dem_diff = np.subtract(dem_elev, seNorge_elev)
        
    # Apply global precipitation correction to seNorge precipitation.
    seNorge_prec = np.multiply(seNorge_prec, prec_cf)
 
    # Adjust seNorge precipitaton to DEM with precipitation lapse rate 
    # [(-)(100m)-1] and elevation difference between DEM and seNorge model.
    prec_adj = seNorge_prec + np.multiply(
        (np.multiply(prec_lr, dem_diff) / 100), seNorge_prec)    
 
    # Return precipitation on the given day after correction.
    return(prec_adj)

# End of function adjust_prec()

#%% End of get_climate.py
