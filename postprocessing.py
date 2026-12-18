# -*- coding: utf-8 -*-
"""
Created on Mon Jan 11 09:43:24 2021

@author: kasj

-------------------------------------------------------------------
Mass-balance model
-------------------------------------------------------------------

Postprocessing utilities for glacier-specific and gridded mass balance,
elevation-based downscaling, internal ablation, discharge, and ice thickness.

"""

#%% Libraries

# Standard libraries

# External libraries
import numpy as np
import xarray as xr
import pandas as pd
import datetime as dt
#from memory_profiler import profile
from numba import jit, prange
import numexpr as ne
from scipy import stats
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.plot import show
from rasterio import Affine as A
from scipy.interpolate import interp2d
from sklearn.linear_model import LinearRegression
from matplotlib import pyplot as plt

# Internal libraries
#%% Function get_glacier_mass_balance_upd()

def get_glacier_mass_balance_upd(accumulation, da_gl_spec_frac, gl_id, year: int, first_yr: int, start_date_ordinal: int):   

    """
    Calculate glacier-specific winter, summer, and annual mass balance for a year.

    For years after the first simulation year, the function selects daily
    accumulation from March 31 of the previous year through October 31 of the
    requested year. It weights accumulation by each glacier's fractional mask
    on October 1 of the previous year, then derives winter and summer balances
    from the minimum and maximum values in fixed index windows. Annual balance
    is the sum of winter and summer balance. Results are converted from
    millimetres to metres water equivalent.

    The first simulation year returns NaN for all balances.

    Parameters
    ----------
    accumulation : array-like, shape (time, Y, X)
        Daily accumulated mass balance for each grid cell.
    da_gl_spec_frac : xarray.DataArray, dimensions (BREID, time, Y, X)
        Glacier-specific cell fractions, indexed by glacier and date.
    gl_id : sequence
        Glacier IDs; determines the number of rows in the returned array.
    year : int
        Year for which to calculate the balances.
    first_yr : int
        First year of the simulation.
    start_date_ordinal : int
        Ordinal date corresponding to the first time step in `accumulation`.

    Returns
    -------
    numpy.ndarray, shape (len(gl_id), 3)
        Balances by glacier, with columns for winter, summer, and annual
        balance, in metres water equivalent.
    """
    
    # Initialize array of balances for the given year, for each glacier in 
    # gl_id. Fill with nan because the first year will always be nan as the
    # balance cannot be computed. 
    mb = np.empty((len(gl_id),3), dtype=np.float32)
    mb.fill(np.nan)
    
    # If year is not the first year of simulation, compute balances. If 
    # year is first year of simulation, return array of nan.
    if year != first_yr:
        
        # Get start and end of period for calculation.
        start_date = dt.datetime.strptime(str(year-1) + '-03-31', '%Y-%m-%d')
        end_date = dt.datetime.strptime(str(year) + '-10-31', '%Y-%m-%d')
        hyd_yr = dt.datetime.strptime(str(year-1) + '-10-01', '%Y-%m-%d')
        idx_start_ord = dt.datetime.toordinal(start_date)
        idx_end_ord = dt.datetime.toordinal(end_date)
        idx_start = idx_start_ord - start_date_ordinal
        idx_end = idx_end_ord - start_date_ordinal + 1
        
        # Crop accumulation DataArray with start and end dates of hydrological 
        # year and convert to numpy array. Expand dimensions for
        # multiplication.
        glacier_acc = accumulation[idx_start:idx_end,:,:]
        ###glacier_acc = np.array(da_acc.sel(time = slice(start_date, 
        ###                                           end_date)).values)
        ###glacier_acc = np.expand_dims(glacier_acc, axis=0)
        glacier_acc = np.expand_dims(glacier_acc, axis=0)

        # Get all glacier masks for the given hydrological year (the 
        # hydrological year that has just ended). Expand dimensions for
        # multiplication.
        mask_glacier_all = np.array(da_gl_spec_frac.sel(time = hyd_yr).values)
        mask_glacier_all = np.expand_dims(mask_glacier_all, axis=1)
                
        # Get accumulation over each specific glacier for the given
        # hydrological year by multiplying specific glacier masks with the 
        # accumulation grid.
        gl_spec_acc = ne.evaluate("""glacier_acc * mask_glacier_all""".replace(" ",""))
        #gl_spec_acc = np.multiply(glacier_acc, mask_glacier_all)
        
        # Sum accumulation over all cells of each specific glacier.
        #glacier_acc = ne.evaluate("""sum(gl_spec_acc_ne, 2)""", {'gl_spec_acc_ne': ne.evaluate("""sum(gl_spec_acc, 3)""")})       
        glacier_acc_d = gl_spec_acc.sum(axis=(2,3)) / mask_glacier_all.sum(axis=(2,3))
        
        # Winter balance is max accumulation over the current hydrological 
        # year minus the minimum value during the previous years ablation
        # period.
        mb[:,0] = (np.amax(glacier_acc_d[:,-365:None],axis=1) 
                    - np.amin(glacier_acc_d[:,None:(365-90)],axis=1))
        
        # Summer balance is the minimum acccumulation over this years  
        # ablation period minus the maximum value during the current 
        # hydrological year.
        mb[:,1] = (np.amin(glacier_acc_d[:,365:None], axis=1) 
                       - np.amax(glacier_acc_d[:,-365:None], axis=1))
        
        # Annual balance is sum of winter and summer balance.
        mb[:,2] = mb[:,0] + mb[:,1]
        
        # Convert balances to m w.e.
        mb = mb/1e3
        
    # Return array of mass balances. Will be nan for first year.
    return mb

# End of function get_glacier_mass_balance_upd()

#%% Function get_ds_glacier_mass_balance_pergla()

def get_ds_glacier_mass_balance_pergla(config, accumulation, mask_glacier_1_gridded, elev, elev_hr, gl_spec_frac_hr, gl_id, year: int, first_yr: int, start_date_ordinal: int, geoinfo: tuple, geoinfo_hr: tuple):   

    """
    Calculate and downscale glacier-specific winter, summer, and annual
    mass balance for one year.

    The statistical downscaling follows Noel et al. (2016). For each glacier,
    the function derives coarse-grid winter and summer mass-balance fields
    from daily accumulation over March 31 of the previous year through
    October 31 of the requested year. For each glacier-covered coarse cell, it
    fits a local linear relationship between mass balance and elevation,
    mb_c = a_c + b_c * h_c, using that cell and glacier-covered neighbors in
    a 3-by-3 neighborhood (up to nine cells). The intercept is set so the
    relationship passes through the coarse-cell mass balance and elevation.

    Missing regression coefficients are filled from neighboring valid
    coefficients. The coarse-grid coefficients are then interpolated to the
    high-resolution grid and applied to its elevation,
    mb_h = a_h + b_h * h_h, to estimate distributed winter and summer
    balances. These are combined into annual balance, averaged over each
    glacier's high-resolution fractional mask, and converted from millimetres
    to metres water equivalent.

    For manual glacier-mask updates, the mask date is selected from
    `config['map_years']`; otherwise, the mask for October 1 of the previous
    year is used. The first simulation year returns NaN for all balances.

    Parameters
    ----------
    config : mapping
        Model configuration. Manual glacier-mask updates use the
        `update_glacier_mask`, `update_mask_type`, and `map_years` settings.
    accumulation : array-like, shape (time, Y_coarse, X_coarse)
        Daily accumulated mass balance on the coarse grid, in millimetres
        water equivalent.
    mask_glacier_1_gridded : array-like, shape (glacier, Y_coarse, X_coarse)
        Binary coarse-grid glacier masks, one per glacier.
    elev : array-like, shape (Y_coarse, X_coarse)
        Coarse-grid elevation.
    elev_hr : array-like, shape (Y_high, X_high)
        High-resolution elevation.
    gl_spec_frac_hr : array-like, shape (glacier, Y_high, X_high)
        High-resolution fractional glacier masks, one per glacier.
    gl_id : sequence
        Glacier IDs corresponding to the glacier dimension of the masks.
    year : int
        Year for which to calculate the balances.
    first_yr : int
        First year of the simulation.
    start_date_ordinal : int
        Ordinal date corresponding to the first time step in `accumulation`.
    geoinfo : tuple
        Coarse-grid coordinates and cell size: (Y, X, cell size).
    geoinfo_hr : tuple
        High-resolution coordinates and cell size: (Y, X, cell size).

    Returns
    -------
    numpy.ndarray, shape (len(gl_id), 3)
        Winter, summer, and annual balance for each glacier, in metres water
        equivalent. The first simulation year contains NaN values.
    """
    
    # Initialize array of balances for the given year, for each glacier in 
    # gl_id. Fill with nan because the first year will always be nan as the
    # balance cannot be computed. 
    mb = np.empty((len(gl_id),3), dtype=np.float32)
    mb.fill(np.nan)
        
    # Get source and destination coordinates.
    Y_c = geoinfo[0]
    X_c = geoinfo[1]
    Y_h = geoinfo_hr[0]
    X_h = geoinfo_hr[1]

    # Get source and destination cellsize.
    cellsize_c = geoinfo[2]
    cellsize_h = geoinfo_hr[2]
    coarseness = cellsize_h/cellsize_c
        
    def get_mb_regression(mb, h, gl_mask_1, r_win, c_win):
        
        """
        Find regression coefficients a and b in the 
        equation y = a + bx. First find b by regression to 
        current cell and and adjoining cells (3-9 cells in total).
        Then find a by using y and h in current cell and
        a = y - bx.

        Parameters
        ----------
        mb : np.array
            Array with values on which to perform regression (y).
        h : np.array
            Array with x variable.
        gl_mask_1: np.array
            Array with glacier mask to determine cells part of 
            glacierized area.
        
        Returns
        -------
        a : np.array
            Array of regression coefficient a.
        b : np.array
            Array of regression coefficient b.
        """
        rows, cols = gl_mask_1.shape
        indices = np.arange(0, rows * cols).reshape(rows, cols)
        indices[gl_mask_1 < 1] = 0
        indices_flat = indices[indices != 0]
        mb_flat = mb.flatten()
        h_flat = h.flatten()
        b = np.empty((mb_flat.shape))
        b.fill(np.nan)
        a = np.empty((mb_flat.shape))
        a.fill(np.nan)

        for i in range(0, len(indices_flat)):
            idx = indices_flat[i]
            indices_sub = np.array([idx-1, idx, idx+1, (idx+cols-1),(idx+cols),(idx+cols+1), (idx-cols-1),(idx-cols),(idx-cols+1)])
            indices_sub = indices_sub[np.isin(indices_sub, indices_flat)]
            mb_sub = mb_flat[indices_sub]
            h_sub = h_flat[indices_sub]
            res = stats.linregress(h_sub, mb_sub)
            b[idx] = res.slope
            a[idx] = mb_flat[idx] - b[idx] * h_flat[idx]

        b = b.reshape(rows,cols)
        a = a.reshape(rows,cols)
        # rows, cols = gl_mask_1.shape
        # #shape_win = (3, 3)
        # #r_win = np.floor(shape_win[0] / 2).astype(int)
        # #c_win = np.floor(shape_win[1] / 2).astype(int)
        # b = np.zeros((rows,cols))
        # a = np.zeros((rows,cols))
        # b[gl_mask_1==0] = np.nan
        # a[gl_mask_1==0] = np.nan

        # #regr = LinearRegression()

        # for y in range(0, rows):
        #     ymin = max(0, y - r_win)
        #     ymax = min(rows, y + r_win + 1)
        #     for x in range(0, cols):
        #         xmin = max(0, x - c_win)
        #         xmax = min(cols, x + c_win + 1)

        #         check_mask = gl_mask_1[y, x]

        #         if check_mask != 0:
        #             mb_sub = mb[ymin:ymax, xmin:xmax]
        #             h_sub = h[ymin:ymax, xmin:xmax]
        #             gl_mask_1_sub = gl_mask_1[ymin:ymax, xmin:xmax]
        #             mb_reg = mb_sub[gl_mask_1_sub>0]
        #             h_reg = h_sub[gl_mask_1_sub>0]
        #             #h_reg = h_sub[gl_mask_1_sub>0].reshape(-1,1)

        #             res = stats.linregress(h_reg, mb_reg)
        #             #res = regr.fit(h_reg, mb_reg)
        #             b[y, x] = res.slope
        #             #b[y, x] = res.coef_
        #             a[y, x] = mb[y, x] - b[y, x]*h[y, x]
        return a, b

    #@jit(nopython=True, cache=True)
    def pad_regression(arr, r_win, c_win):
        rows, cols = arr.shape
        #shape_win = (3, 3)
        #r_win = np.floor(shape_win[0] / 2).astype(int)
        #c_win = np.floor(shape_win[1] / 2).astype(int)
        
        for i in range(2):
            for y in range(0, rows):
                ymin = max(0, y - r_win)
                ymax = min(rows, y + r_win + 1)
                for x in range(0, cols):
                    xmin = max(0, x - c_win)
                    xmax = min(cols, x + c_win + 1)

                    check_mask = arr[y, x]

                    if np.isnan(check_mask):
                        arr_sub = arr[ymin:ymax, xmin:xmax]
                        if np.sum(~np.isnan(arr_sub)) >= 3:
                            #arr[y,x] = np.nanmean(arr_sub)
                            arr[y,x] = np.mean(arr_sub[~np.isnan(arr_sub)])
        return arr
    
    def pad_regression_multiple(arr1, arr2, arr3, arr4, r_win, c_win):
        
        rows, cols = arr1.shape
 
        for i in range(2):
            for y in range(0, rows):
                ymin = max(0, y - r_win)
                ymax = min(rows, y + r_win + 1)
                for x in range(0, cols):
                    xmin = max(0, x - c_win)
                    xmax = min(cols, x + c_win + 1)

                    check_mask = arr1[y, x]

                    if np.isnan(check_mask):
                        arr1_sub = arr1[ymin:ymax, xmin:xmax]
                        arr2_sub = arr2[ymin:ymax, xmin:xmax]
                        arr3_sub = arr3[ymin:ymax, xmin:xmax]
                        arr4_sub = arr4[ymin:ymax, xmin:xmax]

                        if np.sum(~np.isnan(arr1_sub)) >= 3:
                            arr1[y,x] = np.mean(arr1_sub[~np.isnan(arr1_sub)])
                            arr2[y,x] = np.mean(arr2_sub[~np.isnan(arr2_sub)])
                            arr3[y,x] = np.mean(arr3_sub[~np.isnan(arr3_sub)])
                            arr4[y,x] = np.mean(arr4_sub[~np.isnan(arr4_sub)])
        
        return arr1, arr2, arr3, arr4
    
    def downscale_coeff(arr, Y_src, X_src, Y_dest, X_dest, scaling):
            
        x_src = np.arange(0, len(X_src), 1)
        y_src = np.arange(0, len(Y_src), 1)
        x_dest = np.arange(0, len(X_src), coarseness)
        y_dest = np.arange(0, len(Y_src), coarseness)

        f = interp2d(x_src, y_src, arr, kind='linear')

        arr_interp = f(x_dest, y_dest)

        return(arr_interp)
    
    # If year is not the first year of simulation, compute balances. If 
    # year is first year of simulation, return array of nan.
    if year != first_yr:

        # Get start and end of period for calculation.
        start_date = dt.datetime.strptime(str(year-1) + '-03-31', '%Y-%m-%d')
        end_date = dt.datetime.strptime(str(year) + '-10-31', '%Y-%m-%d')
        
        # If using manual updating of glacier outlines.
        if config['update_glacier_mask'] == True and config['update_mask_type'] == 'manual':
        
            map_yrs = config['map_years']
        
            map_idx = [i for i, j in enumerate(map_yrs) if j[0] == (year-1)]
            upd_year = map_yrs[map_idx[0]][1]
            
            # Hydrological year.
            hyd_yr = dt.datetime.strptime(str(upd_year) + '-10-01', '%Y-%m-%d')

        else:
            # Hydrological year.
            hyd_yr = dt.datetime.strptime(str(year-1) + '-10-01', '%Y-%m-%d')
    
        idx_start_ord = dt.datetime.toordinal(start_date)
        idx_end_ord = dt.datetime.toordinal(end_date)
        idx_start = idx_start_ord - start_date_ordinal
        idx_end = idx_end_ord - start_date_ordinal + 1
        
        # Accumulation array is on the form (time, Y1, X1) with accumulation in mm in each
        # cell that is part of the catchment area and zero otherwise. 
        # Crop accumulation array with start and end dates of hydrological
        # year.
        accumulation_hyd = accumulation[idx_start:idx_end,:,:]

        # Run through each glacier and calculate mass balance from the 
        # maximum and minimum accumulation over the mask of each glacier.
        for i in range(0, len(gl_id)):
            
            gl_spec_mask_1 = mask_glacier_1_gridded[i,:,:]
            gl_frac_hr = gl_spec_frac_hr[i,:,:]

            # Set cells to zero that are not part of the glacierized area. 
            accumulation_gl = np.multiply(accumulation_hyd, gl_spec_mask_1)
            #accumulation_hyd = ne.evaluate("""accumulation_hyd * mask_glacier_1_gridded""".replace(" ",""))

            w_max = np.argmax(np.sum(accumulation_gl[-365:None,:,:], axis=(1,2)))
            s_min_prev = np.argmin(np.sum(accumulation_gl[None:(395-90),:,:], axis=(1,2)))
            s_min_curr = np.argmin(np.sum(accumulation_gl[365:None,:,:], axis=(1,2)))
            
            # Winter balance is max accumulation over the current hydrological 
            # year minus the minimum value during the previous years ablation
            # period. mbw_c is gridded winter balance with dimension (Y1,X1).
            mbw_c = accumulation_gl[-365 + w_max,:,:] - accumulation_gl[s_min_prev,:,:]
            #mbw_c = np.amax(accumulation_gl[-365:None,:,:], axis=0) - np.amin(accumulation_gl[None:(395-90),:,:], axis=0)

            # Summer balance is the minimum acccumulation over this years  
            # ablation period minus the maximum value during the current 
            # hydrological year. mbs_c is gridded summer balance with dimension (Y1,X1).
            mbs_c = accumulation_gl[365 + s_min_curr,:,:] - accumulation_gl[-365 + w_max,:,:]
            #mbs_c = np.amin(accumulation_gl[365:None,:,:], axis=0) - np.amax(accumulation_gl[-365:None,:,:], axis=0)

            # Set window shape for padding and regression.
            shape_win = (3, 3)
            row_win = np.floor(shape_win[0] / 2).astype(int)
            col_win = np.floor(shape_win[1] / 2).astype(int)
    
            # We have a coarse resolution elevation grid (Y1,X1). 
            # For each array mbs_c and mbw_c, together with elevation (Y1,X1) we compute the
            # regression slope b_1km and intercept a_1km in each cell that is glacier covered, 
            # such that we have b_mbw_1km, a_mbw_1km and b_mbs_1km, a_mbs_1km.
            # Arrays contain regression parameters in cells that are glacier-covered,
            # otherwise nan. 
            a_mbw_c, b_mbw_c = get_mb_regression(mbw_c, elev, gl_spec_mask_1, row_win, col_win)
            a_mbs_c, b_mbs_c = get_mb_regression(mbs_c, elev, gl_spec_mask_1, row_win, col_win)

            # Pad regression parameters 
            # Padded twice.
            #a_mbw_c = pad_regression(a_mbw_c, row_win, col_win)
            #b_mbw_c = pad_regression(b_mbw_c, row_win, col_win)
            #a_mbs_c = pad_regression(a_mbs_c, row_win, col_win)
            #b_mbs_c = pad_regression(b_mbs_c, row_win, col_win)
            a_mbw_c, b_mbw_c, a_mbs_c, b_mbs_c = pad_regression_multiple(a_mbw_c, b_mbw_c, a_mbs_c, b_mbs_c, row_win, col_win)

            # Replace Nan with zeros.
            a_mbw_c[np.isnan(a_mbw_c)] = 0
            b_mbw_c[np.isnan(b_mbw_c)] = 0
            a_mbs_c[np.isnan(a_mbs_c)] = 0
            b_mbs_c[np.isnan(b_mbs_c)] = 0
        
            # Downscale coefficients to high-res DEM.
            a_mbw_h = downscale_coeff(a_mbw_c, Y_c, X_c, Y_h, X_h, coarseness)
            b_mbw_h = downscale_coeff(b_mbw_c, Y_c, X_c, Y_h, X_h, coarseness)
            a_mbs_h = downscale_coeff(a_mbs_c, Y_c, X_c, Y_h, X_h, coarseness)
            b_mbs_h = downscale_coeff(b_mbs_c, Y_c, X_c, Y_h, X_h, coarseness)

            # Calculate mass balance in each cell of the high resolution DEM.
            mbw_h = a_mbw_h + b_mbw_h * elev_hr
            mbs_h = a_mbs_h + b_mbs_h * elev_hr
            mba_h = mbw_h + mbs_h

            # Calculate distributed mass balance.
            mbw_gl = np.multiply(gl_frac_hr, mbw_h)
            mbs_gl = np.multiply(gl_frac_hr, mbs_h)
            mba_gl = np.multiply(gl_frac_hr, mba_h)

            # Total mass balance for each glacier in mwe.
            mbw_spec = mbw_gl.sum() / (gl_frac_hr.sum()*1e3)
            mbs_spec = mbs_gl.sum() / (gl_frac_hr.sum()*1e3)
            mba_spec = mba_gl.sum() / (gl_frac_hr.sum()*1e3)

            # Add values to array.
            mb[i,0] = mbw_spec
            mb[i,1] = mbs_spec
            mb[i,2] = mba_spec

    # Return array of mass balances. Will be nan for first year.
    return mb#, mba_distr

# End of function get_ds_glacier_mass_balance()

#%% Function get_ds_glacier_mass_balance()

def get_ds_glacier_mass_balance_upd(accumulation, mask_glacier_1_gridded, elev, da_elev_hr, da_gl_spec_frac, da_gl_spec_frac_hr, gl_id, year: int, first_yr: int, start_date_ordinal: int):   

    """
    Calculate and downscale glacier-specific winter, summer, and annual
    mass balance for one year using the statistical method of Noel et al.
    (2016).

    The function selects daily accumulation from March 31 of the previous
    year through October 31 of the requested year, masks non-glacier coarse
    cells, and derives coarse-grid winter and summer balances from accumulation
    extrema over fixed index windows. For each glacier-covered coarse cell, it
    fits the local linear relationship
    `mb_c = a_c + b_c * h_c` using that cell and glacier-covered neighbors in a
    3-by-3 neighborhood (up to nine cells). The slope is determined by
    regression, and the intercept is set so the relationship passes through
    the cell's mass balance and elevation.

    Missing regression coefficients are filled from neighboring valid
    coefficients. The coarse-grid coefficients are then interpolated to the
    high-resolution grid and applied to its elevation,
    `mb_h = a_h + b_h * h_h`, to estimate distributed winter and summer
    balances. These are combined into annual balance, averaged over each
    glacier's high-resolution fractional mask, and converted from millimetres
    to metres water equivalent.

    The high-resolution elevation and glacier masks are selected for October 1
    of the previous year. The first simulation year returns NaN for all
    balances.

    Parameters
    ----------
    accumulation : array-like, shape (time, Y_coarse, X_coarse)
        Daily cumulative accumulation on the coarse grid, in millimetres water
        equivalent.
    mask_glacier_1_gridded : array-like, shape (Y_coarse, X_coarse)
        Binary mask of glacier-covered coarse-grid cells.
    elev : array-like, shape (Y_coarse, X_coarse)
        Coarse-grid elevation.
    da_elev_hr : xarray.DataArray, dimensions (time, Y_high, X_high)
        High-resolution elevation indexed by date.
    da_gl_spec_frac : xarray.DataArray, dimensions (BREID, time, Y_coarse, X_coarse)
        Glacier-specific fractional masks on the coarse grid.
    da_gl_spec_frac_hr : xarray.DataArray, dimensions (BREID, time, Y_high, X_high)
        Glacier-specific fractional masks on the high-resolution grid.
    gl_id : sequence
        Glacier IDs corresponding to the glacier dimension of the masks.
    year : int
        Year at the end of the balance year being calculated.
    first_yr : int
        First year of the simulation.
    start_date_ordinal : int
        Ordinal date corresponding to the first time step in `accumulation`.

    Returns
    -------
    numpy.ndarray, shape (len(gl_id), 3)
        Winter, summer, and annual balance for each glacier, in metres water
        equivalent. The first simulation year contains NaN values.
    """
    
    # Initialize array of balances for the given year, for each glacier in 
    # gl_id. Fill with nan because the first year will always be nan as the
    # balance cannot be computed. 
    mb = np.empty((len(gl_id),3), dtype=np.float32)
    mb.fill(np.nan)
    
    # If year is not the first year of simulation, compute balances. If 
    # year is first year of simulation, return array of nan.
    if year != first_yr:

        # Get start and end of period for calculation.
        start_date = dt.datetime.strptime(str(year-1) + '-03-31', '%Y-%m-%d')
        end_date = dt.datetime.strptime(str(year) + '-10-31', '%Y-%m-%d')
        hyd_yr = dt.datetime.strptime(str(year-1) + '-10-01', '%Y-%m-%d')
        idx_start_ord = dt.datetime.toordinal(start_date)
        idx_end_ord = dt.datetime.toordinal(end_date)
        idx_start = idx_start_ord - start_date_ordinal
        idx_end = idx_end_ord - start_date_ordinal + 1
        
        # Accumulation array is on the form (time, Y1, X1) with accumulation in mm in each
        # cell that is part of the catchment area and zero otherwise. 
        # Crop accumulation array with start and end dates of hydrological
        # year.
        accumulation_hyd = accumulation[idx_start:idx_end,:,:]

        # Set cells to zero that are not part of the glacierized area. 
        accumulation_hyd = np.multiply(accumulation_hyd, mask_glacier_1_gridded)
        #accumulation_hyd = ne.evaluate("""accumulation_hyd * mask_glacier_1_gridded""".replace(" ",""))

        # Winter balance is max accumulation over the current hydrological 
        # year minus the minimum value during the previous years ablation
        # period. mbw_c is gridded winter balance with dimension (Y1,X1).
        mbw_c = np.amax(accumulation_hyd[-365:None,:,:], axis=0) - np.amin(accumulation_hyd[None:(395-90),:,:], axis=0)

        # Summer balance is the minimum acccumulation over this years  
        # ablation period minus the maximum value during the current 
        # hydrological year. mbs_c is gridded summer balance with dimension (Y1,X1).
        mbs_c = np.amin(accumulation_hyd[365:None,:], axis=0) - np.amax(accumulation_hyd[-365:None,:], axis=0)

        def get_mb_regression(mb, h, gl_mask_1, r_win, c_win):
        
            """
            Find regression coefficients a and b in the 
            equation y = a + bx. First find b by regression to 
            current cell and and adjoining cells (3-9 cells in total).
            Then find a by using y and h in current cell and
            a = y - bx.

            Parameters
            ----------
            mb : np.array
                Array with values on which to perform regression (y).
            h : np.array
                Array with x variable.
            gl_mask_1: np.array
                Array with glacier mask to determine cells part of 
                glacierized area.
            
            Returns
            -------
            a : np.array
                Array of regression coefficient a.
            b : np.array
                Array of regression coefficient b.
            """
            rows, cols = gl_mask_1.shape
            indices = np.arange(0, rows * cols).reshape(rows, cols)
            indices[gl_mask_1 < 1] = 0
            indices_flat = indices[indices != 0]
            mb_flat = mb.flatten()
            h_flat = h.flatten()
            b = np.empty((mb_flat.shape))
            b.fill(np.nan)
            a = np.empty((mb_flat.shape))
            a.fill(np.nan)

            for i in range(0, len(indices_flat)):
                idx = indices_flat[i]
                indices_sub = np.array([idx-1, idx, idx+1, (idx+cols-1),(idx+cols),(idx+cols+1), (idx-cols-1),(idx-cols),(idx-cols+1)])
                indices_sub = indices_sub[np.isin(indices_sub, indices_flat)]
                mb_sub = mb_flat[indices_sub]
                h_sub = h_flat[indices_sub]
                res = stats.linregress(h_sub, mb_sub)
                b[idx] = res.slope
                a[idx] = mb_flat[idx] - b[idx] * h_flat[idx]

            b = b.reshape(rows,cols)
            a = a.reshape(rows,cols)
            # rows, cols = gl_mask_1.shape
            # #shape_win = (3, 3)
            # #r_win = np.floor(shape_win[0] / 2).astype(int)
            # #c_win = np.floor(shape_win[1] / 2).astype(int)
            # b = np.zeros((rows,cols))
            # a = np.zeros((rows,cols))
            # b[gl_mask_1==0] = np.nan
            # a[gl_mask_1==0] = np.nan

            # #regr = LinearRegression()

            # for y in range(0, rows):
            #     ymin = max(0, y - r_win)
            #     ymax = min(rows, y + r_win + 1)
            #     for x in range(0, cols):
            #         xmin = max(0, x - c_win)
            #         xmax = min(cols, x + c_win + 1)

            #         check_mask = gl_mask_1[y, x]

            #         if check_mask != 0:
            #             mb_sub = mb[ymin:ymax, xmin:xmax]
            #             h_sub = h[ymin:ymax, xmin:xmax]
            #             gl_mask_1_sub = gl_mask_1[ymin:ymax, xmin:xmax]
            #             mb_reg = mb_sub[gl_mask_1_sub>0]
            #             h_reg = h_sub[gl_mask_1_sub>0]
            #             #h_reg = h_sub[gl_mask_1_sub>0].reshape(-1,1)

            #             res = stats.linregress(h_reg, mb_reg)
            #             #res = regr.fit(h_reg, mb_reg)
            #             b[y, x] = res.slope
            #             #b[y, x] = res.coef_
            #             a[y, x] = mb[y, x] - b[y, x]*h[y, x]
            return a, b

        #@jit(nopython=True, cache=True)
        def pad_regression(arr, r_win, c_win):
            rows, cols = arr.shape
            #shape_win = (3, 3)
            #r_win = np.floor(shape_win[0] / 2).astype(int)
            #c_win = np.floor(shape_win[1] / 2).astype(int)
            
            for i in range(2):
                for y in range(0, rows):
                    ymin = max(0, y - r_win)
                    ymax = min(rows, y + r_win + 1)
                    for x in range(0, cols):
                        xmin = max(0, x - c_win)
                        xmax = min(cols, x + c_win + 1)

                        check_mask = arr[y, x]

                        if np.isnan(check_mask):
                            arr_sub = arr[ymin:ymax, xmin:xmax]
                            if np.sum(~np.isnan(arr_sub)) >= 3:
                                #arr[y,x] = np.nanmean(arr_sub)
                                arr[y,x] = np.mean(arr_sub[~np.isnan(arr_sub)])
            return arr
        
        def pad_regression_multiple(arr1, arr2, arr3, arr4, r_win, c_win):
            
            rows, cols = arr1.shape
     
            for i in range(2):
                for y in range(0, rows):
                    ymin = max(0, y - r_win)
                    ymax = min(rows, y + r_win + 1)
                    for x in range(0, cols):
                        xmin = max(0, x - c_win)
                        xmax = min(cols, x + c_win + 1)

                        check_mask = arr1[y, x]

                        if np.isnan(check_mask):
                            arr1_sub = arr1[ymin:ymax, xmin:xmax]
                            arr2_sub = arr2[ymin:ymax, xmin:xmax]
                            arr3_sub = arr3[ymin:ymax, xmin:xmax]
                            arr4_sub = arr4[ymin:ymax, xmin:xmax]

                            if np.sum(~np.isnan(arr1_sub)) >= 3:
                                arr1[y,x] = np.mean(arr1_sub[~np.isnan(arr1_sub)])
                                arr2[y,x] = np.mean(arr2_sub[~np.isnan(arr2_sub)])
                                arr3[y,x] = np.mean(arr3_sub[~np.isnan(arr3_sub)])
                                arr4[y,x] = np.mean(arr4_sub[~np.isnan(arr4_sub)])
            
            return arr1, arr2, arr3, arr4

        # Set window shape for padding and regression.
        shape_win = (3, 3)
        row_win = np.floor(shape_win[0] / 2).astype(int)
        col_win = np.floor(shape_win[1] / 2).astype(int)

        # We have a coarse resolution elevation grid (Y1,X1). 
        # For each array mbs_c and mbw_c, together with elevation (Y1,X1) we compute the
        # regression slope b_1km and intercept a_1km in each cell that is glacier covered, 
        # such that we have b_mbw_1km, a_mbw_1km and b_mbs_1km, a_mbs_1km.
        # Arrays contain regression parameters in cells that are glacier-covered,
        # otherwise nan. 
        a_mbw_c, b_mbw_c = get_mb_regression(mbw_c, elev, mask_glacier_1_gridded, row_win, col_win)
        a_mbs_c, b_mbs_c = get_mb_regression(mbs_c, elev, mask_glacier_1_gridded, row_win, col_win)

        # Pad regression parameters 
        # Padded twice.
        #a_mbw_c = pad_regression(a_mbw_c, row_win, col_win)
        #b_mbw_c = pad_regression(b_mbw_c, row_win, col_win)
        #a_mbs_c = pad_regression(a_mbs_c, row_win, col_win)
        #b_mbs_c = pad_regression(b_mbs_c, row_win, col_win)
        a_mbw_c, b_mbw_c, a_mbs_c, b_mbs_c = pad_regression_multiple(a_mbw_c, b_mbw_c, a_mbs_c, b_mbs_c, row_win, col_win)

        # Does not work with PYMC3!
        # def reproject_regression(source, Y_src, X_src, Y_dest, X_dest, cellsize_src, cellsize_dest):
        #     """
        #     Reprojection of source array with coordinates (Y_src, X_src)
        #     and resolution cellsize_src to destination array with 
        #     coordinates (Y_dest, X_dest) and resolution cellsize_dest.

        #     Parameters
        #     ----------
        #     source : np.array
        #         Array with values to reproject.
        #     Y_src : np.array
        #         Y-coordinates (rows) of source array.
        #     X_src: np.array
        #         X-coordinates (columns) of source array.
        #     Y_dest : np.array
        #         Y-coordinates (rows) of destination array.
        #     X_dest : np.array
        #         X-coordinates (columns) of destination array.
        #     cellsize_src : int
        #         Resolution of source.
        #     cellsize_dest : int
        #         Resolution of destination. 
            
        #     Returns
        #     -------
        #     destination : np.array
        #         Array of reprojected values.
        #     """

        #     dst_crs = {'init': 'EPSG:32633'}
        #     src_crs = {'init': 'EPSG:32633'}

        #     dst_transform = A.translation((X_dest[0] - cellsize_dest/2), 
        #                       (Y_dest[0] + cellsize_dest/2)) * A.scale(cellsize_dest, -cellsize_dest)
        #     src_transform = A.translation((X_src[0] - cellsize_src/2), 
        #                       (Y_src[0] + cellsize_src/2)) * A.scale(cellsize_src, -cellsize_src)

        #     destination = np.empty((len(Y_dest), len(X_dest)))
        #     destination[:] = np.nan

        #     reproject(source,
        #               destination,
        #               src_transform = src_transform,
        #               src_crs = src_crs,
        #               dst_transform = dst_transform,
        #               dst_crs = dst_crs,
        #               src_nodata = np.nan,
        #               dst_nodata = np.nan,
        #               resampling = Resampling.bilinear)
            
        #     return destination

        # Resample regression parameters to high-resolution grid. 
        elev_h = np.array(da_elev_hr.sel(time=hyd_yr).values)
        gl_frac_h = np.array(da_gl_spec_frac_hr.sel(time = hyd_yr).values)

        # Get source and destination coordinates.
        Y_c = da_gl_spec_frac.Y.values
        X_c = da_gl_spec_frac.X.values
        Y_h = da_gl_spec_frac_hr.Y.values
        X_h = da_gl_spec_frac_hr.X.values

        # Get source and destination cellsize.
        cellsize_c = da_gl_spec_frac.res
        cellsize_h = da_gl_spec_frac_hr.res
        coarseness = cellsize_h/cellsize_c

        # Reproject regression coefficients a and b from coarse resolution
        # DEM to high resolution DEM.
        # Function does not work with PYMC3!
        #a_mbw_h = reproject_regression(a_mbw_c, Y_c, X_c, Y_h, X_h, cellsize_c, cellsize_h)
        #b_mbw_h = reproject_regression(b_mbw_c, Y_c, X_c, Y_h, X_h, cellsize_c, cellsize_h)
        #a_mbs_h = reproject_regression(a_mbs_c, Y_c, X_c, Y_h, X_h, cellsize_c, cellsize_h)
        #b_mbs_h = reproject_regression(b_mbs_c, Y_c, X_c, Y_h, X_h, cellsize_c, cellsize_h)

        # Replace Nan with zeros.
        a_mbw_c[np.isnan(a_mbw_c)] = 0
        b_mbw_c[np.isnan(b_mbw_c)] = 0
        a_mbs_c[np.isnan(a_mbs_c)] = 0
        b_mbs_c[np.isnan(b_mbs_c)] = 0

        def downscale_coeff(arr, Y_src, X_src, Y_dest, X_dest, scaling):
            
            x_src = np.arange(0, len(X_src), 1)
            y_src = np.arange(0, len(Y_src), 1)
            x_dest = np.arange(0, len(X_src), coarseness)
            y_dest = np.arange(0, len(Y_src), coarseness)

            f = interp2d(x_src, y_src, arr, kind='linear')

            arr_interp = f(x_dest, y_dest)

            return(arr_interp)
        
        a_mbw_h = downscale_coeff(a_mbw_c, Y_c, X_c, Y_h, X_h, coarseness)
        b_mbw_h = downscale_coeff(b_mbw_c, Y_c, X_c, Y_h, X_h, coarseness)
        a_mbs_h = downscale_coeff(a_mbs_c, Y_c, X_c, Y_h, X_h, coarseness)
        b_mbs_h = downscale_coeff(b_mbs_c, Y_c, X_c, Y_h, X_h, coarseness)

        #if year == 2015:
        #    plt.imshow(a_mbw_h)
        #    plt.imshow(b_mbw_h)
        #    plt.imshow(a_mbs_h)
        #    plt.imshow(b_mbs_h)

        # Calculate mass balance in each cell of the high resolution DEM.
        mbw_h = a_mbw_h + b_mbw_h * elev_h
        mbs_h = a_mbs_h + b_mbs_h * elev_h
        mba_h = mbw_h + mbs_h

        #mba_distr = np.multiply(np.sum(gl_frac_h, axis=0), mba_h)/1e3

        # Calculate distributed mass balance.
        mbw_gl = np.multiply(gl_frac_h, mbw_h)
        mbs_gl = np.multiply(gl_frac_h, mbs_h)
        mba_gl = np.multiply(gl_frac_h, mba_h)

        # Total mass balance for each glacier in mwe.
        mbw_spec = mbw_gl.sum(axis=(1,2)) / (gl_frac_h.sum(axis=(1,2))*1e3)
        mbs_spec = mbs_gl.sum(axis=(1,2)) / (gl_frac_h.sum(axis=(1,2))*1e3)
        mba_spec = mba_gl.sum(axis=(1,2)) / (gl_frac_h.sum(axis=(1,2))*1e3)

        mb[:,0] = mbw_spec
        mb[:,1] = mbs_spec
        mb[:,2] = mba_spec

    # Return array of mass balances. Will be nan for first year.
    return mb#, mba_distr

# End of function get_ds_glacier_mass_balance_upd()


#%% Function getInternalBalance()
# Single-glacier version

def getInternalBalance(old_prec, curr_prec, elevation, glacier_mask, glacier_mask_ones, gl_id):   

    """
    OLD VERSION
    """

    # Latent heat of fusion.
    L_f = 334 * 1e3 # [J kg-1] = [kg m2 s-2 kg-1]

    # Acceleration of gravity.
    g = 9.81 # [m s-2]

    # Precipitation from the end of the previous hydrological year to the end of the previous year.
    prec_fall = old_prec[-92:,:].sum(axis=0) # 1. oct to 31. dec
    
    # Precipitation from the start of the current year to the end of the current hydrological year.
    prec_spring = curr_prec[:-92,:].sum(axis=0) # 1. jan to 31. sept
    
    # Total distributed precipitation in the hydrological year.
    prec_hyd = prec_fall + prec_spring # mm w.e.
    prec_hyd_m = prec_hyd / 1e3 # m w.e.

    # Minimum elevation of the glacier (elevation of glacier snout).
    min_elev = min(elevation * glacier_mask_ones)

    # Total area of glacier.
    A_tot = glacier_mask.sum()

    # Total dissipation related to mass throughput.
    Dis_tot = (g * prec_hyd_m * glacier_mask * (elevation - min_elev))

    # Total melt by dissipation of energy.
    B_int = Dis_tot.sum()/(A_tot * L_f)

    return B_int

# End of function getInternalBalance()

#%% Function get_internal_ablation()
# Multi-glacier version

def get_internal_ablation(config, old_prec, curr_prec, elevation, da_gl_spec_frac, mask_catchment_1, gl_id, year, first_yr):   

    """
    Estimate annual internal ablation for each glacier using the
    Oerlemans (2013) potential-energy dissipation approach.

    The function sums corrected precipitation over the hydrological year
    (October through September), converts it to metres water equivalent, and
    maps it onto the model grid. For each glacier, it calculates the elevation
    above the glacier's minimum elevation and estimates melt from the
    gravitational energy associated with precipitation moving through that
    elevation difference. The energy is converted to melt using gravity and
    the latent heat of fusion, then averaged over the glacier area using its
    fractional mask.

    The glacier mask is taken from October 1 of the previous year, unless a
    manually updated mask date is specified in `config['map_years']`. The
    first simulation year returns NaN for every glacier.

    Parameters
    ----------
    config : mapping
        Model configuration. Manual mask selection uses `update_glacier_mask`,
        `update_mask_type`, and `map_years`.
    old_prec : array-like, shape (time, grid_cell)
        Corrected daily precipitation for the previous calendar year, in
        millimetres water equivalent.
    curr_prec : array-like, shape (time, grid_cell)
        Corrected daily precipitation for the current calendar year, in
        millimetres water equivalent.
    elevation : array-like, shape (Y, X)
        Elevation of the model grid.
    da_gl_spec_frac : xarray.DataArray, dimensions (BREID, time, Y, X)
        Glacier-specific cell fractions used to determine glacier area and
        select the mask for the hydrological year.
    mask_catchment_1 : array-like, shape (Y, X)
        Grid mask used to map the precipitation vectors to the model grid;
        positive cells identify the modeled area and NaNs identify cells
        outside it.
    gl_id : sequence
        Glacier IDs; determines the number of rows in the result.
    year : int
        Year at the end of the hydrological year being calculated.
    first_yr : int
        First year of the simulation.

    Returns
    -------
    numpy.ndarray, shape (len(gl_id), 1)
        Annual internal ablation for each glacier, in metres water equivalent.
        The first simulation year contains NaN values.
    """

    # Initialize array of internal ablation for the given year, for each glacier in 
    # gl_id. Fill with nan because the first year will always be nan as the
    # balance cannot be computed. 
    mb_int = np.empty((len(gl_id),1), dtype=np.float32)
    mb_int.fill(np.nan)
    
    # If year is not the first year of simulation, compute internal ablation. If 
    # year is first year of simulation, return array of nan.
    if year != first_yr:

        # Latent heat of fusion.
        L_f = 334 * 1e3 # [J kg-1] = [kg m2 s-2 kg-1]

        # Acceleration of gravity.
        g = 9.81 # [m s-2]

        # Precipitation from the end of the previous hydrological year to the end of the previous year.
        prec_fall = old_prec[-92:,:].sum(axis=0) # 1. oct to 31. dec
    
        # Precipitation from the start of the current year to the end of the current hydrological year.
        prec_spring = curr_prec[:-92,:].sum(axis=0) # 1. jan to 31. sept
    
        # Total distributed precipitation in the hydrological year.
        prec_hyd = prec_fall + prec_spring # mm w.e.
        #prec_hyd_m = (mask_glacier_1_vec * prec_hyd) / 1e3 # m w.e.
        prec_hyd_m = prec_hyd / 1e3

        # Project vector of precipitation to glacier grid.
        prec_hyd_m_grid = mask_catchment_1.copy()
        prec_hyd_m_grid[np.isnan(prec_hyd_m_grid)] = 0
        prec_hyd_m_grid[prec_hyd_m_grid>0] = prec_hyd_m

        if config['update_glacier_mask'] == True and config['update_mask_type'] == 'manual':
        
            map_yrs = config['map_years']
        
            map_idx = [i for i, j in enumerate(map_yrs) if j[0] == (year-1)]
            upd_year = map_yrs[map_idx[0]][1]
            
            # Hydrological year.
            hyd_yr = dt.datetime.strptime(str(upd_year) + '-10-01', '%Y-%m-%d')

        else:
            # Hydrological year.
            hyd_yr = dt.datetime.strptime(str(year-1) + '-10-01', '%Y-%m-%d')

        # Get array of glacier masks corresponding to the hydrological year.
        mask_glacier_all = np.array(da_gl_spec_frac.sel(time = hyd_yr).values)

        # Get array of glacier masks with ones and zeros. 
        mask_glacier_all_1 = np.copy(mask_glacier_all)
        mask_glacier_all_1[mask_glacier_all_1>0] = 1 # (82,47,54)
        
        # Get array of elevation masked by glacier masks.
        mask_elevation = np.multiply(elevation, mask_glacier_all_1) # (82,47,54)

        # Minimum elevation for each glacier.
        min_elev = np.min(np.where(mask_elevation==0, mask_elevation.max(), mask_elevation), axis=(1,2)) #(82,)

        # Area of each glacier.
        area = mask_glacier_all.sum(axis=(1,2)) # (82,)

        # Expand dimensions of min_elev to (n_glaciers,1,1).
        min_elev = np.expand_dims(min_elev, axis = (1,2))

        # Elevation difference for each glacier.
        elev_diff = mask_elevation - min_elev

        # Set cells to zero where elevation difference is negative.
        elev_diff[elev_diff<0] = 0
        
        # Expand dimensions of precipitaion grid to (1,X,Y).
        prec_hyd_m_grid = np.expand_dims(prec_hyd_m_grid, axis=0)

        # Dissipation related to mass throughput.
        dis = g * prec_hyd_m_grid * mask_glacier_all * elev_diff

        # Total dissipation across glacier.
        dis_tot = dis.sum(axis=(1,2)) # (82,)
 
        # Total melt by dissipation of energy.
        mb_int = dis_tot / (area * L_f)

    return mb_int

# End of function get_internal_ablation()

#%% Function get_discharge()

def get_discharge(tot_runoff, mask_catchment_all, cellsize):   
    
    """
    OLD, WORK IN PROGRESS

    Calculate daily discharge for each catchment from gridded runoff.

    The function weights runoff in each grid cell by the cell's fractional
    coverage in each catchment, sums the weighted runoff over each catchment,
    and converts the resulting runoff depth to discharge in cubic metres per
    second. It aggregates the supplied runoff; runoff generation and routing
    are handled elsewhere in the model.

    Parameters
    ----------
    tot_runoff : array-like, shape (time, Y, X)
        Daily runoff depth for each grid cell, in millimetres per day.
    mask_catchment_all : array-like, shape (catchment, Y, X)
        Fraction of each grid cell within each catchment.
    cellsize : float
        Grid-cell width in metres. 

    Returns
    -------
    numpy.ndarray, shape (time, catchment)
        Daily discharge for each catchment.
    """
    
    # Calculate area of grid cell [m2].
    cell_area = cellsize * cellsize
    
    # For conversion of unit day to second [s/day].
    day_to_sec = 60*60*24
    
    # For conversion of unit m to mm [mm/m].
    m_to_mm = 1e3    
    
    # Get runoff from dataArray and expand dimensions for multiplication.
    runoff = np.expand_dims(tot_runoff, axis=1)
    
    # Get all catchment masks and expand dimensions for multiplication.
    mask_catchment_all = np.expand_dims(mask_catchment_all, axis=0)
    
    # Get runoff for each specific catchment and each day by multiplying 
    # specific catchment masks with the runoff grid.
    #ca_spec_runoff = np.multiply(runoff, mask_catchment_all)
    ca_spec_runoff = ne.evaluate("""runoff * mask_catchment_all""".replace(" ",""))

    # REMOVED this line from original code. Did not have any impact on results.
    #ca_spec_runoff[ca_spec_runoff<1e-10] = 0
    
    # Calculate the total discharge over the whole catchment for each day.
    runoff_sum = ca_spec_runoff.sum(axis=(2,3))
    
    # Get discharge in m3/day for each catchment.
    discharge = (runoff_sum * cell_area)/(day_to_sec * m_to_mm) # m3/s
    
    return discharge

# End of function get_discharge()

#%% Function get_monthly_mb_grid()
def get_monthly_mb_grid(da_acc, ds_dem, future=False):   

    """
    Calculate monthly gridded surface mass balance from daily accumulation.

    Monthly mass balance is calculated as the difference between cumulative
    accumulation at the end of a month and at the end of the preceding month.
    Cells with a positive glacier mask in "ds_dem.glacier_fraction" are
    included; other cells are masked. The mask is converted to a binary
    mask, so partial-cell fractions are not used as weights. The function does
    not explicitly account for changes in glacier area during the simulation.

    The calculation is organized by complete calendar years and expects the
    accumulation data to include December 31 before the first processed year
    and December 31 of the last processed year. With "future=True", processing
    starts no earlier than 2021; otherwise it starts no earlier than 1960.

    Parameters
    ----------
    da_acc : xarray.DataArray, dimensions (time, Y, X)
        Daily cumulative accumulation for each grid cell, in millimetres
        water equivalent. Its time coordinate determines the simulation years.
    ds_dem : xarray.Dataset
        Dataset containing "glacier_fraction" on the same spatial grid as
        "da_acc".
    future : bool, default=False
        If true, set the first processed year to at least 2021; otherwise,
        set it to at least 1960.

    Returns
    -------
    xarray.DataArray, dimensions (year_month, Y, X)
        Monthly gridded surface mass balance.
        Non-glacier cells are masked, and "year_month" contains the calendar
        year and month for each output slice.
    """
    
    # Get start and end year and month from accumulation array.
    start_year = pd.Timestamp(da_acc.time[0].values).year
    end_year = pd.Timestamp(da_acc.time[-1].values).year
    
    if future:
        start_year = 2021 if start_year < 2021 else start_year
    else:
        # If the start year is before 1960, set to 1960.
        start_year = 1960 if start_year < 1960 else start_year
    
    # Make list of years.
    #years = np.arange(start_year, end_year+1, dtype=int)
    
    # Leap years and days in month of leap year and normal year. 
    #leap_years = np.arange(1960, 2024, 4, dtype=int)   
    #days_in_month = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    #days_in_month_leap = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] # If leap year
    
    # Map years, including leap years, with days in each month. 
    #map_years_monthdays = np.tile(np.array(days_in_month),(len(years),1))
    #mask_leap_years = np.isin(years, leap_years)
    #map_years_monthdays[mask_leap_years,:] = days_in_month_leap
    
    # Make time index of year and month.
    time_range = pd.period_range(str(start_year)+'-01', str(end_year)+'-12', freq ='M').astype(str)
    
    # Get glacier mask.
    mask_glacierized_area = np.array(ds_dem.glacier_fraction)
    
    # Get mask of ones for cells part of glacier, zero otherwise.
    mask_gl_area_ones = mask_glacierized_area.copy()
    mask_gl_area_ones[mask_gl_area_ones>0]=1
    mask_gl_area_ones[mask_gl_area_ones<1]=np.nan
    
    # Crop accumlation array with start and end dates. Include last day before start date.
    da_acc = da_acc.sel(time = slice(str(start_year-1) + '-12-31', str(end_year) + '-12-31'))

    # Get the datetime object for the last day of the month by subtracting from
    # the first of each month. Add last date.
    first_of_months = da_acc.time.sel(time=(da_acc.time.dt.day == 1)).values
    last_of_months = first_of_months - np.timedelta64(1,'D')
    last_of_months = np.append(last_of_months, np.datetime64(str(end_year)+'-12-31'))

    # Get accumulation on the last day of each month as numpy array from 
    # accumulation dataarray.
    acc = da_acc.sel(time = da_acc.time.isin(last_of_months)).values

    # Multiply accumulation array with glacier mask to get nan in cells that 
    # are not part of the glacier area. 
    acc = np.multiply(acc, mask_gl_area_ones)
    
    # Subtract accumulation at last date of the month from accumulation at
    # last date of previous month to get the grid of monthly mass balance.   
    monthly_mb = acc[1:,:,:] - acc[:-1,:,:]
    
    # Convert to DataArray.
    da_monthly_mb = xr.DataArray(monthly_mb,
                                 coords= {'year_month': time_range,
                                          'Y': da_acc.Y.values,
                                          'X': da_acc.X.values},
                                 dims=["year_month", "Y", "X"],
                                 attrs={'Name': 'Gridded monthly mass balance',
                                        'res': da_acc.res,
                                        'dim': 'mm w.e.'})
    
    
    # Return DataArray of gridded monthly mass balance.
    return da_monthly_mb

# End of function get_monthly_mb_grid()

#%% Function combineIceThickness()

def combineIceThickness(da_ice_thickness, da_gl_spec_frac):
    
    """
    OLD SCRIPT, WORK IN PROGRESS
    Combines ice thickness for each glacier in one array
    Interpolates between ice thickness in overlapping cells.
    """

    #%% Check if da_gl_spec_frac and ds_dem.frac give the same values.
    
    # gl_frac_tot = np.array([da_gl_spec_frac.Y.values, da_gl_spec_frac.X.values])
    # time_check = '1957'
    # year_1_frac = da_gl_spec_frac.sel(dict(time=time_check)).values
    # sum_fractions = year_1_frac.sum(axis=0).squeeze()
    # sum_total_fractions = ds_dem_mod.glacier_fraction.sel(dict(time=time_check)).values.squeeze()
    # check_sum = np.nansum(sum_fractions-sum_total_fractions) 
    # sum_total_fractions = ds_dem.glacier_fraction.sel(dict(time=time_check)).values.squeeze()

    #%% Check difference in ice thickness at start and end of modelling
    
    import numpy as np
    
    ice_thickness_start = da_ice_thickness.sel(dict(time='1957')).values
    ice_thickness_start = np.nansum(ice_thickness_start, axis=0).squeeze()
    ice_thickness_end = da_ice_thickness.sel(dict(time='2020')).values
    ice_thickness_end = np.nansum(ice_thickness_end, axis=0).squeeze()
    ice_thickness_diff = ice_thickness_end - ice_thickness_start

    x = da_ice_thickness.X.values
    y = da_ice_thickness.Y.values
    X,Y = np.meshgrid(x,y)
    
    import matplotlib.pyplot as plt
    
    figure1 = plt.figure(dpi=500)
    ax = figure1.gca()
    #cmap = plt.get_cmap('bwr')
    #figure7.colorbar(cm.ScalarMappable(norm=colors.Normalize(vmin=-500, vmax=500), 
    #                                   cmap=cmap), ax=ax)
    #plt.imshow(ice_thickness_diff)
    plt.pcolormesh(X,Y,ice_thickness_diff, shading='auto', cmap='coolwarm', vmin=-50, vmax=50)
    #plt.scatter(x_utm_meas, y_utm_meas, s=1, c=point_meas, edgecolors='k', linewidths=0.1)
    cbar = plt.colorbar()
    cbar.set_label('Ice thickness difference [m]')
    
    figure2 = plt.figure(dpi=500)
    ax = figure2.gca()
    #cmap = plt.get_cmap('bwr')
    #figure7.colorbar(cm.ScalarMappable(norm=colors.Normalize(vmin=-500, vmax=500), 
    #                                   cmap=cmap), ax=ax)
    #plt.imshow(ice_thickness_diff)
    plt.pcolormesh(X,Y,ice_thickness_end, shading='auto') #, cmap='coolwarm', vmin=-500, vmax=500)
    #plt.scatter(x_utm_meas, y_utm_meas, s=1, c=point_meas, edgecolors='k', linewidths=0.1)
    cbar = plt.colorbar()
    cbar.set_label('Ice thickness at end of simulation [m]')
    
# End of function combineIceThickness()

#%% End of postprocessing.py
