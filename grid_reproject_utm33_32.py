#%% Libraries

# Standard libraries
import matplotlib.pyplot as plt

# External libraries
import numpy as np
import xarray as xr
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.plot import show
from rasterio import Affine as A

# Internal libraries

#%%

'''
Preprocessing 1km UTM33 DEM, mass-balance and glacier mask grids for ISSM simulation, requires:
- 1km (seNorge) and 100m (1966 & 2020) DEM in UTM32
- 1km and 100m glacier mask in UTM32 (dummy)
- 1km monthly mass-balance grid in UTM32

See base_files in https://github.com/henninma/jost/tree/main/Coupling/base_files.

Reprojects 1 km mass-balance data (or DEM and glacier masks) from UTM33 to UTM32. 
Reprojects 100 m DEM and glacier masks onto grids aligned with the 1km UTM32 outputs.
Resample the 1966 DEM (GeoTIFF) to match the target DEM grid (100m or 1km). 
Input files, output files, and save options are configured in each section.

After this, a 1 km mass-balance grid in UTM32 can be downscaled from 1 km seNorge grid in 
UTM32 to 100m DEM in UTM32.

'''

#%% Reproject gridded data from UTM33 to UTM32 coordinates

filepath_data = 'C:/Users/kasj/mb_model_ref_smb/simulation_data/JOB_ref_SMB/'
#filename_coarse_dem = 'base_files/dem_JOB_ref_SMB_1km_dummy.nc'
#filename_fine_dem = 'dem/seNorge_DEMs/dem_JOB_ref_SMB_100m_dummy.nc'
filename_monthly_mb_coarse = 'monthly_refmb_JOB_1km_2021_2100.nc'

filepath_grid = filepath_data + filename_monthly_mb_coarse
#filepath_grid = filepath_data + filename_coarse_dem
#filepath_grid_fine = filepath_data + filename_fine_dem

source_cellsize = 1000
smb = True # Reproject smb
save = False

filename_save = 'monthly_refmb_JOB_1km_2021_2100_UTM32.nc'
    
with xr.open_dataset(filepath_grid) as ds_grid_out:
    ds_grid = ds_grid_out

# Source resolution and coordinates.
cellsize = source_cellsize
Y = np.array(ds_grid.Y.values)
X = np.array(ds_grid.X.values)
center_Y = Y[-1]+(Y[0]-Y[-1])/2
center_X = X[0]+(X[-1]-X[0])/2

# Source array.
if smb:
    src_all = np.array(ds_grid.__xarray_dataarray_variable__.values)
    #src_all = np.array(ds_grid.mb_monthly.values)
else:
    src_elev = np.array(ds_grid.elevation.values)
    src_gl_frac = np.array(ds_grid.glacier_fraction.values)

# Source projection. WGS84, UTM33 (EPSG:32633)
src_crs = {'init': 'EPSG:32633'}  

# Define destination shape.
if smb:
    src_width = src_all.shape[2]
    src_height = src_all.shape[1]
else:
    src_width = src_elev.shape[1]
    src_height = src_elev.shape[0]

# Translation takes in upper left corner. 
src_transform = A.translation((X[0] - cellsize/2), (Y[0] + cellsize/2)) * A.scale(cellsize, -cellsize)
bbox = ((X[0]-cellsize/2),(Y[-1]-cellsize/2),(X[-1]+cellsize/2),(Y[0]+cellsize/2))

# Destination projection. WGS84, UTM32 (EPSG:32632)
dst_crs = {'init': 'EPSG:32632'}

# Calculate destination transform from source transform, new 
# coordinates and new resolution. 
dst_transform, dst_width, dst_height = calculate_default_transform(
    src_crs, dst_crs, 
    src_width, src_height,
    left=bbox[0],
    bottom=bbox[1],
    right=bbox[2],
    top=bbox[3],
    resolution=cellsize)

# Get shape of destination array.
dst_shape = (dst_height, dst_width)

# Initialize destination array from destination shape.
if smb:
    dst_shape_all = (src_all.shape[0], dst_height, dst_width)
    destination = np.zeros(dst_shape, np.float32)
    dest_all = np.empty(dst_shape_all, np.float32)
    dest_all.fill(np.nan)
else:
    dst_shape_all = (dst_height, dst_width)
    destination_elev = np.zeros(dst_shape, np.float32)
    dest_elev = np.empty(dst_shape_all, np.float32)
    dest_elev.fill(np.nan)
    destination_gl_frac = np.zeros(dst_shape, np.float32)
    dest_gl_frac = np.empty(dst_shape_all, np.float32)
    dest_gl_frac.fill(np.nan)

# Reproject
if smb:
    for i in range(0,src_all.shape[0]):
    
        # Read source dataset as array.
        source = src_all[i,:,:]

        # Set kwargs.
        #kwargs = src.meta.copy()
        #kwargs.update({
        #    'crs': dst_crs,
        #    'transform': dst_transform,
        #    'width': dst_width,
        #    'height': dst_height})

        # Reproject source dataset to destination dataset with new shape and 
        # transform and write to file. 
        #with rasterio.open(out_path + out_filename, 'w', **kwargs) as dst:
        reproject(source,
                  destination,
                  src_transform=src_transform,
                  src_crs=src_crs,
                  dst_transform=dst_transform,
                  dst_crs=dst_crs,
                  src_nodata = np.nan,
                  dst_nodata = np.nan,
                  resampling=Resampling.nearest)   

        dest_all[i,:,:] = destination
        
else:
    # Read source dataset as array.
        source_elev = src_elev
        source_gl_frac = src_gl_frac

        # Set kwargs.
        #kwargs = src.meta.copy()
        #kwargs.update({
        #    'crs': dst_crs,
        #    'transform': dst_transform,
        #    'width': dst_width,
        #    'height': dst_height})

        # Reproject source dataset to destination dataset with new shape and 
        # transform and write to file. 
        #with rasterio.open(out_path + out_filename, 'w', **kwargs) as dst:
        reproject(source_elev,
                  destination_elev,
                  src_transform=src_transform,
                  src_crs=src_crs,
                  dst_transform=dst_transform,
                  dst_crs=dst_crs,
                  src_nodata = np.nan,
                  dst_nodata = np.nan,
                  resampling=Resampling.nearest)   

        dest_elev = destination_elev
        
        reproject(source_gl_frac,
                  destination_gl_frac,
                  src_transform=src_transform,
                  src_crs=src_crs,
                  dst_transform=dst_transform,
                  dst_crs=dst_crs,
                  src_nodata = np.nan,
                  dst_nodata = np.nan,
                  resampling=Resampling.nearest)   

        dest_gl_frac = destination_gl_frac

X_dest = np.arange(dst_transform[2] + cellsize/2 , dst_transform[2] + dst_width*cellsize + cellsize/2,cellsize)
Y_dest = np.arange(dst_transform[5] - cellsize/2, dst_transform[5] - dst_height*cellsize - cellsize/2, -cellsize)

if smb:
    da_dest = xr.DataArray(data=dest_all,
                           coords= {'year_month': ds_grid.year_month,
                                    'Y': Y_dest,
                                    'X': X_dest},
                           dims=["year_month", "Y", "X"],
                           attrs={'Name': 'Gridded monthly mass balance',
                                  'res': cellsize,
                                  'proj': 'EPSG32632',
                                  'unit': 'mm w.e.'})
    da_dest.name = 'mb_monthly'
    
    if save:
        da_dest.to_netcdf(filepath_data + filename_save)
else:
    da_dest_elev = xr.DataArray(data=dest_elev,
                                coords= {'Y': Y_dest,
                                         'X': X_dest},
                                dims=["Y", "X"],  
                                attrs={'Name': 'Surface elevation seNorge model',
                                       'res': cellsize,
                                       'proj': 'EPSG32632',
                                       'unit': 'm'})
    da_dest_elev.name = 'surface_senorge'

    da_dest_gl_frac = xr.DataArray(data=dest_gl_frac,
                                   coords= {'Y': Y_dest,
                                            'X': X_dest},
                                   dims=["Y", "X"],  
                                   attrs={'Name': 'Dummy glacier fraction',
                                          'res': cellsize,
                                          'proj': 'EPSG32632',
                                          'unit': '-'})
    da_dest_gl_frac.name = 'dummy_glacier_fraction'
    
    #ds_dest = xr.merge([da_dest_elev, da_dest_gl_frac])
    
    #refdata = {'Name': 'Reference DEM',
    #           'res': cellsize,
    #           'proj': 'EPSG32632'}
    
    #ds_dest.attrs = refdata
    
    if save:
        #da_dest.to_netcdf(filepath_data + filename_save)
        da_dest_elev.to_netcdf(filepath_data + filename_save)
        da_dest_gl_frac.to_netcdf(filepath_data + filename_save)

#%% Reproject 100m gridded data from UTM33 to UTM32 coordinates

filepath_data = 'C:/Users/kasj/mb_model_ref_smb/simulation_data/JOB_ref_SMB/'
filename_grid = 'glacier_spec_fraction_JOB_ref_SMB_100m_1966.nc'
filepath_grid = filepath_data + filename_grid

filename_monthly_mb_coarse = 'monthly_refmb_JOB_1km_1960_2020_UTM32.nc'
filepath_grid_coarse = filepath_data + filename_monthly_mb_coarse

coarse_cellsize = 1000
source_cellsize = 100


with xr.open_dataset(filepath_grid_coarse) as ds_grid_coarse_out:
    ds_grid_coarse = ds_grid_coarse_out
    
# Source resolution and coordinates.
#cellsize = source_cellsize
Y_coarse = np.array(ds_grid_coarse.Y.values)
X_coarse = np.array(ds_grid_coarse.X.values)
bbox_coarse = ((X_coarse[0]-coarse_cellsize/2),(Y_coarse[-1]-coarse_cellsize/2),
               (X_coarse[-1]+coarse_cellsize/2),(Y_coarse[0]+coarse_cellsize/2))

coarse_width = X_coarse.shape[0]
coarse_height = Y_coarse.shape[0]

fine_width = coarse_width * (coarse_cellsize/source_cellsize)
fine_height = coarse_height * (coarse_cellsize/source_cellsize)

filename_save = 'glacier_spec_fraction_JOB_ref_SMB_100m_1966_UTM32.nc'

with xr.open_dataset(filepath_grid) as ds_grid_out:
    ds_grid = ds_grid_out

# Source resolution and coordinates.
cellsize = source_cellsize
Y = np.array(ds_grid.Y.values)
X = np.array(ds_grid.X.values)
#center_Y = Y[-1]+(Y[0]-Y[-1])/2
#center_X = X[0]+(X[-1]-X[0])/2

src_gl_frac = np.array(ds_grid.glacier_specific_fraction.values)
#src_gl_frac = np.nansum(src_gl_frac_ind, axis=0)

# Source projection. WGS84, UTM33 (EPSG:32633)
src_crs = {'init': 'EPSG:32633'}  

# Define destination shape.
src_width = src_gl_frac.shape[2]
src_height = src_gl_frac.shape[1]

# Translation takes in upper left corner. 
src_transform = A.translation((X[0] - cellsize/2), (Y[0] + cellsize/2)) * A.scale(cellsize, -cellsize)
bbox = ((X[0]-cellsize/2),(Y[-1]-cellsize/2),(X[-1]+cellsize/2),(Y[0]+cellsize/2))
#
# Destination projection. WGS84, UTM32 (EPSG:32632)
dst_crs = {'init': 'EPSG:32632'}

dst_transform = A.translation((bbox_coarse[0]), (bbox_coarse[3])) * A.scale(cellsize, -cellsize)
dst_height = int(fine_height)
dst_width = int(fine_width)

# Get shape of destination array.
dst_shape = (dst_height, dst_width)

# Initialize destination array from destination shape.
# if smb:
#     dst_shape_all = (src_all.shape[0], dst_height, dst_width)
#     destination = np.zeros(dst_shape, np.float32)
#     dest_all = np.empty(dst_shape_all, np.float32)
#     dest_all.fill(np.nan)
# else:

# Initialize destination array from destination shape.

dst_shape_all = (src_gl_frac.shape[0], dst_height, dst_width)    
#dst_shape_all = (dst_height, dst_width)
destination_gl_frac = np.zeros(dst_shape, np.float32)
dest_gl_frac = np.empty(dst_shape_all, np.float32)
dest_gl_frac.fill(np.nan)

# Reproject
for i in range(0,src_gl_frac.shape[0]):
    
    # Read source dataset as array.
    source_gl_frac = src_gl_frac[i,:,:]

        # Set kwargs.
        #kwargs = src.meta.copy()
        #kwargs.update({
        #    'crs': dst_crs,
        #    'transform': dst_transform,
        #    'width': dst_width,
        #    'height': dst_height})

        # Reproject source dataset to destination dataset with new shape and 
        # transform and write to file. 
        #with rasterio.open(out_path + out_filename, 'w', **kwargs) as dst:
    reproject(source_gl_frac,
              destination_gl_frac,
              src_transform=src_transform,
              src_crs=src_crs,
              dst_transform=dst_transform,
              dst_crs=dst_crs,
              src_nodata = np.nan,
              dst_nodata = np.nan,
              resampling=Resampling.nearest)   

    dest_gl_frac[i,:,:] = destination_gl_frac
        

X_dest = np.arange(dst_transform[2] + cellsize/2 , dst_transform[2] + dst_width*cellsize + cellsize/2,cellsize)
#Y_dest = np.arange(dst_transform[5] - dst_height*cellsize + cellsize/2, dst_transform[5] + cellsize/2,cellsize)
Y_dest = np.arange(dst_transform[5] - cellsize/2, dst_transform[5] - dst_height*cellsize - cellsize/2, -cellsize)
breid = np.array(ds_grid.BREID.values)

da_dest_gl_frac = xr.DataArray(data=dest_gl_frac,
                               coords= {'BREID': breid,
                                        'Y': Y_dest,
                                        'X': X_dest},
                               dims=["BREID","Y", "X"],  
                               attrs={'Name': 'Glacier fraction',
                                       'res': cellsize,
                                       'proj': 'EPSG32632',
                                       'unit': '-'})
da_dest_gl_frac.name = 'glacier_specific_fraction'
    
    #ds_dest = xr.merge([da_dest_elev, da_dest_gl_frac])
    
    #refdata = {'Name': 'Reference DEM',
    #           'res': cellsize,
    #           'proj': 'EPSG32632'}
    
    #ds_dest.attrs = refdata
    
    #if save:
da_dest_gl_frac.to_netcdf(filepath_data + filename_save)
        #da_dest_elev.to_netcdf(filepath_data + 'downscale_smb_june2023/dem_JOB_ref_SMB_1km_UTM32.nc')
        #da_dest_gl_frac.to_netcdf(filepath_data + 'downscale_smb_june2023/gl_frac_dummy_JOB_ref_SMB_1km_UTM32.nc')

#da_dest[501,:,:].plot(cmap=plt.cm.RdBu, cbar_kwargs={'label':'Monthly mass balance (mm w.e.)'})
# ds_grid.__xarray_dataarray_variable__[-49,:,:].plot(cmap=plt.cm.RdBu, cbar_kwargs={'label':'Monthly mass balance (mm w.e.)'})
# plt.xlabel('$UTM33_{east}$')
# plt.ylabel('$UTM33_{north}$')
#plt.title('Oct 2001')

#da_dest.to_netcdf('C:/Users/kasj/mb_model_ref_smb/simulation_data/JOB_ref_SMB/results/monthly_refmb_JOB_100m_1960_2020_UTM32.nc')



#%% Reproject 100m gridded data from UTM33 to UTM32 coordinates based on coordinates of 1km datasets

filepath_data = 'C:/Users/kasj/mb_model_ref_smb/simulation_data/JOB_ref_SMB/'
filename_fine_dem = 'dem/dem_JOB_ref_SMB_100m_dummy.nc'
filename_monthly_mb_coarse = 'monthly_refmb_JOB_1km_2021_2100_UTM32.nc'
filepath_grid_coarse = filepath_data + filename_monthly_mb_coarse
filepath_grid_fine = filepath_data + filename_fine_dem

coarse_cellsize = 1000
cellsize = 100

with xr.open_dataset(filepath_grid_coarse) as ds_grid_coarse_out:
    ds_grid_coarse = ds_grid_coarse_out
    
with xr.open_dataset(filepath_grid_fine) as ds_grid_fine_out:
    ds_grid_fine = ds_grid_fine_out
    
# Source resolution and coordinates.
#cellsize = source_cellsize
Y_coarse = np.array(ds_grid_coarse.Y.values)
X_coarse = np.array(ds_grid_coarse.X.values)
bbox_coarse = ((X_coarse[0]-coarse_cellsize/2),(Y_coarse[-1]-coarse_cellsize/2),
               (X_coarse[-1]+coarse_cellsize/2),(Y_coarse[0]+coarse_cellsize/2))

coarse_width = X_coarse.shape[0]
coarse_height = Y_coarse.shape[0]

fine_width = coarse_width * (coarse_cellsize/cellsize)
fine_height = coarse_height * (coarse_cellsize/cellsize)

#center_Y = Y[-1]+(Y[0]-Y[-1])/2
#center_X = X[0]+(X[-1]-X[0])/2
# Y_coarse = np.array(ds_grid_coarse.Y.values)
# X_coarse = np.array(ds_grid_coarse.Y.values)

# Source array.
src_elev = np.array(ds_grid_fine.elevation.values)
src_gl_frac = np.array(ds_grid_fine.glacier_fraction.values)

# Source projection. WGS84, UTM33 (EPSG:32633)
src_crs = {'init': 'EPSG:32633'}  

# Define destination shape.
src_width = src_elev.shape[1]
src_height = src_elev.shape[0]

# Translation takes in upper left corner. 
Y = np.array(ds_grid_fine.Y.values)
X = np.array(ds_grid_fine.X.values)
src_transform = A.translation((X[0] - cellsize/2), (Y[0] + cellsize/2)) * A.scale(cellsize, -cellsize)
bbox = ((X[0]-cellsize/2),(Y[-1]-cellsize/2),(X[-1]+cellsize/2),(Y[0]+cellsize/2))
# x_min = (X[0]-cellsize/2)
# y_min = (Y[-1]-cellsize/2)
# x_max = (X[-1]+cellsize/2)
# y_max = (Y[0]+cellsize/2)
# #x_min, y_min, x_max, y_max = bounds
# feature = {
#     "type": "Polygon",
#     "coordinates": [
#        [[x_max, y_min], 
#         [x_max, y_max], 
#         [x_min, y_max], 
#         [x_min, y_min], 
#         [x_max, y_min]]
#    ]
# }

# import rasterio.warp
# from rasterio.crs import CRS
# feature_proj = rasterio.warp.transform_geom(CRS.from_epsg(32633), CRS.from_epsg(32632), feature)

# Destination projection. WGS84, UTM32 (EPSG:32632)
dst_crs = {'init': 'EPSG:32632'}

# Create destination array.
#destination = np.zeros((src_height,src_width), np.float32)

#with rasterio.open(in_path + in_filename, 'r') as src:
#src = rasterio.open(in_path + in_filename)

# Destination: a 1024 x 1024 dataset in Web Mercator (EPSG:3857)
# with origin at 0.0, 0.0.
#dst_shape = (1024, 1024)
#dst_transform = A.translation(-237481.5, 237536.4) * A.scale(425.0, -425.0)
#dst_crs = {'init': 'EPSG:3857'}
#destination = np.zeros(dst_shape, np.uint8)

# Calculate destination transform from source transform, new 
# coordinates and new resolution. 
# dst_transform, dst_width, dst_height = calculate_default_transform(
#     src_crs, dst_crs, 
#     src_width, src_height,
#     left=bbox[0],
#     bottom=bbox[1],
#     right=bbox[2],
#     top=bbox[3],
#     resolution=cellsize)

dst_transform = A.translation((bbox_coarse[0]), (bbox_coarse[3])) * A.scale(cellsize, -cellsize)
dst_height = int(fine_height)
dst_width = int(fine_width)

# Get shape of destination array.
dst_shape = (dst_height, dst_width)

# Initialize destination array from destination shape.
# if smb:
#     dst_shape_all = (src_all.shape[0], dst_height, dst_width)
#     destination = np.zeros(dst_shape, np.float32)
#     dest_all = np.empty(dst_shape_all, np.float32)
#     dest_all.fill(np.nan)
# else:
dst_shape_all = (dst_height, dst_width)
destination_elev = np.zeros(dst_shape, np.float32)
dest_elev = np.empty(dst_shape_all, np.float32)
dest_elev.fill(np.nan)
destination_gl_frac = np.zeros(dst_shape, np.float32)
dest_gl_frac = np.empty(dst_shape_all, np.float32)
dest_gl_frac.fill(np.nan)

# Reproject
if smb:
    for i in range(0,src_all.shape[0]):
    
        # Read source dataset as array.
        source = src_all[i,:,:]

        # Set kwargs.
        #kwargs = src.meta.copy()
        #kwargs.update({
        #    'crs': dst_crs,
        #    'transform': dst_transform,
        #    'width': dst_width,
        #    'height': dst_height})

        # Reproject source dataset to destination dataset with new shape and 
        # transform and write to file. 
        #with rasterio.open(out_path + out_filename, 'w', **kwargs) as dst:
        reproject(source,
                  destination,
                  src_transform=src_transform,
                  src_crs=src_crs,
                  dst_transform=dst_transform,
                  dst_crs=dst_crs,
                  src_nodata = np.nan,
                  dst_nodata = np.nan,
                  resampling=Resampling.nearest)   

        dest_all[i,:,:] = destination
        
else:
    # Read source dataset as array.
        source_elev = src_elev
        source_gl_frac = src_gl_frac

        # Set kwargs.
        #kwargs = src.meta.copy()
        #kwargs.update({
        #    'crs': dst_crs,
        #    'transform': dst_transform,
        #    'width': dst_width,
        #    'height': dst_height})

        # Reproject source dataset to destination dataset with new shape and 
        # transform and write to file. 
        #with rasterio.open(out_path + out_filename, 'w', **kwargs) as dst:
        reproject(source_elev,
                  destination_elev,
                  src_transform=src_transform,
                  src_crs=src_crs,
                  dst_transform=dst_transform,
                  dst_crs=dst_crs,
                  src_nodata = np.nan,
                  dst_nodata = np.nan,
                  resampling=Resampling.nearest)   

        dest_elev = destination_elev
        
        reproject(source_gl_frac,
                  destination_gl_frac,
                  src_transform=src_transform,
                  src_crs=src_crs,
                  dst_transform=dst_transform,
                  dst_crs=dst_crs,
                  src_nodata = np.nan,
                  dst_nodata = np.nan,
                  resampling=Resampling.nearest)   

        dest_gl_frac = destination_gl_frac

X_dest = np.arange(dst_transform[2] + cellsize/2 , dst_transform[2] + dst_width*cellsize + cellsize/2,cellsize)
#Y_dest = np.arange(dst_transform[5] - dst_height*cellsize + cellsize/2, dst_transform[5] + cellsize/2,cellsize)
Y_dest = np.arange(dst_transform[5] - cellsize/2, dst_transform[5] - dst_height*cellsize - cellsize/2, -cellsize)

if smb:
    da_dest = xr.DataArray(data=dest_all,
                           coords= {'year_month': ds_grid.year_month,
                                    'Y': Y_dest,
                                    'X': X_dest},
                           dims=["year_month", "Y", "X"],  
                           attrs={'Name': 'Gridded monthly mass balance',
                                  'res': cellsize,
                                  'proj': 'EPSG32632',
                                  'unit': 'mm w.e.'})
    da_dest.name = 'mb_monthly'
    
    if save:
        da_dest.to_netcdf(filepath_data + filename_save)
else:
    da_dest_elev = xr.DataArray(data=dest_elev,
                                coords= {'Y': Y_dest,
                                         'X': X_dest},
                                dims=["Y", "X"],  
                                attrs={'Name': 'Surface elevation seNorge model',
                                       'res': cellsize,
                                       'proj': 'EPSG32632',
                                       'unit': 'm'})
    da_dest_elev.name = 'surface_modelled'
    
    ds_dest_elev = da_dest_elev.to_dataset(promote_attrs=True)

    da_dest_gl_frac = xr.DataArray(data=dest_gl_frac,
                                   coords= {'Y': Y_dest,
                                            'X': X_dest},
                                   dims=["Y", "X"],  
                                   attrs={'Name': 'Dummy glacier fraction',
                                          'res': cellsize,
                                          'proj': 'EPSG32632',
                                          'unit': '-'})
    da_dest_gl_frac.name = 'dummy_glacier_fraction'
    
    #ds_dest = xr.merge([da_dest_elev, da_dest_gl_frac])
    
    #refdata = {'Name': 'Reference DEM',
    #           'res': cellsize,
    #           'proj': 'EPSG32632'}
    
    #ds_dest.attrs = refdata
    
    if save:
        #ds_dest.to_netcdf(filepath_data + filename_save)
        ds_dest_elev.to_netcdf(filepath_data + 'dem_JOB_ref_SMB_100m_UTM32.nc')
        da_dest_gl_frac.to_netcdf(filepath_data + 'gl_frac_dummy_JOB_ref_SMB_100m_UTM32.nc')

#da_dest[501,:,:].plot(cmap=plt.cm.RdBu, cbar_kwargs={'label':'Monthly mass balance (mm w.e.)'})
# ds_grid.__xarray_dataarray_variable__[-49,:,:].plot(cmap=plt.cm.RdBu, cbar_kwargs={'label':'Monthly mass balance (mm w.e.)'})
# plt.xlabel('$UTM33_{east}$')
# plt.ylabel('$UTM33_{north}$')
#plt.title('Oct 2001')

#da_dest.to_netcdf('C:/Users/kasj/mb_model_ref_smb/simulation_data/JOB_ref_SMB/results/monthly_refmb_JOB_100m_1960_2020_UTM32.nc')

#%% Adjust coordinates of one map to coordinates of another.
# Adjust coordinates of 100 1966-DEM (geotiff) to coordinates of 
# 100m DEM that corresponds to seNorge DEM in UTM32

filepath_data = 'C:/Users/kasj/mb_model_ref_smb/simulation_data/JOB_ref_SMB/downscale_smb_june2023/'
filename_tif = 'dtm1966_Mosaic_dtm100_merge.tif'
            
# Open DEM as xarray DataArray.
da_dem = xr.open_rasterio(filepath_data + filename_tif)
        
# Squeeze and drop 'band' coordinate such that dataArray
# dimensions are (y,x).
da_dem = da_dem.squeeze(dim='band', drop=True)
            
# Rename coordinates of dataArray variables 'x' and 'y' to 
# 'X' and 'Y' (capitalized).
da_dem = da_dem.rename({'x':'X', 'y':'Y'})
            
# Get cellsize of dataArray.
res = da_dem.res[0]

# Open DTM with target coordinates
filename_target = 'dem_JOB_ref_SMB_100m_UTM32.nc'

with xr.open_dataset(filepath_data + filename_target) as ds_grid_out:
    ds_grid = ds_grid_out
    
# Crop DEM with target values
X_target = ds_grid.X
Y_target = ds_grid.Y
cellsize=100
dst_crs = {'init': 'EPSG:32632'}
dst_width = X_target.values.shape[0]
dst_height = Y_target.values.shape[0]
bbox = ((X_target[0]-cellsize/2),(Y_target[-1]-cellsize/2),
               (X_target[-1]+cellsize/2),(Y_target[0]+cellsize/2))

dst_transform = A.translation((X_target.values[0] - cellsize/2), (Y_target.values[0] + cellsize/2)) * A.scale(cellsize, -cellsize)

transform = da_dem.transform
src_transform = rasterio.Affine(transform[0],transform[1],transform[2],transform[3],transform[4],transform[5] )

dst_crs = {'init': 'EPSG:32632'}
    
dst_array = np.zeros((dst_height, dst_width))
src_array = np.array(da_dem.values)

reproject(source=src_array,
          destination=dst_array,
          src_transform=src_transform,
          src_crs=src_crs,
          dst_transform=dst_transform,
          dst_crs=src_crs,
          resampling=Resampling.nearest)

da_dest_elev = xr.DataArray(data=dst_array,
                            coords= {'Y': Y_target,
                                     'X': X_target},
                            dims=["Y", "X"],  
                            attrs={'Name': 'Surface elevation seNorge model',
                                   'res': cellsize,
                                   'proj': 'EPSG32632',
                                   'unit': 'm'})
da_dest_elev.name = 'surface_modelled'
ds_dest_elev = da_dest_elev.to_dataset(promote_attrs=True)

ds_dest_elev.to_netcdf(filepath_data + 'dem1966_JOB_ref_SMB_100m_UTM32.nc')


#da_dem_crop = da_dem.sel(X=X_target, Y=Y_target, method="nearest")
