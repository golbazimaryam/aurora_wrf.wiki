# Aurora model fine tuning notes:

## 1. Introduction

This document summarizes our experiences adapting the Aurora weather prediction model to work with NCAR RDA 4km regional WRF data. It covers what Aurora model requires for fine tuning, our approach, challenges, and potential solutions.

## 2. Aurora Model Input Requirements

The Aurora model expects specific types and structures of input data:

### Standard Input Variables

**Static Variables** (single time point):
- `z`: surface level geopotential (m2/s2); NOTE: this is not the geopotential height; Φ is the "gravitational potential" per unit mass.
- `lsm`: LANDMASK (1=land, 0=water) - shape: `(lat, lon)`
- `slt`: ISLTYP: Soil type category - shape: `(lat, lon)`

**Surface Variables** (3d vars):
- `2t`: 2-meter temperature - shape: `(batch, time, height, width)`
- `10u`: 10-meter u-wind component - shape: `(batch, time, height, width)`
- `10v`: 10-meter v-wind component - shape: `(batch, time, height, width)`
- `msl`: Mean sea level pressure - shape: `(batch, time, height, width)`

**Atmospheric Variables** (3D atmospheric structure; 5D tensors):
- `z`: Geopotential - shape: `(batch, time, pressure_levels, height, width)` m^2 / s^2
- `u`: U-wind component - shape: `(batch, time, pressure_levels, height, width)` m/s
- `v`: V-wind component - shape: `(batch, time, pressure_levels, height, width)` m/s
- `t`: Air temperature - shape: `(batch, time, pressure_levels, height, width)`  K
- `q`: Specific humidity - shape: `(batch, time, pressure_levels, height, width)` kg/kg

**Metadata** (required for proper model operation):
- `lat`: Latitude values - shape: `(height,)` or `(height, width)` - must be strictly decreasing
- `lon`: Longitude values - shape: `(width,)` or `(height, width)` - must be strictly increasing
- `time`: Tuple of datetime objects for each time step
- `atmos_levels`: Tuple of pressure levels in hPa

### Critical Constraints
From Aurora page: 
1- "If you require optimal performance, then the data that you use needs to be exactly right. This means that you should provide exactly the right variables at exactly the right pressure levels from exactly the right source."

2- This also means that the performance of the model will be sensitive to how the data is regridded. For optimal performance, you should ensure that the data is regridded exactly like the data seen during pretraining and fine-tuning.

Sensitive variables:

1. **Pressure Levels**: Aurora expects **exactly 13 standard pressure levels**:
   ```python
   standard_levels = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]  # in hPa
   ```

2. **Spatial Dimensions**: Height and width must be multiples of `patch_size` (4)

3. **Normalization**: Model has hardcoded normalization parameters for each variable at each standard level

4. **Architecture Limitations**:
   - Normalization statistics are hardcoded for exactly 13 pressure levels

### Normalization Parameters

The Aurora model uses predefined normalization parameters for each variable. For example, from `normalisation.py`:

Question: How do we change these for WRF if changing is necessary at all? NOTE from Aurora for running hres0.1: 

"It is also possible to use the [static variables from IFS HRES analysis](https://rda.ucar.edu/datasets/ds113.1/) regridded to 0.1° resolution. However, these static variables will not be exactly equal to the ones we used, which might impact performance. If you download the static variables yourself, you must adjust the normalisation statistics. You can do that in the following way:

`from aurora import AuroraHighRes`
`model = AuroraHighRes(`
    `# Use manually downloaded and regridded static variables.`
    `surf_stats={"z": (-3.270407e03, 6.540335e04)},`
`)`
`model.load_checkpoint("microsoft/aurora", "aurora-0.1-finetuned.ckpt")`
The specific values above should work reasonably.

See [the API](https://microsoft.github.io/aurora/api.html#aurora.Aurora.__init__) for a description of surf_vars. Generally, the first value in the tuple should be min(static_z) and the second value max(static_z) - min(static_z)."

Aurora paper note: (https://arxiv.org/pdf/2405.13063)

"We collectively call the scales and centres the normalisation statistics. The centres are estimated by the
empirical means computed over the whole ERA5 training data, and the scales are estimated by the empirical
standard deviations computed over the whole ERA5 training data. These normalisation statistics are then
used for all datasets"

Normalisation.py file:
```python
# Excerpt from Aurora's normalization parameters
locations: dict[str, float] = {
    "z": -1.386496e03,
    "lsm": 0.000000e00,
    "slt": 0.000000e00,
    "2t": 2.785140e02,
    "10u": -5.135059e-02,
    "10v": 1.891580e-01,
    "msl": 1.009578e05,
    "z_50": 1.993730e05,
    # ... (parameters for each standard level)
}

scales: dict[str, float] = {
    "z": 5.884467e04,
    "lsm": 1.000000e00,
    "slt": 7.000000e00,
    "2t": 2.122036e01,
    "10u": 5.547512e00,
    "10v": 4.765339e00,
    "msl": 1.332246e03,
    "z_50": 5.875553e03,
    # ... (scales for each standard level)
}
```

These dictionaries include entries for every variable at every standard pressure level, demonstrating how tightly coupled the model architecture is to the expected levels.

## 3. Testing with Mock Data

We tested various configurations using synthetic data to understand Aurora's flexibility:

### Mock Data Example

```python
# Mock data generation function
def create_aurora_batch(batch_size=1, time_step=4, grid_height=16, grid_width=32, pressure_levels=13):
    # Create random data with specified dimensions
    surf_vars = {
        "2t": torch.rand(batch_size, time_step, grid_height, grid_width),
        "10u": torch.rand(batch_size, time_step, grid_height, grid_width),
        "10v": torch.rand(batch_size, time_step, grid_height, grid_width)
    }

    static_vars = {
        "z": torch.rand(grid_height, grid_width)  # No batch dimension for static vars
    }

    # Generate specific pressure levels (values matter!)
    if pressure_levels == 13:
        p_levels = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
    else:
        # Generate evenly distributed pressure levels (causes errors if not standard)
        step = (1000 - 100) // (pressure_levels - 1)
        p_levels = tuple(range(100, 1001, step))

    atmos_vars = {
        "z": torch.rand(batch_size, time_step, pressure_levels, grid_height, grid_width),
        "u": torch.rand(batch_size, time_step, pressure_levels, grid_height, grid_width),
        "v": torch.rand(batch_size, time_step, pressure_levels, grid_height, grid_width),
        "t": torch.rand(batch_size, time_step, pressure_levels, grid_height, grid_width),
        "q": torch.rand(batch_size, time_step, pressure_levels, grid_height, grid_width)
    }

    # Create batch with metadata
    batch = Batch(
        surf_vars=surf_vars,
        static_vars=static_vars,
        atmos_vars=atmos_vars,
        metadata=Metadata(...)
    )

    return batch
```

### Mock Data Testing Results

| Test Case | Result | Notes |
|-----------|--------|-------|
| Standard 13 pressure levels | ✅ Success | Using exactly the standard pressure levels |
| Fewer pressure levels (e.g., 7) | ✅ Success | Works if all levels match subset of standard levels |
| 25 pressure levels | ❌ Failed | Error: Cannot find normalization for non-standard level |
| Missing static variables | ✅ Success | Limited subset of static variables works |
| Custom grid dimensions | ✅ Success | Works when dimensions are multiples of patch_size |
| Regional lat/lon range | ✅ Success | Model adapts to regional coordinate ranges |

This testing revealed the model is tolerant of some variability (grid size, subset of static variables) but strictly requires pressure levels to be a subset of the standard 13 levels.

## 4. Working with WRF Regional Data

Our WRF data has different structure and resolution than Aurora's training data:

### WRF Data Characteristics

- **Temporal Structure**:
  - 2D surface data: Hourly files
  - 3D atmospheric data: 3-hourly files

- **Spatial Resolution**:
  - Grid dimensions: 1419×1429
  - Not divisible by patch_size (4)

- **Vertical Structure**:
  - 50 pressure levels vs. Aurora's 13 standard levels
  - Levels in Pa rather than hPa

### Detailed Variable Mapping

1. **STATIC VARIABLES**:
   -  `z` ← `PBH` (2D file (shape: (1, 51, 1419, 1429)) Base state geopotential
   -  `lsm`  LANDMASK (2D file) 
   -  `slt` wrf static file : ISLTYP

2. **SURFACE VARIABLES**:
   -  `t2m` ← `T2` (2D file (shape: (1, 1419, 1429)))
   -  `u10` ← `U10` (2D file (shape: (1, 1419, 1429)))
   -  `v10` ← `V10` (2D file (shape: (1, 1419, 1429)))
   -  `msl` ← `wrf.slp` 
            requires more variables to calculate mslp from WRF outputs. MSLP is not a standard wrf output.

3. **ATMOSPHERIC VARIABLES**:
   -  `t` ← `TK` (3D file (shape: (1, 50, 1419, 1429)))
   -  `u` ← `U` (3D file (shape: (1, 50, 1419, 1430))) - Note staggered grid
   -  `v` ← `V` (3D file (shape: (1, 50, 1420, 1429))) - Note staggered grid
   -  `q` ← `QVAPOR` (3D file (shape: (1, 50, 1419, 1429)))

**Additional Processing Required**:
- (Not sure if this is required for wind) De-staggering for U and V variables (different dimensions)
    Need to make sure if we need the U and V or the earth rotated vectors.
   ```python
   Uearth = U*cosalpha - V*sinalpha
   Vearth = V*cosalpha + U*sinalpha
   Urot, Vrot = map.rotate_vector(Uearth,Vearth,lons,lats)
   map.barbs(x, y, Urot, Vrot, color='blue')
   ```
- (!They exist!) Derivation of missing static variables (lsm, slt)
- Cropping grid to multiples of patch_size

## 5. Data Preparation Steps Implemented

We successfully created Aurora-compatible batch objects by using wrf-python

1. **WRF Data Loading**:
   - Used `wrf_python` package to get the WRF output files and to interpolate them to pressure levels.
   - Loaded 2D, 3D, and static WRF data for 4 days (for testing purposes), which would be 32 time inputs.

2. **Coordinate Processing**:
   - (Not sure what this means) Used `process_lat_lon` from `coord_util.py` to ensure coordinates met Aurora's requirements
   - Verified latitude was strictly decreasing (1419,) and longitude strictly increasing (1429,)

3. **Pressure Level Processing**:
   - Used `interplevel` from wrf_python to interpolate all variables to 13x pressure levels. 
   ```

4. **Atmospheric Variable Standardization**:
   - Used `standardize_atmospheric_vars` from `atmos_util.py` to adjust dimensions
   - Standardized all atmospheric variables to shape (2, 50, 1419, 1429)
   ```python
   H, W = surf["t2"].shape[1:]
   atom = standardize_atmospheric_vars(atom, target_levels=50, target_y=H, target_x=W)
   ```

5. **Batch Creation**:
   - Used `make_aurora_batch` from `batch_util.py` to create an Aurora batch object
   - Successfully assembled all processed components into a standardized batch
   - **Intentionally omitted** `lsm` and `slt` static variables since our mock data testing confirmed the model works without them
   ```python
   batch = make_aurora_batch(meta, surf, static, atom)
   ```

6. **Dimension Cropping**:
   - Used `crop_batch_to_multiple_of_4` from `crop_batch_mul4.py` to ensure dimensions compatible with patch_size=4
   - Cropped batch from 1419×1429 to 1416×1428
   - Removed 3 points from height and 1 point from width
   ```python
   cropped_batch = crop_batch_to_multiple_of_4(batch)
   # Output: "Cropping from 1419x1429 to 1416x1428"
   ```

7. **Validation Testing**:
   - Attempted inference with our prepared data before proceeding to fine-tuning
   - Verified shapes and structures at each step of processing with diagnostic print statements
   - Encountered compatibility issues with the pressure levels despite successful batch creation

### Final Batch Structure Example for wrf data (our)

The final batch object created had the following structure:

```python
# Structure of the cropped_batch created in our workflow
cropped_batch = Batch(
    # Surface variables - 2 time steps, 1416 height, 1428 width
    surf_vars={
        "2t": tensor of shape (1, 2, 1416, 1428),  # 2-meter temperature
        "10u": tensor of shape (1, 2, 1416, 1428),  # 10-meter u-wind
        "10v": tensor of shape (1, 2, 1416, 1428),  # 10-meter v-wind
        "msl": tensor of shape (1, 2, 1416, 1428),  # surface pressure
    },

    # Static variables - no batch dimension
    static_vars={
        "z": tensor of shape (1416, 1428),  # Geopotential height
        # 'lsm' and 'slt' intentionally omitted
    },

    # Atmospheric variables - 2 time steps, 50 pressure levels
    atmos_vars={
        "z": tensor of shape (1, 2, 50, 1416, 1428),  # Geopotential height
        "t": tensor of shape (1, 2, 50, 1416, 1428),  # Temperature
        "u": tensor of shape (1, 2, 50, 1416, 1428),  # U-wind
        "v": tensor of shape (1, 2, 50, 1416, 1428),  # V-wind
        "q": tensor of shape (1, 2, 50, 1416, 1428),  # Specific humidity
    },

    # Metadata
    metadata=Metadata(
        lat=tensor of shape (1416,),  # Decreasing latitudes
        lon=tensor of shape (1428,),  # Increasing longitudes
        time=(datetime(2015, 12, 1, 0, 0, 0), datetime(2015, 12, 1, 3, 0, 0)),
        atmos_levels=tuple of 50 pressure levels in Pa (from 5141 to 105286)
    )
)
```

## 6. Critical Issue: Pressure Level Incompatibility

Despite successful batch creation, we encountered a fundamental limitation when attempting inference:

```
Error during inference: Cannot find normalization for non-standard pressure level
```

These errors indicate:

1. The model's normalization is hardcoded for exactly 13 standard pressure levels
2. The model expects specific level values and fails when encountering non-standard levels
3. Simply providing a different number of levels or different level values causes failure
4. This appears to be a fundamental architectural constraint, not just a data formatting issue

### Specific Architecture Constraints

The model architecture has several hard constraints:

1. **Normalization Parameters**: Each variable at each pressure level has pre-defined normalization statistics
   ```python
   # The normalization function in Aurora's code:
   def normalise_atmos_var(
       x: torch.Tensor,
       name: str,
       atmos_levels: tuple[int | float, ...],
       unnormalise: bool = False
   ) -> torch.Tensor:
       """Normalise an atmospheric variable."""
       level_locations: list[int | float] = []
       level_scales: list[int | float] = []
       for level in atmos_levels:
           level_locations.append(locations[f"{name}_{level}"])
           level_scales.append(scales[f"{name}_{level}"])
   ```

2. **Grid Dimensions**:
   - Width must be divisible by patch_size (4)
   - Height can be handled by model if remainder is 1, otherwise needs preprocessing

3. **Vertical Structure**:
   - Hardcoded for specific pressure level values
   - Even standard pressure levels in non-standard order will fail

## 7. Potential Solutions

Based on our findings, we've identified two potential approaches to deal with non standard pressure levels:

### Approach 1: Data Adaptation

- **Vertical Interpolation**: Convert our 50 WRF levels to the 13 standard levels
- **Implementation**: Create interpolation utilities to transform pressure level data
- **Advantages**:
  - Works with existing model architecture (Hopefully)
  - Preserves pretrained knowledge
  - Simpler implementation

### Approach 2: Model Adaptation (Complex)

- **Architecture Modification**: Modify model to handle arbitrary pressure levels
- **Custom Normalization**: Create normalization parameters for all 50 levels in our data
  ```python
  # Would require extending the normalization dictionaries with our pressure levels
  locations.update({
      "z_118": computed_mean_for_z_at_118hPa,
      "t_118": computed_mean_for_t_at_118hPa,
      # ... for all variables at each of our 50 pressure levels
  })

  scales.update({
      "z_118": computed_std_for_z_at_118hPa,
      "t_118": computed_std_for_t_at_118hPa,
      # ... for all variables at each of our 50 pressure levels
  })
  ```
- **Compatibility Risk**: Even with custom normalization parameters, there's no guarantee the pretrained model will work with different pressure levels
