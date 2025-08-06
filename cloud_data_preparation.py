"""
Hyperspectral Data Loading and Processing with Enhanced Perlin Cloud Simulation
"""

import os
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import h5py
import noise
import random
import json
from datetime import datetime

# ========== PART 1: DATA LOADING UTILITIES ==========

def load_houston_data(file_path):
    """
    Load Houston hyperspectral data from .mat files
    Handles both newer (HDF5-based) and older (MATLAB v7.3) .mat formats
    
    Parameters:
    -----------
    file_path : str
        Path to the .mat file
        
    Returns:
    --------
    data : numpy.ndarray
        Hyperspectral data cube [height, width, bands]
    metadata : dict
        Dictionary containing any available metadata
    """
    try:
        # Try loading as a regular MATLAB file
        mat_data = sio.loadmat(file_path)
        
        # Extract the main data variable - common names in Houston datasets
        if 'Houston' in mat_data:
            data = mat_data['Houston']
        elif 'data' in mat_data:
            data = mat_data['data']
        else:
            # If the variable name is unknown, get the largest array
            data_vars = [k for k, v in mat_data.items() 
                        if not k.startswith('__') and isinstance(v, np.ndarray)]
            if data_vars:
                # Sort by total size and pick the largest
                largest_var = sorted(data_vars, key=lambda x: mat_data[x].size, reverse=True)[0]
                data = mat_data[largest_var]
            else:
                raise ValueError("Could not identify data variable in the .mat file")
                
        # Extract any metadata
        metadata = {k: v for k, v in mat_data.items() if not k.startswith('__') and k != 'Houston'}
        
    except NotImplementedError:
        # Handle HDF5-based .mat files (MATLAB v7.3 and newer)
        with h5py.File(file_path, 'r') as f:
            # Look for dataset keys
            keys = list(f.keys())
            
            # Common variable names in Houston datasets
            if 'Houston' in keys:
                data = np.array(f['Houston'])
            elif 'data' in keys:
                data = np.array(f['data'])
            else:
                # If the variable name is unknown, get the largest dataset
                largest_key = sorted(keys, key=lambda x: f[x].size, reverse=True)[0]
                data = np.array(f[largest_key])
            
            # Extract any metadata
            metadata = {k: np.array(v) for k, v in f.items() if k != 'Houston' and k != 'data'}
    
    # Ensure data is in [height, width, bands] format
    if data.ndim == 3:
        # Check if bands are the first dimension (common in some datasets)
        if data.shape[0] < data.shape[1] and data.shape[0] < data.shape[2]:
            data = np.transpose(data, (1, 2, 0))
    
    print(f"Loaded data shape: {data.shape}")
    return data, metadata

def load_ground_truth(file_path):
    """
    Load Houston ground truth data from .mat files
    
    Parameters:
    -----------
    file_path : str
        Path to the .mat file with ground truth labels
        
    Returns:
    --------
    gt : numpy.ndarray
        Ground truth labels
    """
    try:
        # Try loading as a regular MATLAB file
        mat_data = sio.loadmat(file_path)
        
        # Extract the ground truth variable - common names in Houston datasets
        if 'gt' in mat_data:
            gt = mat_data['gt']
        elif 'GT' in mat_data:
            gt = mat_data['GT']
        elif 'Houston_GT' in mat_data:
            gt = mat_data['Houston_GT']
        else:
            # If the variable name is unknown, get the largest array
            data_vars = [k for k, v in mat_data.items() 
                        if not k.startswith('__') and isinstance(v, np.ndarray)]
            if data_vars:
                # Sort by total size and pick the largest
                largest_var = sorted(data_vars, key=lambda x: mat_data[x].size, reverse=True)[0]
                gt = mat_data[largest_var]
            else:
                raise ValueError("Could not identify ground truth variable in the .mat file")
                
    except NotImplementedError:
        # Handle HDF5-based .mat files (MATLAB v7.3 and newer)
        with h5py.File(file_path, 'r') as f:
            # Look for dataset keys
            keys = list(f.keys())
            
            # Common variable names in Houston ground truth
            if 'gt' in keys:
                gt = np.array(f['gt'])
            elif 'GT' in keys:
                gt = np.array(f['GT'])
            elif 'Houston_GT' in keys:
                gt = np.array(f['Houston_GT'])
            else:
                # If the variable name is unknown, get the largest dataset
                largest_key = sorted(keys, key=lambda x: f[x].size, reverse=True)[0]
                gt = np.array(f[largest_key])
    
    print(f"Loaded ground truth shape: {gt.shape}")
    return gt

# ========== PART 2: DATA VISUALIZATION ==========

def visualize_rgb(hyperspectral_data, rgb_bands=(29, 20, 12), clip_percentile=99):
    """
    Create RGB visualization from hyperspectral data
    
    Parameters:
    -----------
    hyperspectral_data : numpy.ndarray
        Hyperspectral data cube [height, width, bands]
    rgb_bands : tuple
        Indices for (R, G, B) bands, default for Houston dataset
    clip_percentile : float
        Percentile for contrast stretching
    
    Returns:
    --------
    rgb_image : numpy.ndarray
        RGB image in [0, 1] range
    """
    # Extract RGB bands
    r = hyperspectral_data[:, :, rgb_bands[0]]
    g = hyperspectral_data[:, :, rgb_bands[1]]
    b = hyperspectral_data[:, :, rgb_bands[2]]
    
    # Stack and normalize
    rgb = np.stack([r, g, b], axis=-1)
    
    # Perform contrast stretching
    for i in range(3):
        p_max = np.percentile(rgb[:, :, i], clip_percentile)
        p_min = np.percentile(rgb[:, :, i], 100 - clip_percentile)
        rgb[:, :, i] = np.clip((rgb[:, :, i] - p_min) / (p_max - p_min), 0, 1)
    
    return rgb

# Add this modified function to your cloud_train.py or apply the change to cloud_data_preparation.py

def visualize_false_color(hyperspectral_data, nir_band=None, red_band=None, green_band=None, clip_percentile=99):
    """
    Create false color (NIR-R-G) visualization from hyperspectral data
    Automatically selects appropriate bands based on data dimensions
    
    Parameters:
    -----------
    hyperspectral_data : numpy.ndarray
        Hyperspectral data cube [height, width, bands]
    nir_band, red_band, green_band : int, optional
        Band indices for NIR, Red, Green channels. If None, automatically selected.
    clip_percentile : float
        Percentile for contrast stretching
    
    Returns:
    --------
    false_color_image : numpy.ndarray
        False color image in [0, 1] range
    """
    # Get number of bands
    num_bands = hyperspectral_data.shape[2]
    
    # Auto-select bands if not provided, ensuring they're within bounds
    if nir_band is None or nir_band >= num_bands:
        # Use the band at ~80% of available bands as NIR
        nir_band = min(int(num_bands * 0.8), num_bands - 1)
    
    if red_band is None or red_band >= num_bands:
        # Use the band at ~60% of available bands as Red
        red_band = min(int(num_bands * 0.6), num_bands - 1)
    
    if green_band is None or green_band >= num_bands:
        # Use the band at ~40% of available bands as Green
        green_band = min(int(num_bands * 0.4), num_bands - 1)
    
    # Extract bands
    nir = hyperspectral_data[:, :, nir_band]
    red = hyperspectral_data[:, :, red_band]
    green = hyperspectral_data[:, :, green_band]
    
    # Stack and normalize
    false_color = np.stack([nir, red, green], axis=-1)
    
    # Perform contrast stretching
    for i in range(3):
        p_max = np.percentile(false_color[:, :, i], clip_percentile)
        p_min = np.percentile(false_color[:, :, i], 100 - clip_percentile)
        false_color[:, :, i] = np.clip((false_color[:, :, i] - p_min) / (p_max - p_min), 0, 1)
    
    return false_color
def plot_spectral_profiles(hyperspectral_data, points, wavelengths=None, labels=None):
    """
    Plot spectral profiles for selected points in the image
    
    Parameters:
    -----------
    hyperspectral_data : numpy.ndarray
        Hyperspectral data cube [height, width, bands]
    points : list of tuples
        List of (y, x) coordinates to extract spectral profiles
    wavelengths : numpy.ndarray, optional
        Wavelengths corresponding to bands
    labels : list, optional
        Labels for each point
    """
    plt.figure(figsize=(12, 6))
    
    num_bands = hyperspectral_data.shape[2]
    if wavelengths is None:
        wavelengths = np.arange(num_bands)
    
    for i, (y, x) in enumerate(points):
        spectral_profile = hyperspectral_data[y, x, :]
        label = f"Point {i+1}" if labels is None else labels[i]
        plt.plot(wavelengths, spectral_profile, label=label)
    
    plt.xlabel("Band Index" if wavelengths is None else "Wavelength (nm)")
    plt.ylabel("Reflectance")
    plt.title("Spectral Profiles")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# ========== PART 3: ENHANCED PERLIN NOISE CLOUD GENERATION ==========

def generate_perlin_cloud_mask(shape, scale=100.0, octaves=6, persistence=0.5, 
                              lacunarity=2.0, seed=None, offset_x=0, offset_y=0):
    """
    Generate a Perlin noise cloud mask with additional randomness parameters
    
    Parameters:
    -----------
    shape : tuple
        Shape of the output mask (height, width)
    scale : float
        Scale of the noise (higher = smoother)
    octaves : int
        Number of octaves for the noise
    persistence : float
        Persistence parameter for the noise
    lacunarity : float
        Lacunarity parameter for the noise
    seed : int, optional
        Random seed for reproducibility
    offset_x, offset_y : float
        Offset parameters to shift the noise pattern
    
    Returns:
    --------
    cloud_mask : numpy.ndarray
        Cloud mask in range [0, 1]
    """
    if seed is not None:
        random.seed(seed)
    
    height, width = shape
    cloud_mask = np.zeros((height, width))
    
    for i in range(height):
        for j in range(width):
            # Generate more varied noise by adding offsets
            cloud_mask[i, j] = noise.pnoise2(
                (i/scale) + offset_x, 
                (j/scale) + offset_y, 
                octaves=octaves, 
                persistence=persistence,
                lacunarity=lacunarity,
                repeatx=height,
                repeaty=width,
                base=seed if seed is not None else 0
            )
    
    # Normalize to [0, 1] range
    cloud_mask = (cloud_mask - cloud_mask.min()) / (cloud_mask.max() - cloud_mask.min())
    
    # Apply slight Gaussian smoothing
    cloud_mask = gaussian_filter(cloud_mask, sigma=1.0)
    
    return cloud_mask

def apply_cloud_effects(hyperspectral_data, cloud_mask, 
                        attenuation_factor=0.8, 
                        scattering_factor=0.2,
                        band_weights=None,
                        cloud_brightness=1.0,
                        cloud_density=1.0):
    """
    Apply realistic cloud effects to hyperspectral data with enhanced parameters
    
    Parameters:
    -----------
    hyperspectral_data : numpy.ndarray
        Hyperspectral data cube [height, width, bands]
    cloud_mask : numpy.ndarray
        Cloud mask in range [0, 1], shape [height, width]
    attenuation_factor : float
        Factor controlling how much clouds block light
    scattering_factor : float
        Factor controlling how much clouds scatter light
    band_weights : numpy.ndarray, optional
        Band-specific weighting for cloud effects [bands]
    cloud_brightness : float
        Controls the brightness of clouds
    cloud_density : float
        Controls the density/opacity of clouds
        
    Returns:
    --------
    cloudy_data : numpy.ndarray
        Cloud-affected hyperspectral data
    """
    height, width, num_bands = hyperspectral_data.shape
    
    # Create band-specific weights if not provided
    if band_weights is None:
        # Default weights: more effect on visible/NIR, less on SWIR
        band_weights = np.ones(num_bands)
        
        # Assuming first bands are visible, middle are NIR, last are SWIR
        visible_end = num_bands // 3
        nir_end = 2 * num_bands // 3
        
        # More effect on visible bands
        band_weights[:visible_end] = 1.0
        # Moderate effect on NIR
        band_weights[visible_end:nir_end] = 0.7
        # Less effect on SWIR
        band_weights[nir_end:] = 0.3
    
    # Apply density factor to cloud mask
    modified_cloud_mask = np.power(cloud_mask, 1/max(0.1, cloud_density))
    
    # Expand cloud mask to match hyperspectral data dimensions
    expanded_cloud_mask = np.expand_dims(modified_cloud_mask, axis=2) * band_weights
    
    # Apply cloud effects:
    # 1. Attenuation: multiply by (1 - mask*attenuation)
    # 2. Scattering: add (mask*scattering*max_value)
    
    # Normalized attenuation factor (per band)
    attenuation = expanded_cloud_mask * attenuation_factor
    
    # Scattering effect (add brightness)
    max_values = np.max(hyperspectral_data, axis=(0, 1), keepdims=True)
    scattering = expanded_cloud_mask * scattering_factor * max_values * cloud_brightness
    
    # Apply both effects
    cloudy_data = hyperspectral_data * (1 - attenuation) + scattering
    
    return cloudy_data

def generate_random_cloud_params():
    """
    Generate random parameters for cloud generation with increased cloud coverage
    
    Returns:
    --------
    params : dict
        Dictionary of cloud generation parameters
    """
    params = {
        'scale': np.random.uniform(30, 150),  # Smaller scale = more, smaller clouds
        'octaves': np.random.randint(3, 9),
        'persistence': np.random.uniform(0.4, 0.9),  # Increased persistence
        'lacunarity': np.random.uniform(1.5, 3.0),
        'attenuation_factor': np.random.uniform(0.6, 0.95),  # Increased attenuation
        'scattering_factor': np.random.uniform(0.05, 0.4),
        'cloud_brightness': np.random.uniform(0.8, 1.5),
        'cloud_density': np.random.uniform(1.5, 3.0),  # Significantly increased density
        'offset_x': np.random.uniform(0, 100),
        'offset_y': np.random.uniform(0, 100)
    }
    return params

def create_cloud_training_data(hyperspectral_data, num_samples=100, patch_size=128, 
                               cloud_params=None, seed=None):
    """
    Create a training dataset of clean and cloudy image patches
    
    Parameters:
    -----------
    hyperspectral_data : numpy.ndarray
        Hyperspectral data cube [height, width, bands]
    num_samples : int
        Number of patch pairs to generate
    patch_size : int
        Size of patches to extract
    cloud_params : list of dict, optional
        List of parameter dictionaries for cloud generation
    seed : int, optional
        Random seed for reproducibility
    
    Returns:
    --------
    clean_patches : numpy.ndarray
        Clean patches [num_samples, patch_size, patch_size, bands]
    cloudy_patches : numpy.ndarray
        Cloudy patches [num_samples, patch_size, patch_size, bands]
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    height, width, num_bands = hyperspectral_data.shape
    
    # Default cloud parameters if not provided
    if cloud_params is None:
        cloud_params = []
        # Generate a variety of cloud parameters
        for _ in range(10):  # Increased from 5 to 10 for more variety
            params = generate_random_cloud_params()
            cloud_params.append(params)
    
    # Prepare arrays for patches
    clean_patches = np.zeros((num_samples, patch_size, patch_size, num_bands))
    cloudy_patches = np.zeros((num_samples, patch_size, patch_size, num_bands))
    
    for i in range(num_samples):
        # Randomly select location for patch
        y = np.random.randint(0, height - patch_size)
        x = np.random.randint(0, width - patch_size)
        
        # Extract clean patch
        clean_patch = hyperspectral_data[y:y+patch_size, x:x+patch_size, :]
        clean_patches[i] = clean_patch
        
        # Randomly select cloud parameters
        params = random.choice(cloud_params)
        
        # Generate cloud mask for this patch
        cloud_mask = generate_perlin_cloud_mask(
            (patch_size, patch_size),
            scale=params['scale'],
            octaves=params['octaves'],
            persistence=params['persistence'],
            lacunarity=params['lacunarity'],
            seed=seed+i if seed is not None else None,
            offset_x=params.get('offset_x', 0),
            offset_y=params.get('offset_y', 0)
        )
        
        # Apply cloud effects
        cloudy_patch = apply_cloud_effects(
            clean_patch,
            cloud_mask,
            attenuation_factor=params['attenuation_factor'],
            scattering_factor=params['scattering_factor'],
            cloud_brightness=params.get('cloud_brightness', 1.0),
            cloud_density=params.get('cloud_density', 1.0)
        )
        
        cloudy_patches[i] = cloudy_patch
    
    return clean_patches, cloudy_patches

# ========== PART 4: DATA PREPROCESSING ==========

def preprocess_dataset(data_path, gt_path=None, output_dir='/IBMSTORAGE/users/bair07/gen_ai/cloud/processed'):
    """
    Preprocess the Houston hyperspectral dataset
    
    Parameters:
    -----------
    data_path : str
        Path to the hyperspectral data .mat file
    gt_path : str, optional
        Path to the ground truth data .mat file
    output_dir : str
        Directory to save processed data
    
    Returns:
    --------
    data : numpy.ndarray
        Loaded and preprocessed hyperspectral data
    gt : numpy.ndarray or None
        Loaded ground truth data (if gt_path provided)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    data, metadata = load_houston_data(data_path)
    
    # Load ground truth if provided
    gt = None
    if gt_path:
        gt = load_ground_truth(gt_path)
    
    # Simple data preprocessing
    
    # 1. Normalize data to [0, 1] range
    data_min = np.min(data)
    data_max = np.max(data)
    data_normalized = (data - data_min) / (data_max - data_min)
    
    # 2. Save normalization parameters
    np.savez(os.path.join(output_dir, 'normalization_params.npz'),
             data_min=data_min, data_max=data_max)
    
    # 3. Save processed data
    np.save(os.path.join(output_dir, 'data_preprocessed.npy'), data_normalized)
    if gt is not None:
        np.save(os.path.join(output_dir, 'ground_truth.npy'), gt)
    
    return data_normalized, gt

def create_enhanced_cloudy_dataset(data, output_dir, num_variations=100, base_seed=42):
    """
    Create and save multiple cloudy versions of a hyperspectral dataset
    with enhanced randomness and variety
    
    Parameters:
    -----------
    data : numpy.ndarray
        Original hyperspectral data [height, width, bands]
    output_dir : str
        Directory to save the cloudy dataset
    num_variations : int
        Number of different cloud variations to generate
    base_seed : int
        Base random seed for reproducibility
    
    Returns:
    --------
    cloud_params_list : list of dict
        List of parameter dictionaries used for each cloud variation
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'cloudy_images'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'cloud_masks'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'visualizations'), exist_ok=True)
    
    # Save ground truth
    np.save(os.path.join(output_dir, 'ground_truth.npy'), data)
    
    # Generate RGB visualization of ground truth
    rgb_gt = visualize_rgb(data)
    plt.figure(figsize=(8, 8))
    plt.imshow(rgb_gt)
    plt.title('Ground Truth Image')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ground_truth_rgb.png'))
    plt.close()
    
    # Set random seed for reproducibility
    np.random.seed(base_seed)
    random.seed(base_seed)
    
    height, width, num_bands = data.shape
    cloud_params_list = []
    
    print(f"Generating {num_variations} cloudy image variations...")
    for i in range(num_variations):
        # Generate random parameters for this cloud variation
        params = generate_random_cloud_params()
        cloud_params_list.append(params)
        
        # Set specific seed for this variation
        current_seed = base_seed + i
        
        # Generate cloud mask
        cloud_mask = generate_perlin_cloud_mask(
            shape=(height, width),
            scale=params['scale'],
            octaves=params['octaves'],
            persistence=params['persistence'],
            lacunarity=params['lacunarity'],
            seed=current_seed,
            offset_x=params['offset_x'],
            offset_y=params['offset_y']
        )
        
        # Apply cloud effects
        cloudy_data = apply_cloud_effects(
            data,
            cloud_mask,
            attenuation_factor=params['attenuation_factor'],
            scattering_factor=params['scattering_factor'],
            cloud_brightness=params['cloud_brightness'],
            cloud_density=params['cloud_density']
        )
        
        # Save cloudy data
        np.save(os.path.join(output_dir, 'cloudy_images', f'cloudy_data_{i+1:03d}.npy'), cloudy_data)
        
        # Save cloud mask
        np.save(os.path.join(output_dir, 'cloud_masks', f'cloud_mask_{i+1:03d}.npy'), cloud_mask)
        
        # Create and save visualization
        plt.figure(figsize=(18, 6))
        
        # Original image
        plt.subplot(1, 3, 1)
        plt.imshow(rgb_gt)
        plt.title('Original Image')
        plt.axis('off')
        
        # Cloud mask
        plt.subplot(1, 3, 2)
        plt.imshow(cloud_mask, cmap='gray')
        plt.title('Cloud Mask')
        plt.axis('off')
        
        # Cloudy image
        plt.subplot(1, 3, 3)
        cloudy_rgb = visualize_rgb(cloudy_data)
        plt.imshow(cloudy_rgb)
        plt.title(f'Cloudy Image {i+1}')
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'visualizations', f'visualization_{i+1:03d}.png'))
        plt.close()
        
        # Progress indicator
        if (i+1) % 10 == 0 or i == 0 or i == num_variations-1:
            print(f"Generated {i+1}/{num_variations} variations")
    
    # Save parameters used
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(output_dir, f'cloud_parameters_{timestamp}.json'), 'w') as f:
        json.dump(cloud_params_list, f, indent=2)
    
    # Create a montage of selected variations for quick visual inspection
    num_samples = min(25, num_variations)
    sample_indices = sorted(random.sample(range(num_variations), num_samples))
    
    fig, axes = plt.subplots(5, 5, figsize=(20, 20))
    
    for i, idx in enumerate(sample_indices):
        row = i // 5
        col = i % 5
        
        # Load cloudy data
        cloudy_data = np.load(os.path.join(output_dir, 'cloudy_images', f'cloudy_data_{idx+1:03d}.npy'))
        cloudy_rgb = visualize_rgb(cloudy_data)
        
        axes[row, col].imshow(cloudy_rgb)
        axes[row, col].set_title(f'Cloud #{idx+1}')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'cloud_variations_montage.png'))
    plt.close()
    
    return cloud_params_list

def create_cloudy_dataset(data_path, output_dir='/IBMSTORAGE/users/bair07/gen_ai/cloud/processed/cloudy_dataset', 
                          num_variations=100, seed=42):
    """
    Create and save a cloudy version of the entire hyperspectral dataset with 100 variations
    
    Parameters:
    -----------
    data_path : str
        Path to the hyperspectral data .mat file or .npy file
    output_dir : str
        Directory to save the cloudy dataset
    num_variations : int
        Number of different cloud variations to generate (default increased to 100)
    seed : int
        Random seed for reproducibility
    
    Returns:
    --------
    data : numpy.ndarray
        Original hyperspectral data
    cloudy_data_list : list of numpy.ndarray
        List of cloudy versions of the dataset
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    if data_path.endswith('.mat'):
        data, _ = load_houston_data(data_path)
    else:
        data = np.load(data_path)
    
    # Normalize if needed
    if data.max() > 1.0:
        data = data / data.max()
    
    height, width, num_bands = data.shape
    cloudy_data_list = []
    
    # Make sure to save ground truth
    np.save(os.path.join(output_dir, 'ground_truth.npy'), data)
    
    # Generate RGB visualization of ground truth
    rgb_gt = visualize_rgb(data)
    plt.figure(figsize=(8, 8))
    plt.imshow(rgb_gt)
    plt.title('Ground Truth Image')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ground_truth_rgb.png'))
    plt.close()
    
    # Define cloud parameters with more randomness
    cloud_params = []
    np.random.seed(seed)
    random.seed(seed)
    
    print(f"Generating {num_variations} cloud variations...")
    
    for i in range(num_variations):
        # Generate random parameters for this cloud variation
        params = generate_random_cloud_params()
        cloud_params.append(params)
        
        # Set specific seed for this variation
        current_seed = seed + i
        
        # Generate cloud mask
        cloud_mask = generate_perlin_cloud_mask(
            shape=(height, width),
            scale=params['scale'],
            octaves=params['octaves'],
            persistence=params['persistence'],
            lacunarity=params['lacunarity'],
            seed=current_seed,
            offset_x=params['offset_x'],
            offset_y=params['offset_y']
        )
        
        # Apply cloud effects
        cloudy_data = apply_cloud_effects(
            data,
            cloud_mask,
            attenuation_factor=params['attenuation_factor'],
            scattering_factor=params['scattering_factor'],
            cloud_brightness=params['cloud_brightness'],
            cloud_density=params['cloud_density']
        )
        
        # Save this cloudy version
        np.save(os.path.join(output_dir, f'cloudy_data_variation_{i+1:03d}.npy'), cloudy_data)
        cloudy_data_list.append(cloudy_data)
        
        # Save the cloud mask
        np.save(os.path.join(output_dir, f'cloud_mask_variation_{i+1:03d}.npy'), cloud_mask)
        
        # Create and save visualizations
        plt.figure(figsize=(18, 6))
        
        # Original image
        plt.subplot(1, 3, 1)
        plt.imshow(rgb_gt)
        plt.title('Original Image')
        plt.axis('off')
        
        # Cloud mask
        plt.subplot(1, 3, 2)
        plt.imshow(cloud_mask, cmap='gray')
        plt.title('Cloud Mask')
        plt.axis('off')
        
        # Create and save visualizations (continued)
        plt.subplot(1, 3, 3)
        cloudy_rgb = visualize_rgb(cloudy_data)
        plt.imshow(cloudy_rgb)
        plt.title(f'Cloudy Image {i+1}')
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'visualization_variation_{i+1:03d}.png'))
        plt.close()
        
        # Progress indicator
        if (i+1) % 10 == 0 or i == 0 or i == num_variations-1:
            print(f"Generated {i+1}/{num_variations} variations")
    
    # Save parameters used
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(output_dir, f'cloud_parameters_{timestamp}.json'), 'w') as f:
        json.dump(cloud_params, f, indent=2)
    
    # Create a montage of selected variations for quick visual inspection
    num_samples = min(25, num_variations)
    sample_indices = sorted(random.sample(range(num_variations), num_samples))
    
    fig, axes = plt.subplots(5, 5, figsize=(20, 20))
    
    for i, idx in enumerate(sample_indices):
        row = i // 5
        col = i % 5
        
        # Load cloudy data
        cloudy_data = np.load(os.path.join(output_dir, f'cloudy_data_variation_{idx+1:03d}.npy'))
        cloudy_rgb = visualize_rgb(cloudy_data)
        
        axes[row, col].imshow(cloudy_rgb)
        axes[row, col].set_title(f'Cloud #{idx+1}')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'cloud_variations_montage.png'))
    plt.close()
    
    return data, cloudy_data_list

# ========== PART 5: MAIN EXECUTION FUNCTIONS ==========

def generate_training_patches(data_path, output_dir, num_samples=1000, patch_size=128, seed=42):
    """
    Generate training data patches from hyperspectral data
    
    Parameters:
    -----------
    data_path : str
        Path to the hyperspectral data (.mat or .npy)
    output_dir : str
        Directory to save the training patches
    num_samples : int
        Number of patch pairs to generate
    patch_size : int
        Size of patches to extract
    seed : int
        Random seed for reproducibility
    """
    # Load data
    if data_path.endswith('.mat'):
        data, _ = load_houston_data(data_path)
    else:
        data = np.load(data_path)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Create cloud training data
    clean_patches, cloudy_patches = create_cloud_training_data(
        data, num_samples=num_samples, patch_size=patch_size, seed=seed
    )
    
    # Save patches
    np.save(os.path.join(output_dir, 'clean_patches.npy'), clean_patches)
    np.save(os.path.join(output_dir, 'cloudy_patches.npy'), cloudy_patches)
    
    # Create and save visualizations of a few samples
    num_vis = min(5, num_samples)
    fig, axes = plt.subplots(num_vis, 2, figsize=(12, 3*num_vis))
    
    for i in range(num_vis):
        # Clean patch
        clean_rgb = visualize_rgb(clean_patches[i])
        axes[i, 0].imshow(clean_rgb)
        axes[i, 0].set_title(f'Clean Patch {i+1}')
        axes[i, 0].axis('off')
        
        # Cloudy patch
        cloudy_rgb = visualize_rgb(cloudy_patches[i])
        axes[i, 1].imshow(cloudy_rgb)
        axes[i, 1].set_title(f'Cloudy Patch {i+1}')
        axes[i, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'patch_examples.png'))
    plt.close()
    
    print(f"Generated {num_samples} training patches of size {patch_size}x{patch_size}")
    print(f"Clean patches shape: {clean_patches.shape}")
    print(f"Cloudy patches shape: {cloudy_patches.shape}")

def process_full_dataset(data_path, gt_path=None, output_dir='/IBMSTORAGE/users/bair07/gen_ai/cloud/processed'):
    """
    Process a full hyperspectral dataset and generate cloudy variations
    
    Parameters:
    -----------
    data_path : str
        Path to the hyperspectral data .mat file
    gt_path : str, optional
        Path to the ground truth data .mat file
    output_dir : str
        Directory to save processed data
    """
    # Create directory structure
    os.makedirs(output_dir, exist_ok=True)
    cloudy_dir = os.path.join(output_dir, 'cloudy_dataset')
    patches_dir = os.path.join(output_dir, 'training_patches')
    
    # 1. Preprocess the dataset
    print("Preprocessing dataset...")
    data, gt = preprocess_dataset(data_path, gt_path, output_dir)
    
    # 2. Create cloudy versions of the dataset
    print("Creating cloudy dataset variations...")
    create_enhanced_cloudy_dataset(data, cloudy_dir, num_variations=100)
    
    # 3. Generate training patches
    print("Generating training patches...")
    generate_training_patches(
        os.path.join(output_dir, 'data_preprocessed.npy'),
        patches_dir,
        num_samples=1000,
        patch_size=128
    )
    
    print("Processing complete!")

# ========== UTILITY FUNCTIONS FOR BATCH PROCESSING ==========

def batch_process_multiple_datasets(data_paths, gt_paths=None, output_base_dir='/IBMSTORAGE/users/bair07/gen_ai/cloud/processed'):
    """
    Process multiple hyperspectral datasets in batch
    
    Parameters:
    -----------
    data_paths : list of str
        Paths to the hyperspectral data .mat files
    gt_paths : list of str, optional
        Paths to the ground truth data .mat files
    output_base_dir : str
        Base directory to save processed data
    """
    if gt_paths is None:
        gt_paths = [None] * len(data_paths)
    
    for i, (data_path, gt_path) in enumerate(zip(data_paths, gt_paths)):
        # Create dataset-specific output directory
        dataset_name = os.path.splitext(os.path.basename(data_path))[0]
        output_dir = os.path.join(output_base_dir, dataset_name)
        
        print(f"\nProcessing dataset {i+1}/{len(data_paths)}: {dataset_name}")
        process_full_dataset(data_path, gt_path, output_dir)

def visualize_dataset_stats(data_dir, num_variations=10):
    """
    Visualize statistics of generated cloudy dataset
    
    Parameters:
    -----------
    data_dir : str
        Directory containing the cloudy dataset
    num_variations : int
        Number of variations to visualize
    """
    # Load ground truth
    gt_path = os.path.join(data_dir, 'ground_truth.npy')
    ground_truth = np.load(gt_path)
    
    # Load a subset of cloudy variations
    cloudy_variations = []
    for i in range(1, num_variations+1):
        cloudy_path = os.path.join(data_dir, f'cloudy_data_variation_{i:03d}.npy')
        cloudy_variations.append(np.load(cloudy_path))
    
    # Calculate statistics
    fig, axes = plt.subplots(3, 1, figsize=(12, 15))
    
    # 1. Mean intensity per band
    axes[0].plot(np.mean(ground_truth, axis=(0, 1)), 'k-', label='Ground Truth')
    for i, cloudy in enumerate(cloudy_variations):
        axes[0].plot(np.mean(cloudy, axis=(0, 1)), 'b-', alpha=0.3, label=f'Cloudy {i+1}' if i == 0 else '')
    
    axes[0].set_title('Mean Intensity per Band')
    axes[0].set_xlabel('Band Index')
    axes[0].set_ylabel('Mean Intensity')
    axes[0].legend()
    axes[0].grid(True)
    
    # 2. Standard deviation per band
    axes[1].plot(np.std(ground_truth, axis=(0, 1)), 'k-', label='Ground Truth')
    for i, cloudy in enumerate(cloudy_variations):
        axes[1].plot(np.std(cloudy, axis=(0, 1)), 'r-', alpha=0.3, label=f'Cloudy {i+1}' if i == 0 else '')
    
    axes[1].set_title('Standard Deviation per Band')
    axes[1].set_xlabel('Band Index')
    axes[1].set_ylabel('Std Deviation')
    axes[1].legend()
    axes[1].grid(True)
    
    # 3. Histograms of selected bands
    selected_bands = [0, ground_truth.shape[2]//2, ground_truth.shape[2]-1]  # First, middle, last band
    for i, band in enumerate(selected_bands):
        axes[2].hist(ground_truth[:,:,band].flatten(), bins=50, alpha=0.5, label=f'GT Band {band}')
        
        # Average of cloudy variations for this band
        cloudy_band_data = np.concatenate([cloudy[:,:,band].flatten() for cloudy in cloudy_variations])
        axes[2].hist(cloudy_band_data, bins=50, alpha=0.3, label=f'Cloudy Band {band}')
    
    axes[2].set_title('Intensity Histograms for Selected Bands')
    axes[2].set_xlabel('Intensity')
    axes[2].set_ylabel('Frequency')
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(data_dir, 'dataset_statistics.png'))
    plt.close()

# ========== HELPER FUNCTIONS FOR DATA EXPLORATION ==========

def visualize_all_bands(hyperspectral_data, output_dir=None, max_bands=None):
    """
    Visualize all bands of a hyperspectral dataset
    
    Parameters:
    -----------
    hyperspectral_data : numpy.ndarray
        Hyperspectral data cube [height, width, bands]
    output_dir : str, optional
        Directory to save visualizations
    max_bands : int, optional
        Maximum number of bands to visualize
    """
    num_bands = hyperspectral_data.shape[2]
    
    if max_bands is not None:
        num_bands = min(num_bands, max_bands)
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # Calculate grid dimensions
    grid_size = int(np.ceil(np.sqrt(num_bands)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(20, 20))
    
    for i in range(grid_size):
        for j in range(grid_size):
            band_idx = i * grid_size + j
            if band_idx < num_bands:
                band_data = hyperspectral_data[:, :, band_idx]
                axes[i, j].imshow(band_data, cmap='viridis')
                axes[i, j].set_title(f'Band {band_idx}')
                axes[i, j].axis('off')
            else:
                axes[i, j].axis('off')
    
    plt.tight_layout()
    
    if output_dir:
        plt.savefig(os.path.join(output_dir, 'all_bands_visualization.png'))
        plt.close()
    else:
        plt.show()

def compare_original_and_cloudy(original_data, cloudy_data, band_indices=None, output_path=None):
    """
    Compare original and cloudy versions of hyperspectral data
    
    Parameters:
    -----------
    original_data : numpy.ndarray
        Original hyperspectral data
    cloudy_data : numpy.ndarray
        Cloudy version of the data
    band_indices : list of int, optional
        Indices of bands to compare
    output_path : str, optional
        Path to save the comparison
    """
    if band_indices is None:
        # Select a few representative bands
        num_bands = original_data.shape[2]
        band_indices = [0, num_bands//4, num_bands//2, 3*num_bands//4, num_bands-1]
    
    num_bands = len(band_indices)
    fig, axes = plt.subplots(2, num_bands, figsize=(4*num_bands, 8))
    
    for i, band_idx in enumerate(band_indices):
        # Original data
        axes[0, i].imshow(original_data[:, :, band_idx], cmap='viridis')
        axes[0, i].set_title(f'Original Band {band_idx}')
        axes[0, i].axis('off')
        
        # Cloudy data
        axes[1, i].imshow(cloudy_data[:, :, band_idx], cmap='viridis')
        axes[1, i].set_title(f'Cloudy Band {band_idx}')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path)
        plt.close()
    else:
        plt.show()

# ========== MAIN EXECUTION ==========


    
if __name__ == "__main__":
    # Update with your provided paths
    data_path_2013 = "/IBMSTORAGE/users/bair07/gen_ai/Houston/Houston13.mat"
    gt_path_2013 = "/IBMSTORAGE/users/bair07/gen_ai/Houston/Houston13_7gt.mat"
    data_path_2018 = "/IBMSTORAGE/users/bair07/gen_ai/Houston/Houston18.mat"
    gt_path_2018 = "/IBMSTORAGE/users/bair07/gen_ai/Houston/Houston18_7gt.mat"
    
    # Define output directories
    output_dir_2013 = "/IBMSTORAGE/users/bair07/gen_ai/cloud/processed/Houston13"
    output_dir_2018 = "/IBMSTORAGE/users/bair07/gen_ai/cloud/processed/Houston18"
    
    # Process the 2013 dataset
    print("Processing Houston 2013 dataset...")
    process_full_dataset(data_path_2013, gt_path_2013, output_dir_2013)
    
    # Process the 2018 dataset (without ground truth)
    print("Processing Houston 2018 dataset...")
    process_full_dataset(data_path_2018, gt_path_2018, output_dir_2018)
    
    # Or generate just the cloudy dataset
    data, _ = load_houston_data(data_path_2013)
    create_enhanced_cloudy_dataset(data, os.path.join(output_dir, 'cloudy_dataset'), num_variations=100)
    # Or generate just the cloudy dataset
    data, _ = load_houston_data(data_path_2018)
    create_enhanced_cloudy_dataset(data, os.path.join(output_dir, 'cloudy_dataset'), num_variations=100)
    
    # Or generate just training patches
    generate_training_patches(data_path, os.path.join(output_dir, 'training_patches'), num_samples=1000)
    
    # To visualize statistics of a generated dataset
    visualize_dataset_stats(os.path.join(output_dir, 'cloudy_dataset'))