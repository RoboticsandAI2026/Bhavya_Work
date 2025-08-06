import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import h5py
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import time
from datetime import datetime

def load_and_extract_data(file_path, key_name):
    """
    Load a .mat file and extract the specified key's data.
    
    Args:
        file_path: Path to the .mat file
        key_name: Key in the .mat file to extract
        
    Returns:
        Numpy array of the extracted data
    """
    try:
        # Try standard scipy.io.loadmat for MATLAB 5.0 format
        data = loadmat(file_path)
        print(f"Loaded {file_path} using scipy.io.loadmat")
        if key_name in data:
            return data[key_name]
        else:
            print(f"Key '{key_name}' not found in {file_path}")
            return None
    except NotImplementedError:
        # Try h5py for MATLAB 7.3+ format
        try:
            f = h5py.File(file_path, 'r')
            print(f"Loaded {file_path} using h5py")
            if key_name in f:
                # h5py returns data transposed compared to MATLAB
                return np.array(f[key_name]).transpose()
            else:
                print(f"Key '{key_name}' not found in {file_path}")
                return None
        except Exception as e:
            print(f"Error loading {file_path} with h5py: {e}")
            return None
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None

def preprocess_hyperspectral_data(data, method='standard'):
    """
    Preprocess hyperspectral data using various normalization methods.
    
    Args:
        data: Hyperspectral data array
        method: Preprocessing method ('standard', 'minmax', 'robust')
        
    Returns:
        Preprocessed data
    """
    original_shape = data.shape
    print(f"Original data shape: {original_shape}")
    
    # Ensure data is in the format (bands, height, width)
    if len(original_shape) == 3:
        if original_shape[0] < original_shape[1] and original_shape[0] < original_shape[2]:
            # Already in (bands, height, width)
            bands, height, width = original_shape
            data_reshaped = data.reshape(bands, height * width).T
        else:
            # Convert from (height, width, bands) to (bands, height, width)
            height, width, bands = original_shape
            data = np.moveaxis(data, -1, 0)
            data_reshaped = data.reshape(bands, height * width).T
    else:
        print(f"Unexpected data shape: {original_shape}")
        return data
    
    # Apply preprocessing
    if method == 'standard':
        # Standardization (zero mean, unit variance)
        scaler = StandardScaler()
        preprocessed = scaler.fit_transform(data_reshaped)
    elif method == 'minmax':
        # Min-max normalization to [0, 1]
        scaler = MinMaxScaler()
        preprocessed = scaler.fit_transform(data_reshaped)
    elif method == 'robust':
        # Robust preprocessing - remove outliers then standardize
        q1 = np.percentile(data_reshaped, 1, axis=0)
        q3 = np.percentile(data_reshaped, 99, axis=0)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        # Clip values to remove outliers
        clipped = np.clip(data_reshaped, lower_bound, upper_bound)
        
        # Standardize
        scaler = StandardScaler()
        preprocessed = scaler.fit_transform(clipped)
    else:
        print(f"Unknown preprocessing method: {method}")
        return data
    
    # Reshape back to original dimensions
    if len(original_shape) == 3:
        if original_shape[0] < original_shape[1] and original_shape[0] < original_shape[2]:
            # Reshape to (bands, height, width)
            preprocessed = preprocessed.T.reshape(bands, height, width)
        else:
            # Reshape to (height, width, bands)
            preprocessed = preprocessed.T.reshape(bands, height, width)
            preprocessed = np.moveaxis(preprocessed, 0, -1)
    
    return preprocessed

def select_optimal_bands(data, num_bands=15, method='variance'):
    """
    Select the most informative bands based on various criteria.
    
    Args:
        data: Hyperspectral data with shape (bands, height, width) or (height, width, bands)
        num_bands: Number of bands to select
        method: Selection method ('variance', 'correlation')
        
    Returns:
        Selected bands data and indices of selected bands
    """
    original_shape = data.shape
    
    # Convert to shape (bands, pixels) for analysis
    if len(original_shape) == 3:
        if original_shape[0] < original_shape[1] and original_shape[0] < original_shape[2]:
            # Already in (bands, height, width)
            bands, height, width = original_shape
            data_reshaped = data.reshape(bands, height * width)
        else:
            # Convert from (height, width, bands) to (bands, pixels)
            height, width, bands = original_shape
            data = np.moveaxis(data, -1, 0)
            data_reshaped = data.reshape(bands, height * width)
    else:
        print(f"Unexpected data shape: {original_shape}")
        return data, np.arange(min(num_bands, original_shape[-1]))
    
    if method == 'variance':
        # Select bands with highest variance
        band_variances = np.var(data_reshaped, axis=1)
        selected_indices = np.argsort(band_variances)[-num_bands:]
    elif method == 'correlation':
        # Select bands with low correlation to each other
        corr_matrix = np.corrcoef(data_reshaped)
        
        # Start with the band with highest variance
        band_variances = np.var(data_reshaped, axis=1)
        selected_indices = [np.argmax(band_variances)]
        
        # Iteratively select bands with minimal correlation to already selected bands
        remaining_indices = list(range(bands))
        remaining_indices.remove(selected_indices[0])
        
        while len(selected_indices) < num_bands and remaining_indices:
            min_corr = float('inf')
            next_band = None
            
            for idx in remaining_indices:
                # Calculate the maximum correlation with the already selected bands
                max_corr_with_selected = max([abs(corr_matrix[idx, sel]) for sel in selected_indices])
                
                if max_corr_with_selected < min_corr:
                    min_corr = max_corr_with_selected
                    next_band = idx
            
            if next_band is not None:
                selected_indices.append(next_band)
                remaining_indices.remove(next_band)
            else:
                break
    else:
        print(f"Unknown band selection method: {method}")
        selected_indices = list(range(min(num_bands, bands)))
    
    # Sort indices
    selected_indices = sorted(selected_indices)
    
    # Extract selected bands
    selected_data = data_reshaped[selected_indices]
    
    # Reshape back to spatial format
    if len(original_shape) == 3:
        if original_shape[0] < original_shape[1] and original_shape[0] < original_shape[2]:
            # Reshape to (bands, height, width)
            selected_data = selected_data.reshape(len(selected_indices), height, width)
        else:
            # Reshape to (height, width, bands)
            selected_data = selected_data.reshape(len(selected_indices), height, width)
            selected_data = np.moveaxis(selected_data, 0, -1)
    
    return selected_data, np.array(selected_indices)

def create_urban_expansion_dataset(data_2013, data_2018, gt_2013, gt_2018, urban_class=6, patch_size=7):
    """
    Create a dataset for urban expansion detection, balanced between expansion and no-change areas.
    
    Args:
        data_2013: Hyperspectral data from 2013
        data_2018: Hyperspectral data from 2018
        gt_2013: Ground truth from 2013
        gt_2018: Ground truth from 2018
        urban_class: Class ID for urban areas in the ground truth
        patch_size: Size of patches to extract (e.g., 7x7)
        
    Returns:
        X: Features (patches)
        y: Labels (1 for urban expansion, 0 for no change)
    """
    # Ensure data is in the format (bands, height, width)
    if len(data_2013.shape) == 3 and data_2013.shape[-1] < data_2013.shape[0] and data_2013.shape[-1] < data_2013.shape[1]:
        # Convert from (height, width, bands) to (bands, height, width)
        data_2013 = np.moveaxis(data_2013, -1, 0)
        data_2018 = np.moveaxis(data_2018, -1, 0)
    
    # Get dimensions
    if len(data_2013.shape) == 3:
        bands_2013, height, width = data_2013.shape
        bands_2018 = data_2018.shape[0]
    else:
        print("Unexpected data shape")
        return None, None
    
    # Create urban masks
    urban_mask_2013 = (gt_2013 == urban_class).astype(np.int32)
    urban_mask_2018 = (gt_2018 == urban_class).astype(np.int32)
    
    # Create change mask (1 for urban expansion)
    expansion_mask = np.logical_and(urban_mask_2018 == 1, urban_mask_2013 == 0).astype(np.int32)
    
    # Create no-change mask
    no_change_mask = np.zeros_like(expansion_mask)
    
    # Areas that were non-urban in 2013 and remained non-urban in 2018
    non_urban_no_change = np.logical_and(urban_mask_2013 == 0, urban_mask_2018 == 0).astype(np.int32)
    
    # Areas that were urban in 2013 and remained urban in 2018
    urban_no_change = np.logical_and(urban_mask_2013 == 1, urban_mask_2018 == 1).astype(np.int32)
    
    # Combine to get all no-change areas
    no_change_mask = np.logical_or(non_urban_no_change, urban_no_change).astype(np.int32)
    
    # Count pixels in each category
    expansion_pixels = np.sum(expansion_mask)
    no_change_pixels = np.sum(no_change_mask)
    
    print(f"Urban expansion pixels: {expansion_pixels}")
    print(f"No change pixels: {no_change_pixels}")
    
    # Get coordinates of expansion pixels
    expansion_coords = np.where(expansion_mask == 1)
    no_change_coords = np.where(no_change_mask == 1)
    
    # Balance dataset by taking all expansion pixels and an equal number of no-change
    num_expansion = len(expansion_coords[0])
    np.random.seed(42)  # For reproducibility
    no_change_indices = np.random.choice(len(no_change_coords[0]), min(num_expansion, len(no_change_coords[0])), replace=False)
    
    # Initialize arrays for patches
    half_patch = patch_size // 2
    total_samples = num_expansion + len(no_change_indices)
    
    # Combined bands from both years
    total_bands = bands_2013 + bands_2018
    
    # Initialize arrays for patches and labels
    X = np.zeros((total_samples, patch_size, patch_size, total_bands), dtype=np.float32)
    y = np.zeros(total_samples, dtype=np.int32)
    
    # Extract expansion patches
    sample_idx = 0
    
    # Process expansion pixels
    for i in range(num_expansion):
        r, c = expansion_coords[0][i], expansion_coords[1][i]
        
        # Skip if too close to the border
        if r < half_patch or r >= height - half_patch or c < half_patch or c >= width - half_patch:
            continue
        
        # Extract patches
        patch_2013 = np.zeros((patch_size, patch_size, bands_2013), dtype=np.float32)
        patch_2018 = np.zeros((patch_size, patch_size, bands_2018), dtype=np.float32)
        
        # Extract and format patch
        for b in range(bands_2013):
            patch_2013[:, :, b] = data_2013[b, r-half_patch:r+half_patch+1, c-half_patch:c+half_patch+1]
        
        for b in range(bands_2018):
            patch_2018[:, :, b] = data_2018[b, r-half_patch:r+half_patch+1, c-half_patch:c+half_patch+1]
        
        # Combine patches from both years
        X[sample_idx, :, :, :bands_2013] = patch_2013
        X[sample_idx, :, :, bands_2013:] = patch_2018
        
        # Label as urban expansion
        y[sample_idx] = 1
        sample_idx += 1
    
    # Process no-change pixels
    for i in range(len(no_change_indices)):
        idx = no_change_indices[i]
        r, c = no_change_coords[0][idx], no_change_coords[1][idx]
        
        # Skip if too close to the border
        if r < half_patch or r >= height - half_patch or c < half_patch or c >= width - half_patch:
            continue
        
        # Extract patches
        patch_2013 = np.zeros((patch_size, patch_size, bands_2013), dtype=np.float32)
        patch_2018 = np.zeros((patch_size, patch_size, bands_2018), dtype=np.float32)
        
        # Extract and format patch
        for b in range(bands_2013):
            patch_2013[:, :, b] = data_2013[b, r-half_patch:r+half_patch+1, c-half_patch:c+half_patch+1]
        
        for b in range(bands_2018):
            patch_2018[:, :, b] = data_2018[b, r-half_patch:r+half_patch+1, c-half_patch:c+half_patch+1]
        
        # Combine patches from both years
        X[sample_idx, :, :, :bands_2013] = patch_2013
        X[sample_idx, :, :, bands_2013:] = patch_2018
        
        # Label as no-change
        y[sample_idx] = 0
        sample_idx += 1
    
    # Trim to actual number of samples
    X = X[:sample_idx]
    y = y[:sample_idx]
    
    print(f"Created dataset with {sample_idx} samples")
    print(f"  - Urban expansion: {np.sum(y == 1)}")
    print(f"  - No change: {np.sum(y == 0)}")
    
    return X, y

def process_houston_data(data_dir, output_dir, urban_class=6, patch_size=7):
    """
    Process Houston hyperspectral data for urban expansion detection.
    
    Args:
        data_dir: Directory containing input .mat files
        output_dir: Directory to save processed data
        urban_class: Class ID for urban areas
        patch_size: Size of patches to extract
        
    Returns:
        Dictionary of processed data information
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"Starting processing at: {timestamp}")
    print(f"Processing Houston data from {data_dir}")
    print(f"Output will be saved to {output_dir}")
    
    # Define file paths
    houston13_path = os.path.join(data_dir, 'Houston13.mat')
    houston13_gt_path = os.path.join(data_dir, 'Houston13_7gt.mat')
    houston18_path = os.path.join(data_dir, 'Houston18.mat')
    houston18_gt_path = os.path.join(data_dir, 'Houston18_7gt.mat')
    
    # Load and extract data
    print("\nLoading hyperspectral data and ground truth...")
    data_2013 = load_and_extract_data(houston13_path, 'ori_data')
    gt_2013 = load_and_extract_data(houston13_gt_path, 'map')
    data_2018 = load_and_extract_data(houston18_path, 'ori_data')
    gt_2018 = load_and_extract_data(houston18_gt_path, 'map')
    
    # Check data shapes
    print("\nData shapes:")
    print(f"2013 Data: {data_2013.shape}")
    print(f"2013 Ground Truth: {gt_2013.shape}")
    print(f"2018 Data: {data_2018.shape}")
    print(f"2018 Ground Truth: {gt_2018.shape}")
    
    # Analyze ground truth classes
    print("\nAnalyzing ground truth classes...")
    classes_2013 = np.unique(gt_2013)
    classes_2018 = np.unique(gt_2018)
    print(f"Classes in 2013: {classes_2013}")
    print(f"Classes in 2018: {classes_2018}")
    
    # Count pixels per class
    print("\nClass distribution in 2013:")
    for cls in classes_2013:
        count = np.sum(gt_2013 == cls)
        percentage = count / gt_2013.size * 100
        print(f"  Class {int(cls)}: {count} pixels ({percentage:.2f}%)")
    
    print("\nClass distribution in 2018:")
    for cls in classes_2018:
        count = np.sum(gt_2018 == cls)
        percentage = count / gt_2018.size * 100
        print(f"  Class {int(cls)}: {count} pixels ({percentage:.2f}%)")
    
    # Check for class 6 (urban) in both years
    if urban_class not in classes_2013 or urban_class not in classes_2018:
        print(f"\nWARNING: Class {urban_class} (urban) not found in one or both years!")
        print("Please specify the correct urban class ID.")
        return None
    
    # Preprocess hyperspectral data
    print("\nPreprocessing hyperspectral data...")
    data_2013_processed = preprocess_hyperspectral_data(data_2013, method='robust')
    data_2018_processed = preprocess_hyperspectral_data(data_2018, method='robust')
    
    # Select optimal bands
    print("\nSelecting optimal bands...")
    data_2013_selected, bands_2013 = select_optimal_bands(data_2013_processed, num_bands=15, method='correlation')
    data_2018_selected, bands_2018 = select_optimal_bands(data_2018_processed, num_bands=15, method='correlation')
    
    print(f"Selected bands from 2013: {bands_2013}")
    print(f"Selected bands from 2018: {bands_2018}")
    
    # Create dataset for urban expansion detection
    print("\nCreating urban expansion dataset...")
    X, y = create_urban_expansion_dataset(
        data_2013_selected, data_2018_selected, gt_2013, gt_2018, urban_class, patch_size
    )
    
    # Split into training and testing sets
    print("\nSplitting into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape} with {np.sum(y_train == 1)} urban expansion samples")
    print(f"Testing set: {X_test.shape} with {np.sum(y_test == 1)} urban expansion samples")
    
    # Normalize the patch data
    print("\nNormalizing patch data...")
    
    # Normalize each patch individually
    for i in range(X_train.shape[0]):
        mean = np.mean(X_train[i])
        std = np.std(X_train[i])
        if std > 0:
            X_train[i] = (X_train[i] - mean) / std
    
    for i in range(X_test.shape[0]):
        mean = np.mean(X_test[i])
        std = np.std(X_test[i])
        if std > 0:
            X_test[i] = (X_test[i] - mean) / std
    
    # Save processed data
    print("\nSaving processed data...")
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(output_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(output_dir, 'y_test.npy'), y_test)
    np.save(os.path.join(output_dir, 'bands_2013.npy'), bands_2013)
    np.save(os.path.join(output_dir, 'bands_2018.npy'), bands_2018)
    
    # Save metadata
    with open(os.path.join(output_dir, 'metadata.txt'), 'w') as f:
        f.write(f"Processing timestamp: {timestamp}\n\n")
        f.write(f"Original data shapes:\n")
        f.write(f"2013 Data: {data_2013.shape}\n")
        f.write(f"2013 Ground Truth: {gt_2013.shape}\n")
        f.write(f"2018 Data: {data_2018.shape}\n")
        f.write(f"2018 Ground Truth: {gt_2018.shape}\n\n")
        
        f.write(f"Selected bands from 2013: {bands_2013.tolist()}\n")
        f.write(f"Selected bands from 2018: {bands_2018.tolist()}\n\n")
        
        f.write(f"Dataset information:\n")
        f.write(f"Patch size: {patch_size}x{patch_size}\n")
        f.write(f"Total samples: {len(y)}\n")
        f.write(f"Urban expansion samples: {np.sum(y == 1)}\n")
        f.write(f"No change samples: {np.sum(y == 0)}\n\n")
        
        f.write(f"Training set: {X_train.shape} with {np.sum(y_train == 1)} urban expansion samples\n")
        f.write(f"Testing set: {X_test.shape} with {np.sum(y_test == 1)} urban expansion samples\n")
    
    processing_time = time.time() - start_time
    print(f"\nProcessing completed in {processing_time:.2f} seconds")
    print(f"Processed data saved to {output_dir}")
    
    # Return processed data information
    return {
        'X_train_shape': X_train.shape,
        'X_test_shape': X_test.shape,
        'y_train_shape': y_train.shape,
        'y_test_shape': y_test.shape,
        'bands_2013': bands_2013,
        'bands_2018': bands_2018,
        'urban_expansion_samples_train': np.sum(y_train == 1),
        'urban_expansion_samples_test': np.sum(y_test == 1),
        'no_change_samples_train': np.sum(y_train == 0),
        'no_change_samples_test': np.sum(y_test == 0),
        'processing_time': processing_time
    }

if __name__ == "__main__":
    # Set input and output directories
    data_dir = "/IBMSTORAGE/users/bair07/gen_ai/Houston"
    output_dir = "/IBMSTORAGE/users/bair07/gen_ai/Houston/processed"
    
    # Process data with urban class 6 (adjust if needed based on your data)
    info = process_houston_data(data_dir, output_dir, urban_class=6, patch_size=7)
    
    print("\nProcessing complete!")