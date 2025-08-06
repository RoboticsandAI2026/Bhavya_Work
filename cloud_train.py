import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from datetime import datetime
import argparse
import json
import sys
from glob import glob

# Import from the model file
from cloud_model import AttentionGAN, extract_paths_from_code

# Import from the data preparation file
from cloud_data_preparation import (
    load_houston_data, 
    visualize_rgb, 
    visualize_false_color
)

# Set up logging
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("cloud_removal_training.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("CloudRemovalTraining")

def create_output_directories(base_dir):
    """
    Create all necessary output directories for training
    
    Parameters:
    -----------
    base_dir : str
        Base output directory
    
    Returns:
    --------
    dirs : dict
        Dictionary with all created directory paths
    """
    dirs = {
        'base': base_dir,
        'samples': os.path.join(base_dir, 'samples'),
        'checkpoints': os.path.join(base_dir, 'checkpoints'),
        'validation': os.path.join(base_dir, 'validation'),
        'metrics': os.path.join(base_dir, 'metrics'),
        'logs': os.path.join(base_dir, 'logs')
    }
    
    # Create all directories
    for name, path in dirs.items():
        os.makedirs(path, exist_ok=True)
        logger.info(f"Created directory: {path}")
    
    return dirs

def load_training_data(data_dir, normalize=True, split_ratio=0.9):
    """
    Load and preprocess training data from the specified directory
    
    Parameters:
    -----------
    data_dir : str
        Directory containing clean_patches.npy and cloudy_patches.npy
    normalize : bool
        Whether to normalize data to [-1, 1] for GAN training
    split_ratio : float
        Ratio of training to validation data
    
    Returns:
    --------
    data : dict
        Dictionary containing training and validation data arrays
    """
    # Find the clean and cloudy data files
    clean_path = os.path.join(data_dir, 'clean_patches.npy')
    cloudy_path = os.path.join(data_dir, 'cloudy_patches.npy')
    
    if not os.path.exists(clean_path) or not os.path.exists(cloudy_path):
        logger.error(f"Data files not found in {data_dir}")
        raise FileNotFoundError(f"Could not find training data in {data_dir}")
    
    # Load the data
    logger.info(f"Loading clean data from {clean_path}")
    clean_patches = np.load(clean_path)
    
    logger.info(f"Loading cloudy data from {cloudy_path}")
    cloudy_patches = np.load(cloudy_path)
    
    # Validate shapes
    if clean_patches.shape != cloudy_patches.shape:
        logger.error(f"Shape mismatch: clean {clean_patches.shape} vs cloudy {cloudy_patches.shape}")
        raise ValueError("Clean and cloudy patches must have the same shape")
    
    logger.info(f"Loaded {len(clean_patches)} patch pairs with shape {clean_patches.shape}")
    
    # Split into training and validation sets
    num_samples = len(clean_patches)
    num_train = int(num_samples * split_ratio)
    
    # Create random indices to ensure the same patches are used for train/val
    indices = np.random.permutation(num_samples)
    train_indices = indices[:num_train]
    val_indices = indices[num_train:]
    
    # Split the data
    train_clean = clean_patches[train_indices]
    train_cloudy = cloudy_patches[train_indices]
    val_clean = clean_patches[val_indices]
    val_cloudy = cloudy_patches[val_indices]
    
    logger.info(f"Split data: {len(train_clean)} training, {len(val_clean)} validation samples")
    
    # Normalize the data to [-1, 1] range if needed
    if normalize:
        # Check current range
        if np.max(train_clean) <= 1.0 and np.min(train_clean) >= 0.0:
            logger.info("Normalizing data from [0, 1] to [-1, 1] range")
            train_clean = (train_clean * 2) - 1
            train_cloudy = (train_cloudy * 2) - 1
            val_clean = (val_clean * 2) - 1
            val_cloudy = (val_cloudy * 2) - 1
        else:
            logger.warning(f"Data range is not [0, 1]: min={np.min(train_clean)}, max={np.max(train_clean)}")
    
    # Create data dictionary
    data = {
        'train_clean': train_clean,
        'train_cloudy': train_cloudy,
        'val_clean': val_clean,
        'val_cloudy': val_cloudy,
        'original_shape': clean_patches.shape[1:]
    }
    
    return data

def visualize_batch(model, validation_data, output_dir, epoch, rgb_bands=(29, 20, 12), num_samples=5):
    """
    Generate and save visualization of model outputs for a validation batch
    
    Parameters:
    -----------
    model : AttentionGAN
        The trained model
    validation_data : dict
        Dictionary containing validation data
    output_dir : str
        Directory to save visualizations
    epoch : int
        Current epoch number
    rgb_bands : tuple
        Indices for RGB visualization (R, G, B)
    num_samples : int
        Number of samples to visualize
    """
    # Select a random batch from validation data
    idx = np.random.choice(len(validation_data['val_cloudy']), min(num_samples, len(validation_data['val_cloudy'])), replace=False)
    
    cloudy_imgs = validation_data['val_cloudy'][idx]
    clean_imgs = validation_data['val_clean'][idx]
    
    # Generate predictions
    gen_imgs = model.generator.predict(cloudy_imgs)
    
    # Convert data back to [0, 1] range if in [-1, 1]
    if np.min(cloudy_imgs) < 0:
        cloudy_imgs = (cloudy_imgs + 1) / 2
        clean_imgs = (clean_imgs + 1) / 2
        gen_imgs = (gen_imgs + 1) / 2
    
    # Create a directory for this epoch
    epoch_dir = os.path.join(output_dir, f"epoch_{epoch:04d}")
    os.makedirs(epoch_dir, exist_ok=True)
    
    # Plot the results
    fig, axs = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
    
    for i in range(num_samples):
        # Adjust for single sample case
        if num_samples == 1:
            row_axs = axs
        else:
            row_axs = axs[i]
            
        # Display cloudy image
        if cloudy_imgs.shape[3] > 3:  # If hyperspectral, convert to RGB
            cloudy_rgb = np.stack([
                cloudy_imgs[i, :, :, rgb_bands[0]],
                cloudy_imgs[i, :, :, rgb_bands[1]],
                cloudy_imgs[i, :, :, rgb_bands[2]]
            ], axis=-1)
            row_axs[0].imshow(np.clip(cloudy_rgb, 0, 1))
        else:
            row_axs[0].imshow(np.clip(cloudy_imgs[i], 0, 1))
        row_axs[0].set_title("Cloudy Input")
        row_axs[0].axis('off')
        
        # Display generated image
        if gen_imgs.shape[3] > 3:
            gen_rgb = np.stack([
                gen_imgs[i, :, :, rgb_bands[0]],
                gen_imgs[i, :, :, rgb_bands[1]],
                gen_imgs[i, :, :, rgb_bands[2]]
            ], axis=-1)
            row_axs[1].imshow(np.clip(gen_rgb, 0, 1))
        else:
            row_axs[1].imshow(np.clip(gen_imgs[i], 0, 1))
        row_axs[1].set_title("Generated Clean")
        row_axs[1].axis('off')
        
        # Display ground truth image
        if clean_imgs.shape[3] > 3:
            clean_rgb = np.stack([
                clean_imgs[i, :, :, rgb_bands[0]],
                clean_imgs[i, :, :, rgb_bands[1]],
                clean_imgs[i, :, :, rgb_bands[2]]
            ], axis=-1)
            row_axs[2].imshow(np.clip(clean_rgb, 0, 1))
        else:
            row_axs[2].imshow(np.clip(clean_imgs[i], 0, 1))
        row_axs[2].set_title("Ground Truth")
        row_axs[2].axis('off')
        
        # Save individual images (RGB representations)
        if cloudy_imgs.shape[3] > 3:
            # Save source image
            plt.figure(figsize=(8, 8))
            plt.imshow(np.clip(cloudy_rgb, 0, 1))
            plt.title("Cloudy Input")
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(epoch_dir, f"sample_{i+1}_cloudy.png"))
            plt.close()
            
            # Save generated image
            plt.figure(figsize=(8, 8))
            plt.imshow(np.clip(gen_rgb, 0, 1))
            plt.title("Generated Clean")
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(epoch_dir, f"sample_{i+1}_generated.png"))
            plt.close()
            
            # Save ground truth image
            plt.figure(figsize=(8, 8))
            plt.imshow(np.clip(clean_rgb, 0, 1))
            plt.title("Ground Truth")
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(epoch_dir, f"sample_{i+1}_ground_truth.png"))
            plt.close()
            
            # Save false color visualization
            fc_cloudy = visualize_false_color(cloudy_imgs[i])
            fc_gen = visualize_false_color(gen_imgs[i])
            fc_clean = visualize_false_color(clean_imgs[i])
            
            plt.figure(figsize=(18, 6))
            plt.subplot(1, 3, 1)
            plt.imshow(fc_cloudy)
            plt.title("Cloudy Input (False Color)")
            plt.axis('off')
            
            plt.subplot(1, 3, 2)
            plt.imshow(fc_gen)
            plt.title("Generated Clean (False Color)")
            plt.axis('off')
            
            plt.subplot(1, 3, 3)
            plt.imshow(fc_clean)
            plt.title("Ground Truth (False Color)")
            plt.axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(epoch_dir, f"sample_{i+1}_false_color.png"))
            plt.close()
            
            # Save hyperspectral data for analysis
            np.save(os.path.join(epoch_dir, f"sample_{i+1}_cloudy.npy"), cloudy_imgs[i])
            np.save(os.path.join(epoch_dir, f"sample_{i+1}_generated.npy"), gen_imgs[i])
            np.save(os.path.join(epoch_dir, f"sample_{i+1}_ground_truth.npy"), clean_imgs[i])
    
    # Save combined comparison figure
    fig.tight_layout()
    fig.savefig(os.path.join(epoch_dir, "comparison_grid.png"))
    plt.close(fig)
    
    logger.info(f"Saved visualization images for epoch {epoch} to {epoch_dir}")
    
    # Return generated and ground truth data for metrics calculation
    return gen_imgs, clean_imgs

def calculate_metrics(generated, ground_truth):
    """
    Calculate evaluation metrics between generated and ground truth images
    
    Parameters:
    -----------
    generated : ndarray
        Generated clean images
    ground_truth : ndarray
        Ground truth clean images
    
    Returns:
    --------
    metrics : dict
        Dictionary of calculated metrics
    """
    # Ensure data is in the same range
    if np.min(generated) < 0 or np.min(ground_truth) < 0:
        generated = (generated + 1) / 2
        ground_truth = (ground_truth + 1) / 2
    
    # Mean Squared Error
    mse = np.mean((generated - ground_truth) ** 2)
    
    # Root Mean Squared Error
    rmse = np.sqrt(mse)
    
    # Peak Signal-to-Noise Ratio
    max_pixel = 1.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    
    # Structural Similarity Index (simplified version)
    # For a true SSIM, you would need to use skimage.metrics.structural_similarity
    # This is a simplified band-wise calculation
    ssim_values = []
    for band in range(generated.shape[3]):
        gen_band = generated[..., band]
        gt_band = ground_truth[..., band]
        
        # Calculate means
        mu_gen = np.mean(gen_band)
        mu_gt = np.mean(gt_band)
        
        # Calculate variances and covariance
        sigma_gen = np.var(gen_band)
        sigma_gt = np.var(gt_band)
        sigma_gen_gt = np.mean((gen_band - mu_gen) * (gt_band - mu_gt))
        
        # Constants for stability
        C1 = (0.01 * max_pixel) ** 2
        C2 = (0.03 * max_pixel) ** 2
        
        # Calculate SSIM
        ssim = ((2 * mu_gen * mu_gt + C1) * (2 * sigma_gen_gt + C2)) / \
               ((mu_gen ** 2 + mu_gt ** 2 + C1) * (sigma_gen ** 2 + sigma_gt ** 2 + C2))
        
        ssim_values.append(ssim)
    
    # Average SSIM across bands
    ssim = np.mean(ssim_values)
    
    # Spectral Angle Mapper (SAM)
    # Reshape to [n_pixels, n_bands]
    gen_flat = generated.reshape(-1, generated.shape[3])
    gt_flat = ground_truth.reshape(-1, ground_truth.shape[3])
    
    # Calculate dot products and norms
    dot_products = np.sum(gen_flat * gt_flat, axis=1)
    norm_gen = np.sqrt(np.sum(gen_flat ** 2, axis=1))
    norm_gt = np.sqrt(np.sum(gt_flat ** 2, axis=1))
    
    # Avoid division by zero
    mask = (norm_gen > 0) & (norm_gt > 0)
    if np.sum(mask) > 0:
        cos_angles = dot_products[mask] / (norm_gen[mask] * norm_gt[mask])
        # Clip to handle numerical errors
        cos_angles = np.clip(cos_angles, -1.0, 1.0)
        angles = np.arccos(cos_angles)
        sam = np.mean(angles)
    else:
        sam = float('nan')
    
    # Spectral Information Divergence (SID) - simplified version
    # For true SID, we need to treat spectra as probability distributions
    epsilon = 1e-10  # Small value to avoid log(0)
    
    # Normalize spectra to sum to 1 (probability distribution)
    gen_prob = gen_flat + epsilon
    gt_prob = gt_flat + epsilon
    
    gen_prob = gen_prob / np.sum(gen_prob, axis=1, keepdims=True)
    gt_prob = gt_prob / np.sum(gt_prob, axis=1, keepdims=True)
    
    # Calculate KL divergence in both directions
    d_gen_gt = np.sum(gen_prob * np.log(gen_prob / gt_prob), axis=1)
    d_gt_gen = np.sum(gt_prob * np.log(gt_prob / gen_prob), axis=1)
    
    # SID is the sum of both divergences
    sid = np.mean(d_gen_gt + d_gt_gen)
    
    # Collect all metrics
    metrics = {
        'mse': float(mse),
        'rmse': float(rmse),
        'psnr': float(psnr),
        'ssim': float(ssim),
        'sam': float(sam),
        'sid': float(sid)
    }
    
    return metrics

def log_metrics(metrics, output_dir, epoch):
    """
    Log and save metrics for the current epoch
    
    Parameters:
    -----------
    metrics : dict
        Dictionary of metrics to log
    output_dir : str
        Directory to save metrics
    epoch : int
        Current epoch number
    """
    # Create metrics file if it doesn't exist
    metrics_file = os.path.join(output_dir, 'training_metrics.csv')
    file_exists = os.path.exists(metrics_file)
    
    # Log metrics to console
    logger.info(f"Epoch {epoch} Metrics:")
    for name, value in metrics.items():
        logger.info(f"  {name}: {value:.6f}")
    
    # Save metrics to CSV
    with open(metrics_file, 'a') as f:
        if not file_exists:
            # Write header
            f.write('epoch,' + ','.join(metrics.keys()) + '\n')
        
        # Write values
        f.write(f"{epoch}," + ','.join(f"{metrics[m]:.6f}" for m in metrics.keys()) + '\n')
    
    # Save current metrics as JSON for easy access
    json_file = os.path.join(output_dir, f"metrics_epoch_{epoch:04d}.json")
    with open(json_file, 'w') as f:
        json.dump(metrics, f, indent=2)

def create_training_progress_plot(metrics_file, output_dir):
    """
    Create plots showing training progress over epochs
    
    Parameters:
    -----------
    metrics_file : str
        Path to CSV file with metrics
    output_dir : str
        Directory to save plots
    """
    # Read metrics from CSV
    epochs = []
    metrics_data = {}
    
    with open(metrics_file, 'r') as f:
        header = f.readline().strip().split(',')
        metric_names = header[1:]  # Skip 'epoch'
        
        for metric in metric_names:
            metrics_data[metric] = []
        
        for line in f:
            values = line.strip().split(',')
            epochs.append(int(values[0]))
            
            for i, metric in enumerate(metric_names):
                metrics_data[metric].append(float(values[i+1]))
    
    # Create plots for each metric
    for metric, values in metrics_data.items():
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, values, 'b-', marker='o')
        plt.title(f'{metric.upper()} over Training Epochs')
        plt.xlabel('Epoch')
        plt.ylabel(metric.upper())
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{metric}_progress.png"))
        plt.close()
    
    # Create combined plot of normalized metrics
    plt.figure(figsize=(12, 8))
    
    for metric, values in metrics_data.items():
        # Normalize values to [0, 1] for comparison
        min_val = min(values)
        max_val = max(values)
        if max_val > min_val:
            norm_values = [(v - min_val) / (max_val - min_val) for v in values]
        else:
            norm_values = [0.5 for _ in values]
        
        plt.plot(epochs, norm_values, marker='o', label=metric.upper())
    
    plt.title('Normalized Metrics over Training Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Normalized Value')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "combined_metrics_progress.png"))
    plt.close()


def train_cloud_removal_model(args):
    """
    Main function to train the cloud removal model
    
    Parameters:
    -----------
    args : argparse.Namespace
        Command line arguments
    """
    # Start timing
    start_time = datetime.now()
    logger.info(f"Starting training at {start_time}")
    
    # Extract paths from the code for consistent directory structure
    paths = extract_paths_from_code()
    logger.info("Extracted paths from code:")
    for k, v in paths.items():
        logger.info(f"  {k}: {v}")
    
    # Set up output directories
    if args.output_dir:
        base_output_dir = args.output_dir
    else:
        base_output_dir = os.path.join(paths['output_dir_2013'], 'model_training')
    
    output_dirs = create_output_directories(base_output_dir)
    
    # Load and preprocess training data
    if args.data_dir:
        data_dir = args.data_dir
    else:
        data_dir = os.path.join(paths['output_dir_2013'], 'training_patches')
    
    logger.info(f"Loading training data from {data_dir}")
    data = load_training_data(data_dir, normalize=True, split_ratio=args.split_ratio)
    
    # Print original shape for reference
    original_shape = data['original_shape']
    logger.info(f"Input data shape: {original_shape}")
    
    # Create the model
    model = AttentionGAN(
        input_shape=original_shape,
        lambda_l1=args.lambda_l1,
        lambda_perceptual=args.lambda_perceptual
    )
    
    # Log model summary
    model.print_model_summary()
    
    # Save model configuration
    config = {
        'input_shape': original_shape,
        'lambda_l1': args.lambda_l1,
        'lambda_perceptual': args.lambda_perceptual,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'data_dir': data_dir,
        'output_dir': base_output_dir,
        'split_ratio': args.split_ratio,
        'learning_rate': 0.0002,  # From the model code
        'beta1': 0.5,  # From the model code
    }
    
    with open(os.path.join(base_output_dir, 'training_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    # Initialize metrics tracking
    all_metrics = []
    best_psnr = -float('inf')
    best_epoch = 0
    
    # Training loop
    num_train_samples = len(data['train_clean'])
    batch_count = num_train_samples // args.batch_size
    total_batches = batch_count * args.epochs
    
    logger.info(f"Starting training with {num_train_samples} samples, {batch_count} batches per epoch")
    logger.info(f"Training for {args.epochs} epochs ({total_batches} total batches)")
    
    for epoch in range(args.epochs):
        epoch_start_time = datetime.now()
        logger.info(f"Epoch {epoch+1}/{args.epochs} started at {epoch_start_time}")
        
        # Shuffle training data for each epoch
        indices = np.random.permutation(num_train_samples)
        epoch_d_losses = []
        epoch_g_losses = []
        
        for batch_i in range(batch_count):
            # Get batch indices
            batch_start = batch_i * args.batch_size
            batch_end = min((batch_i + 1) * args.batch_size, num_train_samples)
            batch_indices = indices[batch_start:batch_end]
            actual_batch_size = len(batch_indices)
            
            if actual_batch_size != args.batch_size:
                continue  # Skip incomplete batches
            
            # Get batch data
            real_A = data['train_cloudy'][batch_indices]
            real_B = data['train_clean'][batch_indices]
            
            # Train on batch
            d_loss, g_loss = model.train_step(real_A, real_B, actual_batch_size)
            epoch_d_losses.append(d_loss[0])
            epoch_g_losses.append(g_loss[0])
            
            # Print progress every few batches
            if batch_i % args.log_interval == 0 or batch_i == batch_count - 1:
                logger.info(
                    f"[Epoch {epoch+1}/{args.epochs}] [Batch {batch_i+1}/{batch_count}] "
                    f"[D loss: {d_loss[0]:.4f}, acc: {100*d_loss[1]:.2f}%] "
                    f"[G loss: {g_loss[0]:.4f}, L1: {g_loss[1]:.4f}]"
                )
        
        # Average epoch losses
        avg_d_loss = np.mean(epoch_d_losses)
        avg_g_loss = np.mean(epoch_g_losses)
        logger.info(f"Epoch {epoch+1} average losses - D: {avg_d_loss:.4f}, G: {avg_g_loss:.4f}")
        
        # Save sample images and calculate metrics every eval_interval epochs
        if (epoch + 1) % args.eval_interval == 0 or epoch == 0 or epoch == args.epochs - 1:
            logger.info(f"Evaluating model at epoch {epoch+1}")
            
            # Generate and save sample images
            gen_imgs, clean_imgs = visualize_batch(
                model, 
                data, 
                output_dirs['validation'], 
                epoch + 1,
                num_samples=args.num_viz_samples
            )
            
            # Calculate metrics
            metrics = calculate_metrics(gen_imgs, clean_imgs)
            metrics['epoch'] = epoch + 1
            metrics['d_loss'] = avg_d_loss
            metrics['g_loss'] = avg_g_loss
            
            # Log and save metrics
            log_metrics(metrics, output_dirs['metrics'], epoch + 1)
            all_metrics.append(metrics)
            
            # Check if this is the best model so far
            if metrics['psnr'] > best_psnr:
                best_psnr = metrics['psnr']
                best_epoch = epoch + 1
                logger.info(f"New best model at epoch {best_epoch} with PSNR: {best_psnr:.4f}")
                
                # Save the best model
                # FIX 1: First explicitly save the models to the checkpoints directory
                generator_path = os.path.join(output_dirs['checkpoints'], f"generator_epoch_{epoch+1}.h5")
                discriminator_path = os.path.join(output_dirs['checkpoints'], f"discriminator_epoch_{epoch+1}.h5")
                model.generator.save(generator_path)
                model.discriminator.save(discriminator_path)
                logger.info(f"Saved best model checkpoints to {output_dirs['checkpoints']}")
                
                # Create a symlink or copy to 'best_model'
                best_gen_path = os.path.join(output_dirs['checkpoints'], f"generator_epoch_{epoch+1}.h5")
                best_disc_path = os.path.join(output_dirs['checkpoints'], f"discriminator_epoch_{epoch+1}.h5")
                
                best_gen_link = os.path.join(output_dirs['checkpoints'], "best_generator.h5")
                best_disc_link = os.path.join(output_dirs['checkpoints'], "best_discriminator.h5")
                
                # Remove existing links if any
                if os.path.exists(best_gen_link):
                    os.remove(best_gen_link)
                if os.path.exists(best_disc_link):
                    os.remove(best_disc_link)
                
                # FIX 2: Verify files exist before attempting to copy
                if os.path.exists(best_gen_path) and os.path.exists(best_disc_path):
                    # Create copies for best model
                    with open(best_gen_path, 'rb') as src, open(best_gen_link, 'wb') as dst:
                        dst.write(src.read())
                    with open(best_disc_path, 'rb') as src, open(best_disc_link, 'wb') as dst:
                        dst.write(src.read())
                    logger.info(f"Created best model links in {output_dirs['checkpoints']}")
                else:
                    logger.error(f"Model files not found at {best_gen_path} or {best_disc_path}")
        
        # Save model checkpoints at specified intervals
        if args.checkpoint_interval > 0 and (epoch + 1) % args.checkpoint_interval == 0:
            # FIX 3: Ensure models are saved to the correct directory
            generator_path = os.path.join(output_dirs['checkpoints'], f"generator_epoch_{epoch+1}.h5")
            discriminator_path = os.path.join(output_dirs['checkpoints'], f"discriminator_epoch_{epoch+1}.h5")
            model.generator.save(generator_path)
            model.discriminator.save(discriminator_path)
            logger.info(f"Saved checkpoint models at epoch {epoch+1}")
        
        # Calculate and log epoch time
        epoch_time = datetime.now() - epoch_start_time
        logger.info(f"Epoch {epoch+1} completed in {epoch_time}")
    
    # Create progress plots
    metrics_file = os.path.join(output_dirs['metrics'], 'training_metrics.csv')
    if os.path.exists(metrics_file):
        create_training_progress_plot(metrics_file, output_dirs['metrics'])
    
    # Save final model
    # FIX 4: Save final model explicitly to checkpoints directory
    final_generator_path = os.path.join(output_dirs['checkpoints'], f"generator_epoch_{args.epochs}.h5")
    final_discriminator_path = os.path.join(output_dirs['checkpoints'], f"discriminator_epoch_{args.epochs}.h5")
    model.generator.save(final_generator_path)
    model.discriminator.save(final_discriminator_path)
    logger.info(f"Saved final model at epoch {args.epochs}")
    
    # Calculate and print total training time
    training_time = datetime.now() - start_time
    logger.info(f"Training completed in {training_time}")
    logger.info(f"Best model was at epoch {best_epoch} with PSNR: {best_psnr:.4f}")
    
    # Return paths to the best model
    best_model_paths = {
        'generator': os.path.join(output_dirs['checkpoints'], f"generator_epoch_{best_epoch}.h5"),
        'discriminator': os.path.join(output_dirs['checkpoints'], f"discriminator_epoch_{best_epoch}.h5")
    }
    
    return best_model_paths

def test_model_on_dataset(model_paths, test_dir, output_dir):
    """
    Test a trained model on a full dataset and save the results
    
    Parameters:
    -----------
    model_paths : dict
        Paths to the generator and discriminator models
    test_dir : str
        Directory containing test data (cloudy images)
    output_dir : str
        Directory to save results
    """
    logger.info(f"Testing model on data from {test_dir}")
    logger.info(f"Generator: {model_paths['generator']}")
    logger.info(f"Discriminator: {model_paths['discriminator']}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load the trained model
    # First we need to determine the input shape from the test data
    test_files = glob(os.path.join(test_dir, 'cloudy_data_*.npy')) or \
                 glob(os.path.join(test_dir, 'cloudy_data_variation_*.npy'))
    
    if not test_files:
        logger.error(f"No test files found in {test_dir}")
        return
    
    # Load one sample to get the input shape
    test_sample = np.load(test_files[0])
    if test_sample.ndim == 3:  # Single image
        input_shape = test_sample.shape
    else:  # Batch of images
        input_shape = test_sample.shape[1:]
    
    logger.info(f"Input shape: {input_shape}")
    
    # Create the model
    model = AttentionGAN(input_shape=input_shape)
    # Load the trained weights
    model.load_models(model_paths['generator'], model_paths['discriminator'])
    
    # Process each test file
    for test_file in test_files:
        file_name = os.path.basename(test_file)
        logger.info(f"Processing {file_name}")
        
        # Load cloudy data
        cloudy_data = np.load(test_file)
        
        # Check if we need to add a batch dimension
        if cloudy_data.ndim == 3:
            cloudy_data = np.expand_dims(cloudy_data, axis=0)
        
        # Normalize to [-1, 1] if needed
        if np.max(cloudy_data) <= 1.0 and np.min(cloudy_data) >= 0.0:
            cloudy_data = (cloudy_data * 2) - 1
        
        # Generate clean data
        clean_data = model.predict(cloudy_data)
        
        # Convert back to [0, 1] if needed
        if np.min(cloudy_data) < 0:
            cloudy_data = (cloudy_data + 1) / 2
            clean_data = (clean_data + 1) / 2
        
        # Save generated data
        base_name = file_name.replace('cloudy_data', 'generated_clean')
        np.save(os.path.join(output_dir, base_name), clean_data)
        
        # Create and save RGB visualization
        for i in range(len(clean_data)):
            # Create a more specific name for multiple images
            if len(clean_data) > 1:
                img_name = base_name.replace('.npy', f'_{i+1}.png')
            else:
                img_name = base_name.replace('.npy', '.png')
            
            # Generate RGB visualization
            clean_rgb = visualize_rgb(clean_data[i])
            cloudy_rgb = visualize_rgb(cloudy_data[i])
            
            # Save comparison image
            plt.figure(figsize=(16, 8))
            
            plt.subplot(1, 2, 1)
            plt.imshow(np.clip(cloudy_rgb, 0, 1))
            plt.title('Cloudy Input')
            plt.axis('off')
            
            plt.subplot(1, 2, 2)
            plt.imshow(np.clip(clean_rgb, 0, 1))
            plt.title('Generated Clean')
            plt.axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, img_name))
            plt.close()
            
            # Save false color visualization
            fc_clean = visualize_false_color(clean_data[i])
            fc_cloudy = visualize_false_color(cloudy_data[i])
            
            fc_name = img_name.replace('.png', '_false_color.png')
            
            plt.figure(figsize=(16, 8))
            
            plt.subplot(1, 2, 1)
            plt.imshow(fc_cloudy)
            plt.title('Cloudy Input (False Color)')
            plt.axis('off')
            
            plt.subplot(1, 2, 2)
            plt.imshow(fc_clean)
            plt.title('Generated Clean (False Color)')
            plt.axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, fc_name))
            plt.close()
    
    logger.info(f"Testing completed. Results saved to {output_dir}")

def test_model_on_variation_dataset(model_paths, paths, output_dir):
    """
    Tests the trained model on all variations of the cloudy dataset
    
    Parameters:
    -----------
    model_paths : dict
        Paths to the generator and discriminator models
    paths : dict
        Dictionary of paths extracted from the code
    output_dir : str
        Directory to save results
    """
    # Define the directories for the 2013 and 2018 datasets
    datasets = [
        {
            'name': 'Houston2013',
            'dir': os.path.join(paths['output_dir_2013'], 'cloudy_dataset')
        },
        {
            'name': 'Houston2018',
            'dir': os.path.join(paths['output_dir_2018'], 'cloudy_dataset')
        }
    ]
    
    # Process each dataset
    for dataset in datasets:
        dataset_name = dataset['name']
        dataset_dir = dataset['dir']
        
        if not os.path.exists(dataset_dir):
            logger.warning(f"Dataset directory {dataset_dir} does not exist. Skipping.")
            continue
        
        logger.info(f"Testing model on {dataset_name} variation dataset")
        
        # Create dataset-specific output directory
        dataset_output_dir = os.path.join(output_dir, dataset_name)
        os.makedirs(dataset_output_dir, exist_ok=True)
        
        # Run test on this dataset
        test_model_on_dataset(model_paths, dataset_dir, dataset_output_dir)
        
        # Also try to load and process the ground truth for comparison if available
        gt_path = os.path.join(dataset_dir, 'ground_truth.npy')
        if os.path.exists(gt_path):
            logger.info(f"Found ground truth for {dataset_name}. Creating comparison visualizations.")
            
            # Load ground truth
            ground_truth = np.load(gt_path)
            
            # Find generated results
            generated_files = glob(os.path.join(dataset_output_dir, 'generated_clean_*.npy'))
            
            if generated_files:
                # Create a directory for comparisons
                comparison_dir = os.path.join(dataset_output_dir, 'ground_truth_comparisons')
                os.makedirs(comparison_dir, exist_ok=True)
                
                # For each generated result, create a comparison with ground truth
                for gen_file in generated_files:
                    file_name = os.path.basename(gen_file)
                    
                    # Load generated data
                    generated = np.load(gen_file)
                    
                    # Reshape if needed
                    if generated.ndim == 4 and generated.shape[0] == 1:
                        generated = generated[0]
                    
                    # Create RGB visualizations
                    gen_rgb = visualize_rgb(generated)
                    gt_rgb = visualize_rgb(ground_truth)
                    
                    # Get original cloudy file
                    cloudy_file = gen_file.replace('generated_clean', 'cloudy_data')
                    if os.path.exists(cloudy_file):
                        cloudy = np.load(cloudy_file)
                        if cloudy.ndim == 4 and cloudy.shape[0] == 1:
                            cloudy = cloudy[0]
                        cloudy_rgb = visualize_rgb(cloudy)
                    else:
                        # Try to find the original
                        cloudy_pattern = file_name.replace('generated_clean', 'cloudy_data')
                        original_file = os.path.join(dataset_dir, cloudy_pattern)
                        if os.path.exists(original_file):
                            cloudy = np.load(original_file)
                            if cloudy.ndim == 4 and cloudy.shape[0] == 1:
                                cloudy = cloudy[0]
                            cloudy_rgb = visualize_rgb(cloudy)
                        else:
                            cloudy_rgb = None
                    
                    # Create comparison visualization
                    plt.figure(figsize=(18, 6))
                    
                    if cloudy_rgb is not None:
                        plt.subplot(1, 3, 1)
                        plt.imshow(np.clip(cloudy_rgb, 0, 1))
                        plt.title('Cloudy Input')
                        plt.axis('off')
                        
                        plt.subplot(1, 3, 2)
                        plt.imshow(np.clip(gen_rgb, 0, 1))
                        plt.title('Generated Clean')
                        plt.axis('off')
                        
                        plt.subplot(1, 3, 3)
                        plt.imshow(np.clip(gt_rgb, 0, 1))
                        plt.title('Ground Truth')
                        plt.axis('off')
                    else:
                        plt.subplot(1, 2, 1)
                        plt.imshow(np.clip(gen_rgb, 0, 1))
                        plt.title('Generated Clean')
                        plt.axis('off')
                        
                        plt.subplot(1, 2, 2)
                        plt.imshow(np.clip(gt_rgb, 0, 1))
                        plt.title('Ground Truth')
                        plt.axis('off')
                    
                    plt.tight_layout()
                    comparison_name = file_name.replace('.npy', '_comparison.png')
                    plt.savefig(os.path.join(comparison_dir, comparison_name))
                    plt.close()
                    
                    # Calculate and save metrics if we have both generated and ground truth
                    if generated.shape == ground_truth.shape:
                        # Reshape for metrics calculation
                        gen_metrics = np.expand_dims(generated, axis=0)
                        gt_metrics = np.expand_dims(ground_truth, axis=0)
                        
                        metrics = calculate_metrics(gen_metrics, gt_metrics)
                        
                        # Save metrics
                        metrics_name = file_name.replace('.npy', '_metrics.json')
                        with open(os.path.join(comparison_dir, metrics_name), 'w') as f:
                            json.dump(metrics, f, indent=2)
                    
                    logger.info(f"Created comparison for {file_name}")

def main():
    """Main function to run the training and testing process"""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train cloud removal model')
    
    # Data and output directories
    parser.add_argument('--data_dir', type=str, help='Directory containing training data')
    parser.add_argument('--output_dir', type=str, help='Directory to save output')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=4, help='Training batch size')
    parser.add_argument('--epochs', type=int, default=150, help='Number of epochs to train')
    parser.add_argument('--lambda_l1', type=float, default=150, help='Weight for L1 loss')
    parser.add_argument('--lambda_perceptual', type=float, default=10, help='Weight for perceptual loss')
    parser.add_argument('--split_ratio', type=float, default=0.9, help='Train/validation split ratio')
    
    # Logging and evaluation parameters
    parser.add_argument('--log_interval', type=int, default=10, help='How often to log batch progress')
    parser.add_argument('--eval_interval', type=int, default=5, help='How often to evaluate the model')
    parser.add_argument('--checkpoint_interval', type=int, default=10, help='How often to save model checkpoints')
    parser.add_argument('--num_viz_samples', type=int, default=3, help='Number of samples to visualize during evaluation')
    
    # Testing parameters
    parser.add_argument('--test_mode', action='store_true', help='Run in test mode using a trained model')
    parser.add_argument('--test_dir', type=str, help='Directory containing test data')
    parser.add_argument('--model_path_generator', type=str, help='Path to trained generator model')
    parser.add_argument('--model_path_discriminator', type=str, help='Path to trained discriminator model')
    
    args = parser.parse_args()
    
    # Run the appropriate mode
    if args.test_mode:
        # Test mode - load an existing model and test it
        if not args.model_path_generator or not args.model_path_discriminator:
            logger.error("In test mode, both --model_path_generator and --model_path_discriminator must be provided")
            return
        
        # Extract paths for consistent directory structure
        paths = extract_paths_from_code()
        
        # Set up test directory
        if args.test_dir:
            test_dir = args.test_dir
        else:
            # Default to the cloudy dataset directory
            test_dir = os.path.join(paths['output_dir_2013'], 'cloudy_dataset')
        
        # Set up output directory
        if args.output_dir:
            output_dir = args.output_dir
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = os.path.join(paths['output_dir_2013'], f'model_testing_{timestamp}')
        
        # Set up model paths
        model_paths = {
            'generator': args.model_path_generator,
            'discriminator': args.model_path_discriminator
        }
        
        # Run test on all variations
        test_model_on_variation_dataset(model_paths, paths, output_dir)
        
    else:
        # Training mode
        best_model_paths = train_cloud_removal_model(args)
        
        # Test the best model on the full dataset
        if best_model_paths:
            # Extract paths for consistent directory structure
            paths = extract_paths_from_code()
            
            # Create test output directory
            test_output_dir = os.path.join(args.output_dir if args.output_dir else 
                                           os.path.join(paths['output_dir_2013'], 'model_training'), 
                                           'test_results')
            
            # Run test on all variations
            test_model_on_variation_dataset(best_model_paths, paths, test_output_dir)

if __name__ == "__main__":
    # Set memory growth to avoid OOM errors
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        for device in physical_devices:
            tf.config.experimental.set_memory_growth(device, True)
        logger.info(f"Found {len(physical_devices)} GPU(s). Memory growth enabled.")
    else:
        logger.info("No GPU found. Using CPU.")
    
    # Run the main function
    main()