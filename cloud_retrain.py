#!/usr/bin/env python3
"""
Updated restart cloud removal model training script with improvements
to address discriminator loss issues.
"""

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from datetime import datetime
import argparse
import json
import sys
from glob import glob
import shutil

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
        logging.FileHandler("cloud_removal_restart_training.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("CloudRemovalRestartTraining")

# One-sided label smoothing
def smooth_positive_labels(y, smoothing=0.1):
    return y * (1.0 - smoothing) + 0.5 * smoothing

# Gradient penalty for discriminator
def gradient_penalty(discriminator, real_A, real_B, fake_B, batch_size, lambda_gp=10.0):
    """
    Calculates the gradient penalty for improved WGAN-GP style training
    
    Parameters:
    -----------
    discriminator : Model
        The discriminator model
    real_A : tensor
        Batch of input images
    real_B : tensor
        Batch of real target images
    fake_B : tensor
        Batch of generated target images
    batch_size : int
        Size of the batch
    lambda_gp : float
        Gradient penalty weight
        
    Returns:
    --------
    gp : tensor
        Gradient penalty value
    """
    # Ensure inputs are TensorFlow tensors
    real_A = tf.convert_to_tensor(real_A, dtype=tf.float32)
    real_B = tf.convert_to_tensor(real_B, dtype=tf.float32) 
    fake_B = tf.convert_to_tensor(fake_B, dtype=tf.float32)
    
    # Random weight for interpolation
    epsilon = tf.random.uniform([batch_size, 1, 1, 1], 0.0, 1.0)
    
    # Interpolate between real and fake
    interpolated_B = epsilon * real_B + (1 - epsilon) * fake_B
    
    with tf.GradientTape() as gp_tape:
        gp_tape.watch(interpolated_B)
        # Get the discriminator output for interpolated images
        disc_interpolates = discriminator([real_A, interpolated_B])
    
    # Calculate gradients with respect to the interpolated images
    grads = gp_tape.gradient(disc_interpolates, interpolated_B)
    
    # Calculate the norm of the gradients (add small epsilon to avoid division by zero)
    norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2, 3]) + 1e-10)
    
    # Enforce the constraint that gradients should have norm 1
    gradient_penalty = tf.reduce_mean((norm - 1.0) ** 2)
    
    return lambda_gp * gradient_penalty

# Custom training function with stability improvements
def custom_gan_train_step(model, real_A, real_B, batch_size, d_learning_rate=0.0004, 
                         g_learning_rate=0.0002, d_updates=2, g_updates=1, 
                         add_noise=True, noise_stddev=0.01, use_gradient_penalty=True):
    """
    Custom training step with several stability improvements:
    - Instance noise
    - Different update frequencies for G and D
    - One-sided label smoothing
    - Gradient penalty
    - Adjustable learning rates
    
    Parameters:
    -----------
    model : AttentionGAN
        The model to train
    real_A : tensor
        Batch of cloudy images
    real_B : tensor
        Batch of clean images
    batch_size : int
        Size of the batch
    d_learning_rate : float
        Learning rate for discriminator
    g_learning_rate : float
        Learning rate for generator
    d_updates : int
        Number of discriminator updates per step
    g_updates : int
        Number of generator updates per step
    add_noise : bool
        Whether to add instance noise
    noise_stddev : float
        Standard deviation of the instance noise
    use_gradient_penalty : bool
        Whether to use gradient penalty
    
    Returns:
    --------
    d_loss : float
        Discriminator loss
    g_loss : float
        Generator loss
    """
    # Update learning rates if they differ from current ones
    K = tf.keras.backend
    K.set_value(model.discriminator.optimizer.learning_rate, d_learning_rate)
    K.set_value(model.combined.optimizer.learning_rate, g_learning_rate)
    
    # Adversarial ground truths with one-sided label smoothing
    valid = smooth_positive_labels(np.ones((batch_size,) + model.discriminator.output_shape[1:]))
    fake = np.zeros((batch_size,) + model.discriminator.output_shape[1:])
    
    # Total loss values
    d_loss_total = 0
    g_loss_total = 0
    
    # Train the discriminator
    for _ in range(d_updates):
        # Generate fake images
        fake_B = model.generator.predict(real_A)
        
        # Store discriminator outputs for monitoring
        if _ == 0:  # Only store once per training step
            d_real_outputs = model.discriminator.predict([real_A, real_B])
            d_fake_outputs = model.discriminator.predict([real_A, fake_B])
        
        # Add instance noise if enabled
        if add_noise:
            real_B_noisy = real_B + np.random.normal(0, noise_stddev, real_B.shape)
            fake_B_noisy = fake_B + np.random.normal(0, noise_stddev, fake_B.shape)
            
            # Clip to valid range [-1, 1] if normalized
            if np.min(real_B) < 0:
                real_B_noisy = np.clip(real_B_noisy, -1.0, 1.0)
                fake_B_noisy = np.clip(fake_B_noisy, -1.0, 1.0)
            else:
                real_B_noisy = np.clip(real_B_noisy, 0.0, 1.0)
                fake_B_noisy = np.clip(fake_B_noisy, 0.0, 1.0)
                
            # Train discriminator on real and fake images with noise
            d_loss_real = model.discriminator.train_on_batch([real_A, real_B_noisy], valid)
            d_loss_fake = model.discriminator.train_on_batch([real_A, fake_B_noisy], fake)
        else:
            # Train discriminator on real and fake images without noise
            d_loss_real = model.discriminator.train_on_batch([real_A, real_B], valid)
            d_loss_fake = model.discriminator.train_on_batch([real_A, fake_B], fake)
        
        # Compute gradient penalty if enabled
        if use_gradient_penalty:
            # Convert to tensors for gradient penalty calculation
            real_A_tensor = tf.convert_to_tensor(real_A, dtype=tf.float32)
            real_B_tensor = tf.convert_to_tensor(real_B, dtype=tf.float32)
            fake_B_tensor = tf.convert_to_tensor(fake_B, dtype=tf.float32)
            
            # Calculate gradient penalty
            gp = gradient_penalty(model.discriminator, real_A_tensor, real_B_tensor, fake_B_tensor, batch_size)
            
            # Add gradient penalty to discriminator loss (convert tensor to numpy)
            d_loss = 0.5 * np.add(d_loss_real, d_loss_fake) + gp.numpy()
        else:
            d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
        
        d_loss_total += d_loss[0]  # Just take the loss value, not the accuracy
    
    d_loss_total /= d_updates
    
    # Train the generator
    for _ in range(g_updates):
        g_loss = model.combined.train_on_batch(real_A, [valid, real_B])
        g_loss_total += g_loss[0]
    
    g_loss_total /= g_updates
    
    return [d_loss_total, d_loss[1]], [g_loss_total, g_loss[1]], d_real_outputs, d_fake_outputs  # Return avg loss and last accuracy/L1 loss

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

def plot_discriminator_outputs(real_outputs, fake_outputs, output_dir, epoch):
    """
    Plot histograms of discriminator outputs for real and fake samples
    
    Parameters:
    -----------
    real_outputs : ndarray
        Discriminator outputs for real samples
    fake_outputs : ndarray
        Discriminator outputs for fake samples
    output_dir : str
        Directory to save the plot
    epoch : int
        Current epoch number
    """
    plt.figure(figsize=(10, 6))
    
    # Create histograms
    plt.hist(real_outputs.flatten(), bins=50, alpha=0.5, label='Real', color='green')
    plt.hist(fake_outputs.flatten(), bins=50, alpha=0.5, label='Fake', color='red')
    
    # Add labels and title
    plt.xlabel('Discriminator Output')
    plt.ylabel('Frequency')
    plt.title(f'Distribution of Discriminator Outputs (Epoch {epoch})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save the figure
    os.makedirs(os.path.join(output_dir, 'discriminator_stats'), exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'discriminator_stats', f'discriminator_hist_epoch_{epoch}.png'))
    plt.close()
    
    # Also save the mean and standard deviation
    real_mean = np.mean(real_outputs)
    fake_mean = np.mean(fake_outputs)
    real_std = np.std(real_outputs)
    fake_std = np.std(fake_outputs)
    
    # Calculate JS divergence (approximation)
    def js_divergence(p, q):
        # Convert to probability distributions
        p = p / np.sum(p)
        q = q / np.sum(q)
        m = 0.5 * (p + q)
        return 0.5 * (np.sum(p * np.log(p / m + 1e-10)) + np.sum(q * np.log(q / m + 1e-10)))
    
    # Create histograms for JS divergence
    hist_real, _ = np.histogram(real_outputs.flatten(), bins=50, density=True)
    hist_fake, _ = np.histogram(fake_outputs.flatten(), bins=50, density=True)
    js_div = js_divergence(hist_real, hist_fake)
    
    # Compute Wasserstein distance (approximation)
    wasserstein = np.mean(real_outputs) - np.mean(fake_outputs)
    
    # Save stats
    stats = {
        'epoch': epoch,
        'real_mean': float(real_mean),
        'fake_mean': float(fake_mean),
        'real_std': float(real_std),
        'fake_std': float(fake_std),
        'js_divergence': float(js_div),
        'wasserstein_distance': float(wasserstein)
    }
    
    with open(os.path.join(output_dir, 'discriminator_stats', f'stats_epoch_{epoch}.json'), 'w') as f:
        json.dump(stats, f, indent=2)
    
    return stats

def reset_discriminator_weights(discriminator):
    """
    Reset weights of the discriminator's final layers to break out of local minima
    
    Parameters:
    -----------
    discriminator : Model
        The discriminator model
    """
    # Reset weights of the last two layers
    for i in range(2):
        layer_idx = -(i+1)
        if len(discriminator.layers[layer_idx].get_weights()) > 0:
            original_weights = discriminator.layers[layer_idx].get_weights()
            
            # Initialize new weights with small random values
            new_weights = []
            for w in original_weights:
                new_weights.append(np.random.normal(0, 0.02, w.shape))
                
            # Set the new weights
            discriminator.layers[layer_idx].set_weights(new_weights)
            
    logger.info("Reset weights of the discriminator's final layers")

def dynamic_learning_rate(history, current_rate, patience=3, factor=1.5, min_rate=0.00001, max_rate=0.001):
    """
    Dynamically adjust learning rate based on loss history
    
    Parameters:
    -----------
    history : list
        List of previous loss values
    current_rate : float
        Current learning rate
    patience : int
        Number of epochs to wait before adjusting
    factor : float
        Factor to multiply or divide learning rate by
    min_rate : float
        Minimum allowed learning rate
    max_rate : float
        Maximum allowed learning rate
        
    Returns:
    --------
    new_rate : float
        Adjusted learning rate
    """
    if len(history) <= patience:
        return current_rate
    
    # Compute mean of recent and previous losses
    recent_mean = np.mean(history[-patience:])
    previous_mean = np.mean(history[-(2*patience):-patience])
    
    # If recent losses are worse (higher), increase learning rate
    if recent_mean >= previous_mean:
        new_rate = min(current_rate * factor, max_rate)
        if new_rate != current_rate:
            logger.info(f"Increasing learning rate from {current_rate:.6f} to {new_rate:.6f}")
        return new_rate
    
    # If recent losses are better (lower), keep the same rate
    return current_rate

def restart_training_from_checkpoint(checkpoint_dir, start_epoch, output_dir, results_dir, max_epochs=75):
    """
    Restart training from a checkpoint with stability improvements
    
    Parameters:
    -----------
    checkpoint_dir : str
        Directory containing the checkpoint files
    start_epoch : int
        Epoch to start from (30 in our case)
    output_dir : str
        Directory for training outputs
    results_dir : str
        Directory for final results
    max_epochs : int
        Maximum number of epochs to train (75 in our case)
    """
    # Start timing
    start_time = datetime.now()
    logger.info(f"Starting training restart at {start_time}")
    
    # Extract paths from the code for consistent directory structure
    paths = extract_paths_from_code()
    
    # Check if checkpoint files exist
    generator_checkpoint = os.path.join(checkpoint_dir, f"generator_epoch_{start_epoch}.h5")
    discriminator_checkpoint = os.path.join(checkpoint_dir, f"discriminator_epoch_{start_epoch}.h5")
    
    if not os.path.exists(generator_checkpoint) or not os.path.exists(discriminator_checkpoint):
        logger.error(f"Checkpoint files not found at {checkpoint_dir}")
        raise FileNotFoundError(f"Could not find checkpoint files for epoch {start_epoch}")
    
    logger.info(f"Found checkpoint files for epoch {start_epoch}")
    
    # Load training data
    data_dir = os.path.join(paths['output_dir_2013'], 'training_patches')
    logger.info(f"Loading training data from {data_dir}")
    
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
    
    # Check shapes match
    if clean_patches.shape != cloudy_patches.shape:
        logger.error(f"Shape mismatch: clean {clean_patches.shape} vs cloudy {cloudy_patches.shape}")
        raise ValueError("Clean and cloudy patches must have the same shape")
    
    logger.info(f"Loaded {len(clean_patches)} patch pairs with shape {clean_patches.shape}")
    
    # Split into training and validation sets (use fixed seed for reproducibility)
    np.random.seed(42)
    split_ratio = 0.9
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
    if np.max(train_clean) <= 1.0 and np.min(train_clean) >= 0.0:
        logger.info("Normalizing data from [0, 1] to [-1, 1] range")
        train_clean = (train_clean * 2) - 1
        train_cloudy = (train_cloudy * 2) - 1
        val_clean = (val_clean * 2) - 1
        val_cloudy = (val_cloudy * 2) - 1
    
    # Create data dictionary
    data = {
        'train_clean': train_clean,
        'train_cloudy': train_cloudy,
        'val_clean': val_clean,
        'val_cloudy': val_cloudy,
        'original_shape': clean_patches.shape[1:]
    }
    
    # Create the model
    input_shape = clean_patches.shape[1:]
    model = AttentionGAN(input_shape=input_shape)
    
    # Load checkpoint weights
    logger.info(f"Loading checkpoint weights from epoch {start_epoch}")
    model.load_models(generator_checkpoint, discriminator_checkpoint)
    
    # Reset final layer of discriminator to break out of local minima
    reset_discriminator_weights(model.discriminator)
    
    # Create output directories
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'validation'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'discriminator_stats'), exist_ok=True)
    
    # Also create the results directory
    os.makedirs(results_dir, exist_ok=True)
    
    # Configure training parameters
    batch_size = 4
    eval_interval = 1  # Evaluate every epoch
    checkpoint_interval = 5
    
    # Improved stability parameters
    initial_noise_stddev = 0.05
    noise_decay_rate = 0.95
    d_updates = 2  # Update discriminator twice as frequently
    g_updates = 1  # Update generator once
    
    # Learning rates
    d_learning_rate = 0.0004  # Higher initial rate for discriminator
    g_learning_rate = 0.0002  # Standard rate for generator
    
    # Learning rate adaptation
    d_learning_rate_history = []
    g_learning_rate_history = []
    d_loss_history = []
    g_loss_history = []
    
    # Initialize metrics tracking
    all_metrics = []
    best_psnr = -float('inf')
    best_epoch = start_epoch
    
    # Training loop
    num_train_samples = len(data['train_clean'])
    batch_count = num_train_samples // batch_size
    total_batches = batch_count * (max_epochs - start_epoch)
    
    logger.info(f"Starting training with {num_train_samples} samples, {batch_count} batches per epoch")
    logger.info(f"Training from epoch {start_epoch} to epoch {max_epochs}")
    logger.info(f"Initial learning rates - D: {d_learning_rate}, G: {g_learning_rate}")
    
    for epoch in range(start_epoch, max_epochs):
        epoch_start_time = datetime.now()
        logger.info(f"Epoch {epoch+1}/{max_epochs} started at {epoch_start_time}")
        
        # Calculate current noise level (decay over time)
        current_noise_stddev = initial_noise_stddev * (noise_decay_rate ** (epoch - start_epoch))
        logger.info(f"Current noise standard deviation: {current_noise_stddev:.6f}")
        
        # Adjust learning rates based on history
        if len(d_loss_history) > 5:
            d_learning_rate = dynamic_learning_rate(d_loss_history, d_learning_rate, patience=3, factor=1.5)
        
        if len(g_loss_history) > 5:
            g_learning_rate = dynamic_learning_rate(g_loss_history, g_learning_rate, patience=3, factor=0.8)
        
        # Store learning rates
        d_learning_rate_history.append(d_learning_rate)
        g_learning_rate_history.append(g_learning_rate)
        
        # Shuffle training data for each epoch
        indices = np.random.permutation(num_train_samples)
        epoch_d_losses = []
        epoch_g_losses = []
        all_d_real_outputs = []
        all_d_fake_outputs = []
        
        for batch_i in range(batch_count):
            # Get batch indices
            batch_start = batch_i * batch_size
            batch_end = min((batch_i + 1) * batch_size, num_train_samples)
            batch_indices = indices[batch_start:batch_end]
            actual_batch_size = len(batch_indices)
            
            if actual_batch_size != batch_size:
                continue  # Skip incomplete batches
            
            # Get batch data
            real_A = data['train_cloudy'][batch_indices]
            real_B = data['train_clean'][batch_indices]
            
            # Train on batch with improved stability
            d_loss, g_loss, d_real_outputs, d_fake_outputs = custom_gan_train_step(
                model, 
                real_A, 
                real_B, 
                actual_batch_size,
                d_learning_rate=d_learning_rate,
                g_learning_rate=g_learning_rate,
                d_updates=d_updates,
                g_updates=g_updates,
                add_noise=True,
                noise_stddev=current_noise_stddev,
                use_gradient_penalty=True
            )
            
            epoch_d_losses.append(d_loss[0])
            epoch_g_losses.append(g_loss[0])
            
            # Store discriminator outputs for analysis
            all_d_real_outputs.append(d_real_outputs)
            all_d_fake_outputs.append(d_fake_outputs)
            
            # Print progress every few batches
            if batch_i % 10 == 0 or batch_i == batch_count - 1:
                logger.info(
                    f"[Epoch {epoch+1}/{max_epochs}] [Batch {batch_i+1}/{batch_count}] "
                    f"[D loss: {d_loss[0]:.4f}, acc: {100*d_loss[1]:.2f}%] "
                    f"[G loss: {g_loss[0]:.4f}, L1: {g_loss[1]:.4f}]"
                )
        
        # Average epoch losses
        avg_d_loss = np.mean(epoch_d_losses)
        avg_g_loss = np.mean(epoch_g_losses)
        logger.info(f"Epoch {epoch+1} average losses - D: {avg_d_loss:.4f}, G: {avg_g_loss:.4f}")
        
        # Add to loss history
        d_loss_history.append(avg_d_loss)
        g_loss_history.append(avg_g_loss)
        
        # Concatenate all discriminator outputs
        all_d_real = np.concatenate(all_d_real_outputs)
        all_d_fake = np.concatenate(all_d_fake_outputs)
        
        # Plot discriminator output distributions
        disc_stats = plot_discriminator_outputs(all_d_real, all_d_fake, output_dir, epoch+1)
        logger.info(f"Discriminator stats - Real mean: {disc_stats['real_mean']:.4f}, Fake mean: {disc_stats['fake_mean']:.4f}, "
                   f"JS div: {disc_stats['js_divergence']:.4f}, W-dist: {disc_stats['wasserstein_distance']:.4f}")
        
        # Check if discriminator is failing to learn
        if epoch > start_epoch + 5 and disc_stats['wasserstein_distance'] < 0.05:
            logger.warning("Discriminator is failing to distinguish real from fake. Resetting weights...")
            reset_discriminator_weights(model.discriminator)
            # Temporarily increase discriminator learning rate
            d_learning_rate = min(d_learning_rate * 2.0, 0.001)
            logger.info(f"Increased discriminator learning rate to {d_learning_rate}")
        
        # Save sample images for each epoch
        logger.info(f"Generating visualizations for epoch {epoch+1}")
        gen_imgs, clean_imgs = visualize_batch(
            model, 
            data, 
            os.path.join(output_dir, 'validation'), 
            epoch + 1,
            num_samples=3
        )
        
        # Also save to results directory
        results_epoch_dir = os.path.join(results_dir, f"epoch_{epoch+1:04d}")
        os.makedirs(results_epoch_dir, exist_ok=True)
        
        # Copy the comparison grid to results directory
        source_comparison = os.path.join(output_dir, 'validation', f"epoch_{epoch+1:04d}", "comparison_grid.png")
        if os.path.exists(source_comparison):
            shutil.copy2(source_comparison, os.path.join(results_epoch_dir, "comparison_grid.png"))
        
        # Save discriminator stats plot to results directory
        source_disc_hist = os.path.join(output_dir, 'discriminator_stats', f'discriminator_hist_epoch_{epoch+1}.png')
        if os.path.exists(source_disc_hist):
            shutil.copy2(source_disc_hist, os.path.join(results_epoch_dir, "discriminator_hist.png"))
        
        # Plot loss curves
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(range(start_epoch+1, epoch+2), d_loss_history, 'b-', marker='o', label='D Loss')
        plt.title('Discriminator Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(range(start_epoch+1, epoch+2), g_loss_history, 'r-', marker='o', label='G Loss')
        plt.title('Generator Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'loss_curves.png'))
        plt.savefig(os.path.join(results_epoch_dir, 'loss_curves.png'))
        plt.close()
        
        # Plot learning rate curves
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(range(start_epoch+1, epoch+2), d_learning_rate_history, 'b-', marker='o', label='D LR')
        plt.title('Discriminator Learning Rate')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(range(start_epoch+1, epoch+2), g_learning_rate_history, 'r-', marker='o', label='G LR')
        plt.title('Generator Learning Rate')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'learning_rate_curves.png'))
        plt.savefig(os.path.join(results_epoch_dir, 'learning_rate_curves.png'))
        plt.close()
        
        # Save checkpoint at specified intervals
        if checkpoint_interval > 0 and (epoch + 1) % checkpoint_interval == 0:
            # Save generator
            generator_path = os.path.join(output_dir, 'checkpoints', f"generator_epoch_{epoch+1}.h5")
            model.generator.save(generator_path)
            
            # Save discriminator
            discriminator_path = os.path.join(output_dir, 'checkpoints', f"discriminator_epoch_{epoch+1}.h5")
            model.discriminator.save(discriminator_path)
            
            logger.info(f"Saved checkpoints for epoch {epoch+1}")
        
        # Calculate and log epoch time
        epoch_time = datetime.now() - epoch_start_time
        logger.info(f"Epoch {epoch+1} completed in {epoch_time}")
    
    # Save final model
    final_generator_path = os.path.join(output_dir, 'checkpoints', f"generator_final.h5")
    final_discriminator_path = os.path.join(output_dir, 'checkpoints', f"discriminator_final.h5")
    model.generator.save(final_generator_path)
    model.discriminator.save(final_discriminator_path)
    
    # Also save with epoch number for consistency
    final_generator_epoch_path = os.path.join(output_dir, 'checkpoints', f"generator_epoch_{max_epochs}.h5")
    final_discriminator_epoch_path = os.path.join(output_dir, 'checkpoints', f"discriminator_epoch_{max_epochs}.h5")
    model.generator.save(final_generator_epoch_path)
    model.discriminator.save(final_discriminator_epoch_path)
    
    # Calculate and print total training time
    training_time = datetime.now() - start_time
    logger.info(f"Training completed in {training_time}")
    logger.info(f"Final model saved at epoch {max_epochs}")
    logger.info(f"Results saved to {results_dir}")
    
    # Create final summary plots
    # Loss history
    plt.figure(figsize=(12, 6))
    epochs = range(start_epoch+1, max_epochs+1)
    plt.plot(epochs, d_loss_history, 'b-', marker='o', label='D Loss')
    plt.plot(epochs, g_loss_history, 'r-', marker='o', label='G Loss')
    plt.title('Training Loss History')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'final_loss_history.png'))
    plt.savefig(os.path.join(results_dir, 'final_loss_history.png'))
    plt.close()
    
    # Save all training history to a CSV file
    history_data = {
        'epoch': list(range(start_epoch+1, max_epochs+1)),
        'd_loss': d_loss_history,
        'g_loss': g_loss_history,
        'd_learning_rate': d_learning_rate_history,
        'g_learning_rate': g_learning_rate_history
    }
    
    import pandas as pd
    history_df = pd.DataFrame(history_data)
    history_df.to_csv(os.path.join(output_dir, 'training_history.csv'), index=False)
    history_df.to_csv(os.path.join(results_dir, 'training_history.csv'), index=False)
    
    return model, final_generator_path, final_discriminator_path

if __name__ == "__main__":
    # Set memory growth to avoid OOM errors
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        for device in physical_devices:
            tf.config.experimental.set_memory_growth(device, True)
        logger.info(f"Found {len(physical_devices)} GPU(s). Memory growth enabled.")
    else:
        logger.info("No GPU found. Using CPU.")
    
    # Define paths
    # The directory containing your epoch 30 checkpoint
    checkpoint_dir = "/IBMSTORAGE/users/bair07/gen_ai/cloud/processed/Houston13/model_training/checkpoints" 
    
    # Directory for training outputs
    output_dir = "/IBMSTORAGE/users/bair07/gen_ai/cloud/processed/Houston13/model_training_restart"
    
    # Directory for results
    results_dir = "/IBMSTORAGE/users/bair07/gen_ai/cloud/results"
    
    # Run the training restart
    restart_training_from_checkpoint(
        checkpoint_dir=checkpoint_dir,
        start_epoch=30,
        output_dir=output_dir,
        results_dir=results_dir,
        max_epochs=75
    )