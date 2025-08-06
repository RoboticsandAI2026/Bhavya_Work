
"""
Calculate image quality metrics (PSNR, SSIM, MSE, MAE) for cloud removal model evaluation.
This script evaluates the performance of the cloud removal model
by comparing generated images with ground truth.

Paths are pre-configured for the IBM Storage environment.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.losses import MeanSquaredError, MeanAbsoluteError
from tensorflow.image import ssim, psnr
import glob
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# Pre-configured paths for IBM Storage environment
BASE_DIR = "/IBMSTORAGE/users/bair07/gen_ai/cloud/processed/Houston13/model_training_restart/validation"
RESULTS_DIR = "/IBMSTORAGE/users/bair07/gen_ai/cloud/results"
OUTPUT_DIR = "/IBMSTORAGE/users/bair07/gen_ai/cloud/metrics"

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_image_pair(generated_path, ground_truth_path):
    """
    Load a pair of generated and ground truth images.
    
    Parameters:
    -----------
    generated_path : str
        Path to the generated image (.npy file)
    ground_truth_path : str
        Path to the ground truth image (.npy file)
        
    Returns:
    --------
    gen_img : ndarray
        Generated image
    gt_img : ndarray
        Ground truth image
    """
    gen_img = np.load(generated_path)
    gt_img = np.load(ground_truth_path)
    
    return gen_img, gt_img

def calculate_metrics(gen_img, gt_img, band_wise=False):
    """
    Calculate PSNR, SSIM, MSE, and MAE between generated and ground truth images.
    
    Parameters:
    -----------
    gen_img : ndarray
        Generated image
    gt_img : ndarray
        Ground truth image
    band_wise : bool
        Whether to calculate metrics for each band separately
        
    Returns:
    --------
    metrics : dict
        Dictionary containing calculated metrics
    """
    # Initialize metric functions
    mse_func = MeanSquaredError()
    mae_func = MeanAbsoluteError()
    
    # Ensure inputs are in the [0, 1] range for SSIM
    if np.min(gen_img) < 0 or np.min(gt_img) < 0:
        gen_img = (gen_img + 1) / 2  # Convert from [-1, 1] to [0, 1]
        gt_img = (gt_img + 1) / 2
    
    # Convert to tensors
    gen_tensor = tf.convert_to_tensor(gen_img, dtype=tf.float32)
    gt_tensor = tf.convert_to_tensor(gt_img, dtype=tf.float32)
    
    # Add batch dimension if not present
    if len(gen_tensor.shape) == 3:
        gen_tensor = tf.expand_dims(gen_tensor, 0)
        gt_tensor = tf.expand_dims(gt_tensor, 0)
    
    metrics = {}
    
    if band_wise and gen_img.shape[-1] > 1:
        # Calculate metrics for each band
        num_bands = gen_img.shape[-1]
        metrics['band_psnr'] = []
        metrics['band_ssim'] = []
        metrics['band_mse'] = []
        metrics['band_mae'] = []
        
        for band in range(num_bands):
            # Extract single band
            gen_band = gen_tensor[..., band:band+1]
            gt_band = gt_tensor[..., band:band+1]
            
            # Calculate metrics
            band_psnr_val = psnr(gt_band, gen_band, max_val=1.0)
            band_ssim_val = ssim(gt_band, gt_band, max_val=1.0)
            band_mse_val = mse_func(gt_band, gen_band)
            band_mae_val = mae_func(gt_band, gen_band)
            
            # Store results
            metrics['band_psnr'].append(float(band_psnr_val.numpy()))
            metrics['band_ssim'].append(float(band_ssim_val.numpy()))
            metrics['band_mse'].append(float(band_mse_val.numpy()))
            metrics['band_mae'].append(float(band_mae_val.numpy()))
    
    # Calculate overall metrics
    metrics['psnr'] = float(psnr(gt_tensor, gen_tensor, max_val=1.0).numpy())
    metrics['ssim'] = float(ssim(gt_tensor, gen_tensor, max_val=1.0).numpy())
    metrics['mse'] = float(mse_func(gt_tensor, gen_tensor).numpy())
    metrics['mae'] = float(mae_func(gt_tensor, gen_tensor).numpy())
    
    return metrics

def evaluate_model_outputs(base_dir, epoch_dirs=None, band_wise=False, output_csv=None, plot_results=True):
    """
    Evaluate model outputs across multiple epochs.
    
    Parameters:
    -----------
    base_dir : str
        Base directory containing epoch subdirectories
    epoch_dirs : list or None
        List of specific epoch directories to evaluate, or None for all
    band_wise : bool
        Whether to calculate band-wise metrics
    output_csv : str or None
        Path to save CSV results, or None to skip saving
    plot_results : bool
        Whether to create plots of the metrics
        
    Returns:
    --------
    all_metrics : pandas.DataFrame
        DataFrame containing metrics for all evaluated samples
    """
    # Find all epoch directories if not specified
    if epoch_dirs is None:
        epoch_dirs = sorted(glob.glob(os.path.join(base_dir, "epoch_*")))
    
    all_metrics = []
    
    for epoch_dir in epoch_dirs:
        epoch_num = int(os.path.basename(epoch_dir).split('_')[1])
        
        # Find all sample pairs
        gen_files = sorted(glob.glob(os.path.join(epoch_dir, "sample_*_generated.npy")))
        
        for gen_file in gen_files:
            sample_num = os.path.basename(gen_file).split('_')[1]
            gt_file = gen_file.replace("generated", "ground_truth")
            
            if not os.path.exists(gt_file):
                print(f"Warning: Ground truth file not found for {gen_file}")
                continue
                
            # Load image pair
            gen_img, gt_img = load_image_pair(gen_file, gt_file)
            
            # Calculate metrics
            metrics = calculate_metrics(gen_img, gt_img, band_wise=band_wise)
            
            # Add epoch and sample info
            metrics['epoch'] = epoch_num
            metrics['sample'] = sample_num
            
            all_metrics.append(metrics)
    
    # Convert to DataFrame
    if all_metrics:
        all_metrics_df = pd.DataFrame(all_metrics)
        
        # Save to CSV if requested
        if output_csv:
            all_metrics_df.to_csv(output_csv, index=False)
            print(f"Saved metrics to {output_csv}")
        
        # Plot results if requested
        if plot_results:
            plot_metrics(all_metrics_df, base_dir)
        
        return all_metrics_df
    else:
        print("No metrics calculated. Check the directory paths.")
        return pd.DataFrame()

def plot_metrics(metrics_df, output_dir):
    """
    Plot metrics over epochs.
    
    Parameters:
    -----------
    metrics_df : pandas.DataFrame
        DataFrame containing metrics
    output_dir : str
        Directory to save the plots
    """
    plt.figure(figsize=(16, 12))
    
    # Plot PSNR
    plt.subplot(2, 2, 1)
    mean_psnr = metrics_df.groupby('epoch')['psnr'].mean()
    plt.plot(mean_psnr.index, mean_psnr.values, 'b-', marker='o')
    plt.title('PSNR vs Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('PSNR (dB)')
    plt.grid(True, alpha=0.3)
    
    # Plot SSIM
    plt.subplot(2, 2, 2)
    mean_ssim = metrics_df.groupby('epoch')['ssim'].mean()
    plt.plot(mean_ssim.index, mean_ssim.values, 'g-', marker='o')
    plt.title('SSIM vs Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('SSIM')
    plt.grid(True, alpha=0.3)
    
    # Plot MSE
    plt.subplot(2, 2, 3)
    mean_mse = metrics_df.groupby('epoch')['mse'].mean()
    plt.plot(mean_mse.index, mean_mse.values, 'r-', marker='o')
    plt.title('MSE vs Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.grid(True, alpha=0.3)
    
    # Plot MAE
    plt.subplot(2, 2, 4)
    mean_mae = metrics_df.groupby('epoch')['mae'].mean()
    plt.plot(mean_mae.index, mean_mae.values, 'm-', marker='o')
    plt.title('MAE vs Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Create plots directory if it doesn't exist
    plots_dir = os.path.join(output_dir, 'metric_plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    # Save the plot
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    plt.savefig(os.path.join(plots_dir, f'metrics_summary_{timestamp}.png'))
    plt.savefig(os.path.join(plots_dir, 'latest_metrics_summary.png'))
    
    print(f"Saved metrics plots to {plots_dir}")
    
    # Also print best epoch for each metric
    best_psnr_epoch = mean_psnr.idxmax()
    best_ssim_epoch = mean_ssim.idxmax()
    best_mse_epoch = mean_mse.idxmin()  # Lower is better for MSE
    best_mae_epoch = mean_mae.idxmin()  # Lower is better for MAE
    
    print(f"Best PSNR: {mean_psnr.max():.4f} at epoch {best_psnr_epoch}")
    print(f"Best SSIM: {mean_ssim.max():.4f} at epoch {best_ssim_epoch}")
    print(f"Best MSE: {mean_mse.min():.6f} at epoch {best_mse_epoch}")
    print(f"Best MAE: {mean_mae.min():.6f} at epoch {best_mae_epoch}")

def main():
    parser = argparse.ArgumentParser(description='Calculate image quality metrics for cloud removal model')
    parser.add_argument('--base_dir', type=str, default=BASE_DIR,
                        help=f'Base directory containing epoch subdirectories (default: {BASE_DIR})')
    parser.add_argument('--epochs', type=str, default=None,
                        help='Comma-separated list of specific epochs to evaluate (e.g. "30,35,40,45")')
    parser.add_argument('--band_wise', action='store_true',
                        help='Calculate band-wise metrics')
    parser.add_argument('--output_csv', type=str, default=os.path.join(OUTPUT_DIR, 'cloud_removal_metrics.csv'),
                        help=f'Path to save CSV results (default: {os.path.join(OUTPUT_DIR, "cloud_removal_metrics.csv")})')
    parser.add_argument('--no_plot', action='store_true',
                        help='Skip plotting of results')
    
    args = parser.parse_args()
    
    # Process specific epochs if provided
    epoch_dirs = None
    if args.epochs:
        epoch_nums = [int(e.strip()) for e in args.epochs.split(',')]
        epoch_dirs = [os.path.join(args.base_dir, f"epoch_{e:04d}") for e in epoch_nums]
    else:
        # If no specific epochs, use all epochs from 30 to 75 (the training range in your code)
        epoch_nums = list(range(30, 76))
        epoch_dirs = [os.path.join(args.base_dir, f"epoch_{e:04d}") for e in epoch_nums]
        # Filter to only include directories that actually exist
        epoch_dirs = [d for d in epoch_dirs if os.path.exists(d)]
    
    if not epoch_dirs:
        print(f"No epoch directories found in {args.base_dir}")
        return
    
    print(f"Evaluating epochs: {[int(os.path.basename(d).split('_')[1]) for d in epoch_dirs]}")
    
    # Run evaluation
    metrics_df = evaluate_model_outputs(
        args.base_dir,
        epoch_dirs=epoch_dirs,
        band_wise=args.band_wise,
        output_csv=args.output_csv,
        plot_results=not args.no_plot
    )
    
    # Print summary statistics
    if not metrics_df.empty:
        print("\nSummary Statistics:")
        print("-" * 50)
        for metric in ['psnr', 'ssim', 'mse', 'mae']:
            print(f"{metric.upper()}:")
            print(f"  Mean: {metrics_df[metric].mean():.6f}")
            print(f"  Std Dev: {metrics_df[metric].std():.6f}")
            print(f"  Min: {metrics_df[metric].min():.6f}")
            print(f"  Max: {metrics_df[metric].max():.6f}")
            print("-" * 50)
            
        # Also save summary to results directory
        summary_path = os.path.join(RESULTS_DIR, 'metrics_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("Cloud Removal Model Metrics Summary\n")
            f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("Best Metrics:\n")
            best_psnr_epoch = metrics_df.groupby('epoch')['psnr'].mean().idxmax()
            best_ssim_epoch = metrics_df.groupby('epoch')['ssim'].mean().idxmax()
            best_mse_epoch = metrics_df.groupby('epoch')['mse'].mean().idxmin()
            best_mae_epoch = metrics_df.groupby('epoch')['mae'].mean().idxmin()
            
            f.write(f"Best PSNR: {metrics_df.groupby('epoch')['psnr'].mean().max():.4f} at epoch {best_psnr_epoch}\n")
            f.write(f"Best SSIM: {metrics_df.groupby('epoch')['ssim'].mean().max():.4f} at epoch {best_ssim_epoch}\n")
            f.write(f"Best MSE: {metrics_df.groupby('epoch')['mse'].mean().min():.6f} at epoch {best_mse_epoch}\n")
            f.write(f"Best MAE: {metrics_df.groupby('epoch')['mae'].mean().min():.6f} at epoch {best_mae_epoch}\n\n")
            
            f.write("Summary Statistics:\n")
            for metric in ['psnr', 'ssim', 'mse', 'mae']:
                f.write(f"{metric.upper()}:\n")
                f.write(f"  Mean: {metrics_df[metric].mean():.6f}\n")
                f.write(f"  Std Dev: {metrics_df[metric].std():.6f}\n")
                f.write(f"  Min: {metrics_df[metric].min():.6f}\n")
                f.write(f"  Max: {metrics_df[metric].max():.6f}\n")
                f.write("-" * 30 + "\n")
        
        print(f"Saved summary to {summary_path}")
        
        # Copy the metrics plot to the results directory
        plots_dir = os.path.join(OUTPUT_DIR, 'metric_plots')
        if os.path.exists(os.path.join(plots_dir, 'latest_metrics_summary.png')):
            import shutil
            shutil.copy2(
                os.path.join(plots_dir, 'latest_metrics_summary.png'),
                os.path.join(RESULTS_DIR, 'metrics_summary.png')
            )
            print(f"Copied metrics plot to {os.path.join(RESULTS_DIR, 'metrics_summary.png')}")

if __name__ == "__main__":
    main()
