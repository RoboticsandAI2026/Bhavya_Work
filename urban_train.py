import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.utils import class_weight
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix

def train_urban_expansion_model(
    model,
    data_dir,
    output_dir,
    epochs=50,
    batch_size=32,
    patience=15,
    use_class_weights=True
):
    """
    Train the urban expansion detection model
    
    Args:
        model: The model to train
        data_dir: Directory containing processed data
        output_dir: Directory to save trained model
        epochs: Number of training epochs
        batch_size: Batch size for training
        patience: Patience for early stopping
        use_class_weights: Whether to apply class weighting
        
    Returns:
        Trained model and history
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
    X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
    y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
    y_test = np.load(os.path.join(data_dir, 'y_test.npy'))
    
    print(f"Training data shape: {X_train.shape}, {y_train.shape}")
    print(f"Testing data shape: {X_test.shape}, {y_test.shape}")
    print(f"Class distribution - Train: {np.bincount(y_train.astype(int))}")
    print(f"Class distribution - Test: {np.bincount(y_test.astype(int))}")
    
    # Learning rate scheduler with warmup
    def lr_scheduler(epoch, lr):
        # Warm up for first 5 epochs
        if epoch < 5:
            return 0.0001 * (1 + epoch / 5)  # Gradual increase
        # Then step decay
        elif epoch % 10 == 0 and epoch > 0:
            return lr * 0.7  # 30% reduction every 10 epochs
        else:
            return lr
    
    # Create callbacks
    callbacks = [
        # Learning rate scheduler
        tf.keras.callbacks.LearningRateScheduler(lr_scheduler),
        
        # Save best model
        ModelCheckpoint(
            os.path.join(output_dir, 'best_model.h5'),
            monitor='val_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        
        # Early stopping
        EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reduce learning rate when plateauing
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=patience // 2,
            min_lr=1e-6,
            verbose=1
        ),
        
        # TensorBoard logging
        tf.keras.callbacks.TensorBoard(
            log_dir=os.path.join(output_dir, 'logs'),
            histogram_freq=1
        )
    ]
    
    # Calculate class weights if requested
    class_weight_dict = None
    if use_class_weights:
        class_counts = np.bincount(y_train.astype(int))
        
        # Simple class weighting based on inverse frequency
        weight_0 = 1 / class_counts[0] if class_counts[0] > 0 else 1
        weight_1 = 1 / class_counts[1] if class_counts[1] > 0 else 1
        
        # Normalize weights
        total = weight_0 + weight_1
        weight_0 = weight_0 / total * 2
        weight_1 = weight_1 / total * 2
        
        class_weight_dict = {0: weight_0, 1: weight_1}
        print(f"Using class weights: {class_weight_dict}")
    
    # Train the model
    print(f"Training model for {epochs} epochs with batch size {batch_size}...")
    start_time = datetime.now()
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1
    )
    
    training_time = datetime.now() - start_time
    print(f"Training completed in {training_time}")
    
    # Save the trained model
    model.save(os.path.join(output_dir, 'final_model.h5'))
    print(f"Model saved to {output_dir}/final_model.h5")
    
    # Save training history as PNG
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'))
    plt.close()
    
    # Evaluate and find optimal threshold
    print("Evaluating model and finding optimal threshold...")
    y_pred_prob = model.predict(X_test)
    
    # Find best threshold
    best_f1 = 0
    best_threshold = 0.5
    best_report = None
    best_cm = None
    
    for threshold in np.arange(0.3, 0.7, 0.05):
        y_pred = (y_pred_prob >= threshold).astype(int)
        report = classification_report(y_test, y_pred, output_dict=True)
        f1 = report['weighted avg']['f1-score']
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
            best_report = classification_report(y_test, y_pred)
            best_cm = confusion_matrix(y_test, y_pred)
    
    print(f"\nBest threshold: {best_threshold:.2f}")
    print(f"Confusion matrix:\n{best_cm}")
    print(f"Classification report:\n{best_report}")
    
    # Save results
    with open(os.path.join(output_dir, 'evaluation_results.txt'), 'w') as f:
        f.write(f"Training time: {training_time}\n\n")
        f.write(f"Best threshold: {best_threshold:.4f}\n\n")
        f.write(f"Confusion matrix:\n{best_cm}\n\n")
        f.write(f"Classification report:\n{best_report}\n")
    
    # Save the threshold
    np.save(os.path.join(output_dir, 'best_threshold.npy'), best_threshold)
    
    return model, best_threshold, history

def evaluate_model(model, data_dir, threshold=0.5):
    """
    Evaluate a trained model with the test data
    
    Args:
        model: Trained model
        data_dir: Directory containing the test data
        threshold: Classification threshold (default: 0.5)
        
    Returns:
        Evaluation metrics
    """
    # Load test data
    X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
    y_test = np.load(os.path.join(data_dir, 'y_test.npy'))
    
    # Generate predictions
    y_pred_prob = model.predict(X_test)
    y_pred = (y_pred_prob >= threshold).astype(int)
    
    # Calculate metrics
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    
    # Print results
    print(f"Evaluation with threshold = {threshold}:")
    print(f"Confusion matrix:\n{cm}")
    print(f"Classification report:\n{report}")
    
    # Calculate additional metrics
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    return {
        'confusion_matrix': cm,
        'report': report,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

if __name__ == "__main__":
    # Example usage
    import os
    import sys
    
    # Add the directory containing the model code to the path
    # Adjust this path if your model code is in a different directory
    sys.path.append('/IBMSTORAGE/users/bair07/gen_ai/Houston')
    
    # Import the model creation function
    try:
        from urban_expansion_model import create_dual_stream_model, load_model
        print("Successfully imported model code")
    except ImportError as e:
        print(f"Error importing model code: {e}")
        
        # Fallback: load a previously saved model
        model_path = "/IBMSTORAGE/users/bair07/gen_ai/Houston/models/dual_stream_urban_expansion.h5"
        if os.path.exists(model_path):
            print(f"Loading existing model from {model_path}")
            model = load_model(model_path)
        else:
            print("Could not load model. Please ensure the model file exists.")
            sys.exit(1)
    
    # Settings
    data_dir = "/IBMSTORAGE/users/bair07/gen_ai/Houston/processed"
    output_dir = "/IBMSTORAGE/users/bair07/gen_ai/Houston/training_results"
    
    # Check if we need to create a new model or use the loaded one
    if 'model' not in locals():
        print("Creating a new dual-stream model")
        # Load a sample from the data directory to get input shape
        X_sample = np.load(os.path.join(data_dir, 'X_train.npy'))
        input_shape = X_sample.shape[1:]
        print(f"Data input shape: {input_shape}")
        
        # Create model
        model = create_dual_stream_model(input_shape=input_shape)
    
    # Train the model
    trained_model, best_threshold, history = train_urban_expansion_model(
        model=model,
        data_dir=data_dir,
        output_dir=output_dir,
        epochs=50,
        batch_size=32,
        patience=15,
        use_class_weights=True
    )
    
    print(f"Training complete! Best threshold: {best_threshold:.4f}")
    
    # Evaluate the model with the best threshold
    metrics = evaluate_model(
        model=trained_model,
        data_dir=data_dir,
        threshold=best_threshold
    )
    
    print("Evaluation complete!")