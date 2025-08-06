import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, regularizers

def create_urban_expansion_model(input_shape=(7, 7, 30), dropout_rate=0.4):
    """
    Create a balanced CNN model for urban expansion detection.
    Not too complex, not too simple - just right for this project.
    
    Args:
        input_shape: Shape of input patches (default: 7x7 patches with 30 bands)
        dropout_rate: Dropout rate for regularization
        
    Returns:
        Compiled model ready for training
    """
    model = models.Sequential()
    
    # First convolutional block
    model.add(layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Conv2D(32, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(dropout_rate))
    
    # Second convolutional block
    model.add(layers.Conv2D(64, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Conv2D(64, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(dropout_rate))
    
    # Flatten and dense layers
    model.add(layers.Flatten())
    model.add(layers.Dense(128, kernel_regularizer=regularizers.l2(0.001)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(dropout_rate))
    
    model.add(layers.Dense(64, kernel_regularizer=regularizers.l2(0.001)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(dropout_rate))
    
    # Output layer
    model.add(layers.Dense(1, activation='sigmoid'))
    
    # Compile with appropriate optimizer and loss
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.0001, clipnorm=1.0),
        loss='binary_crossentropy',
        metrics=['accuracy', 
                 tf.keras.metrics.Precision(), 
                 tf.keras.metrics.Recall(),
                 tf.keras.metrics.AUC()]
    )
    
    return model

def create_dual_stream_model(input_shape=(7, 7, 30)):
    """
    Create a dual-stream model that processes data from 2013 and 2018 separately
    before combining them. This approach is specifically designed for change detection.
    
    Args:
        input_shape: Shape of input patches (default: 7x7 patches with 30 bands)
        
    Returns:
        Compiled model ready for training
    """
    # Calculate where to split the bands between 2013 and 2018
    band_split = input_shape[2] // 2
    
    # Input layer
    inputs = layers.Input(shape=input_shape)
    
    # Split the input into two streams (2013 and 2018 data)
    input_2013 = layers.Lambda(lambda x: x[:, :, :, :band_split])(inputs)
    input_2018 = layers.Lambda(lambda x: x[:, :, :, band_split:])(inputs)
    
    # Define a function to create a convolutional block
    def conv_block(x, filters):
        x = layers.Conv2D(filters, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(filters, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.3)(x)
        return x
    
    # Process 2013 data
    x_2013 = conv_block(input_2013, 32)
    x_2013 = layers.GlobalAveragePooling2D()(x_2013)
    
    # Process 2018 data
    x_2018 = conv_block(input_2018, 32)
    x_2018 = layers.GlobalAveragePooling2D()(x_2018)
    
    # Process change directly (element-wise subtraction)
    x_diff = layers.Subtract()([input_2018, input_2013])
    x_diff = conv_block(x_diff, 32)
    x_diff = layers.GlobalAveragePooling2D()(x_diff)
    
    # Combine features from both years and the difference
    combined = layers.Concatenate()([x_2013, x_2018, x_diff])
    
    # Dense layers for classification
    x = layers.Dense(128, kernel_regularizer=regularizers.l2(0.001))(combined)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.4)(x)
    
    x = layers.Dense(64, kernel_regularizer=regularizers.l2(0.001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.4)(x)
    
    # Output layer
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    # Create and compile model
    model = models.Model(inputs=inputs, outputs=outputs)
    
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.0001, clipnorm=1.0),
        loss='binary_crossentropy',
        metrics=['accuracy', 
                 tf.keras.metrics.Precision(), 
                 tf.keras.metrics.Recall(),
                 tf.keras.metrics.AUC()]
    )
    
    return model

def save_model(model, output_dir, model_name):
    """
    Save the model in multiple formats and with proper documentation.
    
    Args:
        model: The Keras model to save
        output_dir: Directory to save the model
        model_name: Name for the saved model files
        
    Returns:
        Path to the saved model
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save the model in HDF5 format
    h5_path = os.path.join(output_dir, f"{model_name}.h5")
    model.save(h5_path)
    print(f"Model saved to {h5_path}")
    
    # Save the model in SavedModel format
    savedmodel_path = os.path.join(output_dir, model_name)
    model.save(savedmodel_path)
    print(f"Model saved in SavedModel format to {savedmodel_path}")
    
    # Save model architecture as JSON
    json_path = os.path.join(output_dir, f"{model_name}_architecture.json")
    with open(json_path, 'w') as f:
        f.write(model.to_json())
    print(f"Model architecture saved to {json_path}")
    
    # Save model summary to text file
    summary_path = os.path.join(output_dir, f"{model_name}_summary.txt")
    
    # Redirect summary output to file
    import io
    import contextlib
    
    with open(summary_path, 'w') as f:
        with contextlib.redirect_stdout(f):
            model.summary()
    
    print(f"Model summary saved to {summary_path}")
    
    return h5_path

if __name__ == "__main__":
    import os
    # Example usage
    model1 = create_urban_expansion_model(input_shape=(7, 7, 30))
    print("Standard CNN Model Summary:")
    model1.summary()
    
    model2 = create_dual_stream_model(input_shape=(7, 7, 30))
    print("\nDual-Stream CNN Model Summary:")
    model2.summary()
    
    # Example of saving a model
    output_dir = "/IBMSTORAGE/users/bair07/gen_ai/Houston/models"
    save_model(model2, output_dir, "dual_stream_urban_expansion")