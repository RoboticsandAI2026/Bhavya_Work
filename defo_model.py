import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, GlobalAveragePooling2D,
    Dense, Dropout, BatchNormalization, Activation
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)
from tensorflow.keras.regularizers import l2
import datetime

class HyperionCNN:
    """
    Custom CNN model for Hyperion hyperspectral data deforestation detection
    """
    def __init__(self, config):
        """
        Initialize the model

        Args:
            config: Dictionary with configuration parameters
        """
        self.config = config
        self.input_shape = config['input_shape']
        self.num_classes = config.get('num_classes', 2)
        self.learning_rate = config.get('learning_rate', 0.0001)
        self.weight_decay = config.get('weight_decay', 0.0001)
        self.dropout_rate = config.get('dropout_rate', 0.3)
        self.batch_size = config.get('batch_size', 32)
        self.epochs = config.get('epochs', 50)

        # Output directories
        self.model_dir = config.get('model_dir', './models')
        self.results_dir = config.get('results_dir', './results')

        # Create directories if they don't exist
        for directory in [self.model_dir, self.results_dir]:
            if not os.path.exists(directory):
                os.makedirs(directory)

        # Initialize model
        self.model = self.build_basic_cnn_model()

    def build_basic_cnn_model(self):
        """
        Build a basic CNN model for hyperspectral data classification

        Returns:
            Compiled Keras model
        """
        print("Building basic CNN model...")

        inputs = Input(shape=self.input_shape)

        # First convolutional block
        x = Conv2D(32, (3, 3), padding='same', activation='relu', kernel_regularizer=l2(self.weight_decay))(inputs)
        x = BatchNormalization()(x)
        x = Conv2D(32, (3, 3), padding='same', activation='relu', kernel_regularizer=l2(self.weight_decay))(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        x = Dropout(self.dropout_rate)(x)

        # Second convolutional block
        x = Conv2D(64, (3, 3), padding='same', activation='relu', kernel_regularizer=l2(self.weight_decay))(x)
        x = BatchNormalization()(x)
        x = Conv2D(64, (3, 3), padding='same', activation='relu', kernel_regularizer=l2(self.weight_decay))(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        x = Dropout(self.dropout_rate)(x)

        # Global average pooling and output
        x = GlobalAveragePooling2D()(x)
        x = Dense(64, activation='relu', kernel_regularizer=l2(self.weight_decay))(x)
        x = Dropout(self.dropout_rate)(x)
        outputs = Dense(self.num_classes, activation='softmax')(x)

        model = Model(inputs=inputs, outputs=outputs)
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        
        return model

    def save_model(self, filename='final_model.h5'):
        """
        Save the compiled model to disk
        """
        try:
            path = os.path.join(self.model_dir, filename)
            self.model.save(path)
            print(f"Model saved to {path}")
        except Exception as e:
            print(f"Failed to save model: {e}")
            
if __name__ == "__main__":
    config = {
        'input_shape': (32, 32, 6),
        'num_classes': 2,
        'learning_rate': 1e-4,
        'weight_decay': 1e-4,
        'dropout_rate': 0.3,
        'batch_size': 32,
        'epochs': 50,
        'model_dir': "/IBMSTORAGE/users/bair07/gen_ai/deforestation_model/",
        'results_dir': "/IBMSTORAGE/users/bair07/gen_ai/deforestation_results/"
    }

    model_builder = HyperionCNN(config)
    model_builder.save_model('deforestation_model.keras')

