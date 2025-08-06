import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers
from tensorflow.keras.initializers import RandomNormal
from tensorflow.keras.callbacks import ModelCheckpoint, TensorBoard
import matplotlib.pyplot as plt
from datetime import datetime

# ========== Attention Mechanisms ==========

def spatial_attention_module(x, reduction_ratio=8):
    """
    Spatial attention module - focuses on where to pay attention in the spatial domain
    
    Parameters:
    -----------
    x : tensor
        Input feature maps
    reduction_ratio : int
        Reduction ratio for channel compression
        
    Returns:
    --------
    out : tensor
        Feature maps with spatial attention applied
    """
    # Get input dimensions
    _, h, w, c = x.shape
    
    # Channel compression
    avg_pool = tf.reduce_mean(x, axis=-1, keepdims=True)  # [b, h, w, 1]
    max_pool = tf.reduce_max(x, axis=-1, keepdims=True)   # [b, h, w, 1]
    
    # Concatenate pooled features
    concat = tf.concat([avg_pool, max_pool], axis=-1)     # [b, h, w, 2]
    
    # Generate spatial attention map with convolution
    attention_map = layers.Conv2D(1, kernel_size=7, strides=1, padding='same',
                                 activation='sigmoid')(concat)  # [b, h, w, 1]
    
    # Apply attention map to input feature maps
    out = x * attention_map
    
    return out

def channel_attention_module(x, reduction_ratio=16):
    """
    Channel attention module - emphasizes important channels
    
    Parameters:
    -----------
    x : tensor
        Input feature maps
    reduction_ratio : int
        Reduction ratio for channel compression
        
    Returns:
    --------
    out : tensor
        Feature maps with channel attention applied
    """
    # Get input dimensions
    _, _, _, c = x.shape
    
    # Global average pooling
    avg_pool = tf.reduce_mean(x, axis=[1, 2], keepdims=True)  # [b, 1, 1, c]
    
    # Global max pooling
    max_pool = tf.reduce_max(x, axis=[1, 2], keepdims=True)   # [b, 1, 1, c]
    
    # Shared MLP for channel attention
    def shared_mlp(pooled_input):
        # First FC layer with reduction
        fc1 = layers.Conv2D(c // reduction_ratio, kernel_size=1, use_bias=True)(pooled_input)
        fc1 = layers.Activation('relu')(fc1)
        
        # Second FC layer back to original channel dimension
        fc2 = layers.Conv2D(c, kernel_size=1, use_bias=True)(fc1)
        return fc2
    
    # Apply shared MLP to both pooled features
    avg_out = shared_mlp(avg_pool)
    max_out = shared_mlp(max_pool)
    
    # Combine features and apply sigmoid activation
    attention_map = layers.add([avg_out, max_out])
    attention_map = layers.Activation('sigmoid')(attention_map)
    
    # Apply attention map to input feature maps
    out = x * attention_map
    
    return out

def convolutional_block_attention_module(x, reduction_ratio=16):
    """
    Convolutional Block Attention Module (CBAM) - combines channel and spatial attention
    
    Parameters:
    -----------
    x : tensor
        Input feature maps
    reduction_ratio : int
        Reduction ratio for channel attention
        
    Returns:
    --------
    out : tensor
        Feature maps with both channel and spatial attention applied
    """
    # Apply channel attention first
    channel_out = channel_attention_module(x, reduction_ratio)
    
    # Then apply spatial attention
    out = spatial_attention_module(channel_out)
    
    return out

def self_attention_module(x, filters=None):
    """
    Self-attention module for feature maps (similar to non-local blocks)
    
    Parameters:
    -----------
    x : tensor
        Input feature maps
    filters : int, optional
        Number of filters for projection space
        
    Returns:
    --------
    out : tensor
        Self-attention enhanced feature maps
    """
    if filters is None:
        filters = x.shape[-1] // 8
    
    # Get input dimensions
    batch_size = tf.shape(x)[0]
    height = x.shape[1]
    width = x.shape[2]
    num_channels = x.shape[3]
    
    # Query, key, value projections
    query = layers.Conv2D(filters, kernel_size=1)(x)
    key = layers.Conv2D(filters, kernel_size=1)(x)
    value = layers.Conv2D(filters, kernel_size=1)(x)
    
    # Reshape for matrix multiplication
    # Use tf.reshape with dynamic batch size
    query = tf.reshape(query, [batch_size, height * width, filters])
    key = tf.reshape(key, [batch_size, height * width, filters])
    value = tf.reshape(value, [batch_size, height * width, filters])
    
    # Transpose key for dot product
    key = tf.transpose(key, [0, 2, 1])
    
    # Calculate attention map
    attention_map = tf.matmul(query, key)
    attention_map = tf.nn.softmax(attention_map / tf.sqrt(tf.cast(filters, tf.float32)))
    
    # Apply attention weights to values
    context = tf.matmul(attention_map, value)
    context = tf.reshape(context, [batch_size, height, width, filters])
    
    # Project back to original channel dimension
    output = layers.Conv2D(num_channels, kernel_size=1)(context)
    
    # Residual connection
    output = layers.add([output, x])
    
    return output

# ========== Generator Components ==========

def attention_residual_block(x, filters, kernel_size=3, use_attention=True):
    """
    Residual block with attention mechanism for the generator
    
    Parameters:
    -----------
    x : tensor
        Input feature maps
    filters : int
        Number of filters in convolution layers
    kernel_size : int
        Size of the convolutional kernels
    use_attention : bool
        Whether to use attention in this block
        
    Returns:
    --------
    out : tensor
        Output feature maps
    """
    init = RandomNormal(stddev=0.02)
    
    # First convolution
    y = layers.Conv2D(filters, kernel_size=kernel_size, padding='same', 
                      kernel_initializer=init)(x)
    y = layers.BatchNormalization()(y)
    y = layers.LeakyReLU(0.2)(y)
    
    # Second convolution
    y = layers.Conv2D(filters, kernel_size=kernel_size, padding='same', 
                      kernel_initializer=init)(y)
    y = layers.BatchNormalization()(y)
    
    # Apply attention if required
    if use_attention:
        y = convolutional_block_attention_module(y)
    
    # Add skip connection
    out = layers.add([x, y])
    out = layers.LeakyReLU(0.2)(out)
    
    return out

def encoder_block(x, filters, kernel_size=4, batch_norm=True):
    """
    Encoder block for the generator (downsampling)
    
    Parameters:
    -----------
    x : tensor
        Input feature maps
    filters : int
        Number of filters in convolution layers
    kernel_size : int
        Size of the convolutional kernels
    batch_norm : bool
        Whether to apply batch normalization
        
    Returns:
    --------
    out : tensor
        Output feature maps (downsampled)
    """
    init = RandomNormal(stddev=0.02)
    
    # Convolutional layer with stride 2 for downsampling
    out = layers.Conv2D(filters, kernel_size=kernel_size, strides=2, padding='same', 
                      kernel_initializer=init)(x)
    
    # Apply batch normalization if needed
    if batch_norm:
        out = layers.BatchNormalization()(out)
    
    # Activation
    out = layers.LeakyReLU(0.2)(out)
    
    return out

def decoder_block(x, skip_connection, filters, kernel_size=4, dropout=False, use_attention=False):
    """
    Decoder block for the generator (upsampling) with skip connections
    
    Parameters:
    -----------
    x : tensor
        Input feature maps
    skip_connection : tensor
        Skip connection from the encoder
    filters : int
        Number of filters in convolution layers
    kernel_size : int
        Size of the convolutional kernels
    dropout : bool
        Whether to apply dropout
    use_attention : bool
        Whether to use attention for skip connections
        
    Returns:
    --------
    out : tensor
        Output feature maps (upsampled)
    """
    init = RandomNormal(stddev=0.02)
    
    # Transposed convolution for upsampling
    y = layers.Conv2DTranspose(filters, kernel_size=kernel_size, strides=2, padding='same', 
                             kernel_initializer=init)(x)
    
    # Batch normalization
    y = layers.BatchNormalization()(y)
    
    # Dropout if needed
    if dropout:
        y = layers.Dropout(0.5)(y)
    
    # Apply attention to skip connection if needed
    if use_attention and skip_connection is not None:
        skip_connection = convolutional_block_attention_module(skip_connection)
    
    # Concatenate with skip connection if provided
    if skip_connection is not None:
        # Resize to match spatial dimensions if needed
        if y.shape[1] != skip_connection.shape[1] or y.shape[2] != skip_connection.shape[2]:
            y = tf.image.resize(y, [skip_connection.shape[1], skip_connection.shape[2]])
        
        y = layers.Concatenate()([y, skip_connection])
    
    # Activation
    y = layers.LeakyReLU(0.2)(y)
    
    return y

# ========== Generator Model ==========

def build_generator(input_shape, num_attention_blocks=3):
    """
    Build the generator model for cloud removal with attention mechanisms
    
    Parameters:
    -----------
    input_shape : tuple
        Shape of input images (height, width, channels)
    num_attention_blocks : int
        Number of attention residual blocks in the middle of the generator
        
    Returns:
    --------
    model : Model
        Generator model
    """
    init = RandomNormal(stddev=0.02)
    
    # Input layer
    inputs = layers.Input(shape=input_shape)
    
    # Encoder blocks (downsampling)
    # The number of filters will increase as we go deeper
    e1 = layers.Conv2D(64, kernel_size=4, strides=2, padding='same', kernel_initializer=init)(inputs)
    e1 = layers.LeakyReLU(0.2)(e1)
    
    e2 = encoder_block(e1, 128)
    e3 = encoder_block(e2, 256)
    e4 = encoder_block(e3, 512)
    e5 = encoder_block(e4, 512)
    e6 = encoder_block(e5, 512)
    e7 = encoder_block(e6, 512)
    
    # Print shapes for debugging
    print(f"Encoder shapes:")
    print(f"e1: {e1.shape}")
    print(f"e2: {e2.shape}")
    print(f"e3: {e3.shape}")
    print(f"e4: {e4.shape}")
    print(f"e5: {e5.shape}")
    print(f"e6: {e6.shape}")
    print(f"e7: {e7.shape}")
    
    # Bottleneck layer - using stride 1 to preserve spatial dimensions
    bottleneck = layers.Conv2D(512, kernel_size=4, strides=1, padding='same', kernel_initializer=init)(e7)
    bottleneck = layers.BatchNormalization()(bottleneck)
    bottleneck = layers.LeakyReLU(0.2)(bottleneck)
    
    print(f"bottleneck: {bottleneck.shape}")
    
    # Apply multiple attention residual blocks at the bottleneck
    attention_out = bottleneck
    for i in range(num_attention_blocks):
        attention_out = attention_residual_block(attention_out, 512)
        print(f"attention_block_{i}: {attention_out.shape}")
    
    # Add self-attention layer
    # Commenting out for now to avoid errors
    # attention_out = self_attention_module(attention_out)
    
    # Decoder blocks (upsampling) with skip connections
    print(f"Decoder shapes:")
    d1 = decoder_block(attention_out, e7, 512, dropout=True, use_attention=True)
    print(f"d1: {d1.shape}")
    
    d2 = decoder_block(d1, e6, 512, dropout=True, use_attention=True)
    print(f"d2: {d2.shape}")
    
    d3 = decoder_block(d2, e5, 512, dropout=True, use_attention=True)
    print(f"d3: {d3.shape}")
    
    d4 = decoder_block(d3, e4, 512, use_attention=False)
    print(f"d4: {d4.shape}")
    
    d5 = decoder_block(d4, e3, 256, use_attention=False)
    print(f"d5: {d5.shape}")
    
    d6 = decoder_block(d5, e2, 128, use_attention=False)
    print(f"d6: {d6.shape}")
    
    d7 = decoder_block(d6, e1, 64, use_attention=False)
    print(f"d7: {d7.shape}")
    
    # Output layer
    output_img = layers.Conv2DTranspose(input_shape[2], kernel_size=4, strides=2, padding='same', 
                                     activation='tanh', kernel_initializer=init)(d7)
    print(f"output: {output_img.shape}")
    
    # Create model
    model = Model(inputs=inputs, outputs=output_img, name='generator')
    
    return model

# ========== Discriminator Components ==========

def discriminator_block(x, filters, kernel_size=4, batch_norm=True, stride=2):
    """
    Basic building block for the discriminator
    
    Parameters:
    -----------
    x : tensor
        Input feature maps
    filters : int
        Number of filters in convolution layers
    kernel_size : int
        Size of the convolutional kernels
    batch_norm : bool
        Whether to apply batch normalization
    stride : int
        Stride value for downsampling
        
    Returns:
    --------
    out : tensor
        Output feature maps
    """
    init = RandomNormal(stddev=0.02)
    
    # Convolutional layer
    out = layers.Conv2D(filters, kernel_size=kernel_size, strides=stride, padding='same', 
                      kernel_initializer=init)(x)
    
    # Apply batch normalization if needed
    if batch_norm:
        out = layers.BatchNormalization()(out)
    
    # Activation
    out = layers.LeakyReLU(0.2)(out)
    
    return out

# ========== Discriminator Model ==========

def build_discriminator(input_shape, target_shape):
    """
    Build the discriminator model with attention
    
    Parameters:
    -----------
    input_shape : tuple
        Shape of input images (cloudy images)
    target_shape : tuple
        Shape of target images (clean images)
        
    Returns:
    --------
    model : Model
        Discriminator model
    """
    init = RandomNormal(stddev=0.02)
    
    # Input layers for both source (cloudy) and target (clean) images
    input_img = layers.Input(shape=input_shape)
    target_img = layers.Input(shape=target_shape)
    
    # Concatenate input and target images
    combined = layers.Concatenate()([input_img, target_img])
    
    # C64
    d = layers.Conv2D(64, kernel_size=4, strides=2, padding='same', kernel_initializer=init)(combined)
    d = layers.LeakyReLU(0.2)(d)
    print(f"Discriminator C64: {d.shape}")
    
    # C128
    d = discriminator_block(d, 128)
    print(f"Discriminator C128: {d.shape}")
    
    # Add attention after some downsample layers
    d = convolutional_block_attention_module(d)
    print(f"Discriminator CBAM: {d.shape}")
    
    # C256
    d = discriminator_block(d, 256)
    print(f"Discriminator C256: {d.shape}")
    
    # C512 with stride 1
    d = discriminator_block(d, 512, stride=1)
    print(f"Discriminator C512: {d.shape}")
    
    # Final classification layer
    output = layers.Conv2D(1, kernel_size=4, strides=1, padding='same', kernel_initializer=init)(d)
    print(f"Discriminator output: {output.shape}")
    
    # Create model
    model = Model(inputs=[input_img, target_img], outputs=output, name='discriminator')
    
    return model

# ========== Attention GAN Model ==========

class AttentionGAN:
    # Alternative approach: Use modern optimizer but correctly build it
    # This requires more changes to the AttentionGAN class

    def __init__(self, input_shape, target_shape=None, lambda_l1=100, lambda_perceptual=10):
    
        self.input_shape = input_shape
        self.target_shape = target_shape if target_shape is not None else input_shape
        self.lambda_l1 = lambda_l1
        self.lambda_perceptual = lambda_perceptual
    
        # Initialize optimizer - use the legacy optimizer to avoid building issues
        self.optimizer = optimizers.legacy.Adam(learning_rate=0.0002, beta_1=0.5)
    
        # Build the models
        print("\nBuilding generator...")
        self.generator = self.build_generator()
    
        print("\nBuilding discriminator...")
        self.discriminator = self.build_discriminator()
        
        # Compile the discriminator
        self.discriminator.compile(
            loss='binary_crossentropy',
            optimizer=self.optimizer,
            metrics=['accuracy']
        )
    
        # For the combined model, only train the generator
        self.discriminator.trainable = False
    
        # Build and compile the combined model
        print("\nBuilding combined model...")
        self.combined = self.build_combined_model()
        self.combined.compile(
            loss=['binary_crossentropy', 'mae'],
            loss_weights=[1, self.lambda_l1],
            optimizer=self.optimizer
         )
    
    def build_generator(self):
        """Build and return the generator model"""
        return build_generator(self.input_shape)
    
    def build_discriminator(self):
        """Build and return the discriminator model"""
        return build_discriminator(self.input_shape, self.target_shape)
    
    def build_combined_model(self):
        """Build the combined model (generator + discriminator)"""
        # Input layer
        img_A = layers.Input(shape=self.input_shape)
        
        # Generate fake images
        fake_B = self.generator(img_A)
        
        # Discriminator takes both real input and fake output
        valid = self.discriminator([img_A, fake_B])
        
        # Combined model outputs validity and fake_B (for L1 loss)
        return Model(inputs=img_A, outputs=[valid, fake_B])
    
    def train_step(self, real_A, real_B, batch_size):
        """
        Perform one training step
        
        Parameters:
        -----------
        real_A : ndarray
            Batch of cloudy images
        real_B : ndarray
            Batch of clear images
        batch_size : int
            Batch size
            
        Returns:
        --------
        d_loss : tuple
            Discriminator loss
        g_loss : tuple
            Generator loss
        """
        # Adversarial ground truths
        valid = np.ones((batch_size,) + self.discriminator.output_shape[1:])
        fake = np.zeros((batch_size,) + self.discriminator.output_shape[1:])
        
        # Generate fake images
        fake_B = self.generator.predict(real_A)
        
        # Train the discriminator
        d_loss_real = self.discriminator.train_on_batch([real_A, real_B], valid)
        d_loss_fake = self.discriminator.train_on_batch([real_A, fake_B], fake)
        d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
        
        # Train the generator
        g_loss = self.combined.train_on_batch(real_A, [valid, real_B])
        
        return d_loss, g_loss
    
    def train(self, data_dir, epochs, batch_size=1, sample_interval=50, checkpoint_interval=10):
        """
        Train the Attention GAN
        
        Parameters:
        -----------
        data_dir : str
            Directory containing training data
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size
        sample_interval : int
            Interval between image sampling
        checkpoint_interval : int
            Interval between model checkpoints
        """
        start_time = datetime.now()
        
        # Create output directories
        os.makedirs('samples', exist_ok=True)
        os.makedirs('checkpoints', exist_ok=True)
        
        # Load training data
        clean_data_path = os.path.join(data_dir, 'clean_patches.npy')
        cloudy_data_path = os.path.join(data_dir, 'cloudy_patches.npy')
        
        clean_patches = np.load(clean_data_path)
        cloudy_patches = np.load(cloudy_data_path)
        
        # Normalize to [-1, 1]
        clean_patches = (clean_patches * 2) - 1
        cloudy_patches = (cloudy_patches * 2) - 1
        
        print(f"Training on {len(clean_patches)} samples")
        
        # Calculate number of batches
        batch_count = len(clean_patches) // batch_size
        
        # Train the model
        for epoch in range(epochs):
            for batch_i in range(batch_count):
                # Get batch indices
                idx = np.random.randint(0, clean_patches.shape[0], batch_size)
                
                # Get batch images
                real_A = cloudy_patches[idx]
                real_B = clean_patches[idx]
                
                # Train on batch
                d_loss, g_loss = self.train_step(real_A, real_B, batch_size)
                
                # Print progress
                print(f"[Epoch {epoch+1}/{epochs}] [Batch {batch_i+1}/{batch_count}] "
                      f"[D loss: {d_loss[0]:.4f}, acc: {100*d_loss[1]:.2f}%] "
                      f"[G loss: {g_loss[0]:.4f}, L1: {g_loss[1]:.4f}]")
                
                # If at sample interval sample and save generated images
                if batch_i % sample_interval == 0:
                    self.sample_images(epoch, batch_i, clean_patches, cloudy_patches)
            
            # Save checkpoints at specified intervals
            if checkpoint_interval > 0 and (epoch + 1) % checkpoint_interval == 0:
                self.save_models(epoch + 1)
        
        # Calculate and print total training time
        training_time = datetime.now() - start_time
        print(f"Training completed in {training_time}")
    
    def sample_images(self, epoch, batch_i, clean_patches, cloudy_patches, num_samples=3):
        """
        Generate and save sample images during training
        
        Parameters:
        -----------
        epoch : int
            Current epoch
        batch_i : int
            Current batch index
        clean_patches : ndarray
            Clean image patches
        cloudy_patches : ndarray
            Cloudy image patches
        num_samples : int
            Number of samples to generate
        """
        # Select random samples
        idx = np.random.randint(0, clean_patches.shape[0], num_samples)
        cloudy_imgs = cloudy_patches[idx]
        clean_imgs = clean_patches[idx]
        
        # Generate predictions
        gen_imgs = self.generator.predict(cloudy_imgs)
        
        # Rescale images from [-1, 1] to [0, 1]
        cloudy_imgs = (cloudy_imgs + 1) / 2
        clean_imgs = (clean_imgs + 1) / 2
        gen_imgs = (gen_imgs + 1) / 2
        
        # Plot the results
        fig, axs = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
        
        # Select RGB-like bands for visualization (adjust for your data)
        rgb_bands = (29, 20, 12)  # Based on your code's default values
        
        for i in range(num_samples):
            # Display cloudy image
            if cloudy_imgs.shape[3] > 3:  # If hyperspectral, convert to RGB
                cloudy_rgb = np.stack([
                    cloudy_imgs[i, :, :, rgb_bands[0]],
                    cloudy_imgs[i, :, :, rgb_bands[1]],
                    cloudy_imgs[i, :, :, rgb_bands[2]]
                ], axis=-1)
                axs[i, 0].imshow(cloudy_rgb)
            else:
                axs[i, 0].imshow(cloudy_imgs[i])
            axs[i, 0].set_title("Cloudy")
            axs[i, 0].axis('off')
            
            # Display generated image
            if gen_imgs.shape[3] > 3:
                gen_rgb = np.stack([
                    gen_imgs[i, :, :, rgb_bands[0]],
                    gen_imgs[i, :, :, rgb_bands[1]],
                    gen_imgs[i, :, :, rgb_bands[2]]
                ], axis=-1)
                axs[i, 1].imshow(gen_rgb)
            else:
                axs[i, 1].imshow(gen_imgs[i])
            axs[i, 1].set_title("Generated")
            axs[i, 1].axis('off')
            
            # Display clean image
            if clean_imgs.shape[3] > 3:
                clean_rgb = np.stack([
                    clean_imgs[i, :, :, rgb_bands[0]],
                    clean_imgs[i, :, :, rgb_bands[1]],
                    clean_imgs[i, :, :, rgb_bands[2]]
                ], axis=-1)
                axs[i, 2].imshow(clean_rgb)
            else:
                axs[i, 2].imshow(clean_imgs[i])
            axs[i, 2].set_title("Ground Truth")
            axs[i, 2].axis('off')
        
        # Save the figure
        os.makedirs('samples', exist_ok=True)
        fig.savefig(f"samples/epoch_{epoch+1}_batch_{batch_i+1}.png")
        plt.close()
    
    def save_models(self, epoch, output_dir=None):
        """
        Save model checkpoints
        
        Parameters:
        -----------
        epoch : int
            Current epoch
        output_dir : str, optional
            Directory to save models (defaults to 'checkpoints')
        """
        # Use specified output directory or default to 'checkpoints'
        if output_dir is None:
            output_dir = 'checkpoints'
        
        # Ensure directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        # Save generator
        generator_path = os.path.join(output_dir, f"generator_epoch_{epoch}.h5")
        self.generator.save(generator_path)
        
        # Save discriminator
        discriminator_path = os.path.join(output_dir, f"discriminator_epoch_{epoch}.h5")
        self.discriminator.save(discriminator_path)
        
        print(f"Models saved at epoch {epoch} to {output_dir}")
    
    def load_models(self, generator_path, discriminator_path):
        """
        Load saved models
        
        Parameters:
        -----------
        generator_path : str
            Path to saved generator model
        discriminator_path : str
            Path to saved discriminator model
        """
        # Load generator
        self.generator = tf.keras.models.load_model(generator_path)
        
        # Load discriminator
        self.discriminator = tf.keras.models.load_model(discriminator_path)
        
        # Rebuild combined model
        self.combined = self.build_combined_model()
        self.combined.compile(
            loss=['binary_crossentropy', 'mae'],
            loss_weights=[1, self.lambda_l1],
            optimizer=self.optimizer
        )
        
        print("Models loaded successfully")
    
    def predict(self, cloudy_data):
        """
        Generate clean images from cloudy input
        
        Parameters:
        -----------
        cloudy_data : ndarray
            Cloudy hyperspectral data
            
        Returns:
        --------
        clean_data : ndarray
            Generated clean hyperspectral data
        """
        # Ensure data is in correct range [-1, 1]
        if cloudy_data.max() > 1.0:
            cloudy_data = cloudy_data / cloudy_data.max()
        
        if cloudy_data.max() <= 1.0 and cloudy_data.min() >= 0.0:
            # Convert from [0, 1] to [-1, 1]
            cloudy_data = (cloudy_data * 2) - 1
        
        # Generate predictions
        clean_data = self.generator.predict(cloudy_data)
        
        clean_data = (clean_data + 1) / 2
        
        return clean_data
    
    def print_model_summary(self):
        """
        Print a summary of the generator and discriminator models
        """
        print("\n===== GENERATOR MODEL SUMMARY =====")
        self.generator.summary()
        
        print("\n===== DISCRIMINATOR MODEL SUMMARY =====")
        self.discriminator.summary()
        
        print("\n===== COMBINED MODEL SUMMARY =====")
        self.combined.summary()
        
        # Print parameter counts
        g_count = self.generator.count_params()
        d_count = self.discriminator.count_params()
        
        print(f"\nTotal Generator parameters: {g_count:,}")
        print(f"Total Discriminator parameters: {d_count:,}")
        print(f"Total model parameters: {g_count + d_count:,}")

# ========== Example Usage ==========
def extract_paths_from_code():
    """
    Extract relevant paths from the provided code
    
    Returns:
    --------
    paths : dict
        Dictionary with extracted paths
    """
    paths = {
        'data_path_2013': "/IBMSTORAGE/users/bair07/gen_ai/Houston/Houston13.mat",
        'gt_path_2013': "/IBMSTORAGE/users/bair07/gen_ai/Houston/Houston13_7gt.mat",
        'data_path_2018': "/IBMSTORAGE/users/bair07/gen_ai/Houston/Houston18.mat",
        'gt_path_2018': "/IBMSTORAGE/users/bair07/gen_ai/Houston/Houston18_7gt.mat",
        'output_dir_2013': "/IBMSTORAGE/users/bair07/gen_ai/cloud/processed/Houston13",
        'output_dir_2018': "/IBMSTORAGE/users/bair07/gen_ai/cloud/processed/Houston18"
    }
    return paths

def main():
    # Extract paths
    paths = extract_paths_from_code()
    
    # Set directories for training data
    training_data_dir = os.path.join(paths['output_dir_2013'], 'training_patches')
    
    # Set a fixed input shape for building the model
    # Use a smaller input shape for testing to avoid memory issues
    input_shape = (128, 128, 144)  # (height, width, channels)
    
    print(f"Building model with input shape: {input_shape}")
    
    # Create the Attention GAN model
    model = AttentionGAN(input_shape)
    
    # Print detailed model summaries
    model.print_model_summary()
    
    print("\nModel initialized successfully. Ready for training.")
    print("To train the model, uncomment the training line in the main function.")
    # Uncomment to train the model:
    # model.train(training_data_dir, epochs=200, batch_size=4, sample_interval=50)

if __name__ == "__main__":
    # Set memory growth to avoid OOM errors
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        for device in physical_devices:
            tf.config.experimental.set_memory_growth(device, True)
        print(f"Found {len(physical_devices)} GPU(s). Memory growth enabled.")
    else:
        print("No GPU found. Using CPU.")
    
    # Run the main function
    main()