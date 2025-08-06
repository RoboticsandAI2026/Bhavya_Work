import numpy as np
from defo_model import HyperionCNN  # Make sure your model class is saved in this file
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.callbacks import ModelCheckpoint
import os
import matplotlib.pyplot as plt

# === Load data ===
data_path = "/IBMSTORAGE/users/bair07/gen_ai/EO1H1440532009333110KE/process/"

X_train = np.load(os.path.join(data_path, "X_train.npy"))
y_train = np.load(os.path.join(data_path, "y_train.npy"))
X_val   = np.load(os.path.join(data_path, "X_val.npy"))
y_val   = np.load(os.path.join(data_path, "y_val.npy"))
X_test  = np.load(os.path.join(data_path, "X_test.npy"))
y_test  = np.load(os.path.join(data_path, "y_test.npy"))

print("✅ Data loaded")
print(f"Train samples: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")

# === Model config ===
config = {
    'input_shape': (32, 32, 6),
    'num_classes': 2,
    'learning_rate': 1e-4,
    'weight_decay': 1e-4,
    'dropout_rate': 0.3,
    'batch_size': 32,
    'epochs': 50,
    'model_dir': '/IBMSTORAGE/users/bair07/gen_ai/deforestation_model/',
    'results_dir': '/IBMSTORAGE/users/bair07/gen_ai/deforestation_results/'
}

# === Initialize and build model ===
cnn = HyperionCNN(config)
model = cnn.model

# === Callbacks ===
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6),
    ModelCheckpoint(
    filepath=os.path.join(config['model_dir'], 'best_model.h5'),
    save_best_only=True,
    monitor='val_loss',
    mode='min',
    save_format='h5'  # ? Enforce backward-compatible format
)

]

# === Train model ===
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=config['batch_size'],
    epochs=config['epochs'],
    callbacks=callbacks,
    shuffle=True,
    verbose=1
)

# === Save final model ===
cnn.save_model('final_model.keras')

# === Evaluate on test data ===
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\n🧪 Test Accuracy: {test_acc:.4f} | Test Loss: {test_loss:.4f}")

# === Plot training history ===
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Accuracy')
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(config['results_dir'], 'training_plot.png'))
print(f"📊 Training plot saved to {config['results_dir']}/training_plot.png")

