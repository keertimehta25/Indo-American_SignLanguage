#!/usr/bin/env python3
"""Train separate gesture recognition model"""

import numpy as np
import json
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

print("="*60)
print("GESTURE MODEL TRAINING")
print("="*60)

# Load extracted features
print("\nLoading features...")
data = np.load('gesture_features.npz')
X = data['features']
y = data['labels']

with open('gesture_class_names.json', 'r') as f:
    class_names = json.load(f)

print(f"✅ Loaded: {len(X)} samples, {len(class_names)} classes")
print(f"Classes: {class_names}")

# Normalize features
print("\nNormalizing features...")
X = X.astype('float32')
X_mean = np.mean(X, axis=0)
X_std = np.std(X, axis=0)
X_std[X_std == 0] = 1  # Avoid division by zero
X_normalized = (X - X_mean) / X_std

# Split dataset
print("\nSplitting dataset...")
X_train, X_temp, y_train, y_temp = train_test_split(
    X_normalized, y, test_size=0.3, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

# Create model
print("\nBuilding model...")
model = models.Sequential([
    layers.Input(shape=(126,)),
    
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.2),
    
    layers.Dense(len(class_names), activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Train
print("\nTraining model...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=16,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            patience=15, 
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            factor=0.5, 
            patience=8,
            verbose=1
        )
    ],
    verbose=1
)

# Evaluate
print("\n" + "="*60)
print("EVALUATION")
print("="*60)

test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\n🎯 Test Accuracy: {test_acc:.4f}")
print(f"📉 Test Loss: {test_loss:.4f}")

# Predictions
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

from sklearn.metrics import classification_report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_classes, target_names=class_names))

# Plot training history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history.history['accuracy'], label='Train')
ax1.plot(history.history['val_accuracy'], label='Validation')
ax1.set_title('Model Accuracy')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()

ax2.plot(history.history['loss'], label='Train')
ax2.plot(history.history['val_loss'], label='Validation')
ax2.set_title('Model Loss')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()

plt.tight_layout()
plt.savefig('gesture_training_history.png')
print("\n📊 Training plot saved: gesture_training_history.png")

# Save model and parameters
print("\n" + "="*60)
print("SAVING MODEL")
print("="*60)

# Create models directory
import os
os.makedirs('models', exist_ok=True)

# Save gesture model
model.save('models/gesture_model.h5')
print("✅ Saved: models/gesture_model.h5")

# Save preprocessing params
gesture_preprocessing = {
    'mean': X_mean.tolist(),
    'std': X_std.tolist(),
    'input_dim': 126
}

with open('models/gesture_preprocessing_params.json', 'w') as f:
    json.dump(gesture_preprocessing, f)
print("✅ Saved: models/gesture_preprocessing_params.json")

# Save class names
with open('models/gesture_class_names.json', 'w') as f:
    json.dump(class_names, f)
print("✅ Saved: models/gesture_class_names.json")

# Save training info
training_info = {
    'test_accuracy': float(test_acc),
    'test_loss': float(test_loss),
    'num_classes': len(class_names),
    'total_samples': len(X),
    'train_samples': len(X_train),
    'val_samples': len(X_val),
    'test_samples': len(X_test)
}

with open('models/gesture_training_info.json', 'w') as f:
    json.dump(training_info, f, indent=2)
print("✅ Saved: models/gesture_training_info.json")

print("\n🎉 Gesture model training complete!")
print(f"📁 All files in models/ directory")
print("\nNext step: Run test_enhanced.py with both models")