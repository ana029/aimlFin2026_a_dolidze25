# cnn_model.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Import synthetic data generator
from data_generation import generate_synthetic_network_data

# -----------------------------
# 1️⃣ Generate synthetic dataset
# -----------------------------
print("Generating synthetic network traffic data...")
X, y = generate_synthetic_network_data(n_samples=1000, img_size=28)

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# -----------------------------
# 2️⃣ CNN Model (Functional API)
# -----------------------------
inputs = keras.Input(shape=(28, 28, 1))

# Conv Block 1
x = layers.Conv2D(32, (3,3), padding='same', activation='relu')(inputs)
x = layers.MaxPooling2D((2,2))(x)
x = layers.BatchNormalization()(x)
# Dropout after BatchNorm
x = layers.Dropout(0.25)(x)

# Conv Block 2
x = layers.Conv2D(64, (3,3), padding='same', activation='relu')(x)
x = layers.MaxPooling2D((2,2))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.25)(x)

# Conv Block 3
x = layers.Conv2D(128, (3,3), padding='same', activation='relu')(x)
x = layers.MaxPooling2D((2,2))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.4)(x)

# Flatten + Dense layers
x = layers.Flatten()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(64, activation='relu')(x)
x = layers.Dropout(0.3)(x)

# Output
outputs = layers.Dense(2, activation='softmax')(x)

model = keras.Model(inputs=inputs, outputs=outputs)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
)

model.summary()

# -----------------------------
# 3️⃣ Callbacks
# -----------------------------
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1)

# -----------------------------
# 4️⃣ Train the model
# -----------------------------
print("\nTraining CNN model...")
history = model.fit(
    X_train, y_train,
    batch_size=32,
    epochs=50,
    validation_split=0.2,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# -----------------------------
# 5️⃣ Evaluate on test set
# -----------------------------
print("\nEvaluating model on test set...")
test_loss, test_accuracy, test_precision, test_recall = model.evaluate(X_test, y_test, verbose=0)
f1_score = 2 * (test_precision * test_recall) / (test_precision + test_recall + 1e-7)
print(f"\nTest Results:")
print(f"  Loss: {test_loss:.4f}")
print(f"  Accuracy: {test_accuracy:.4f}")
print(f"  Precision: {test_precision:.4f}")
print(f"  Recall: {test_recall:.4f}")
print(f"  F1-Score: {f1_score:.4f}")

# Classification report
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Normal Traffic', 'Attack Traffic']))

# -----------------------------
# 6️⃣ Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal','Attack'], yticklabels=['Normal','Attack'])
plt.title('Confusion Matrix - Network Intrusion Detection', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
print("\nConfusion matrix saved as 'confusion_matrix.png'")

# -----------------------------
# 7️⃣ Training history plots
# -----------------------------
fig, axes = plt.subplots(1,2,figsize=(14,5))

# Accuracy
axes[0].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
axes[0].set_title('Model Accuracy Over Epochs', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Epoch', fontsize=11)
axes[0].set_ylabel('Accuracy', fontsize=11)
axes[0].legend(loc='lower right')
axes[0].grid(True, alpha=0.3)

# Loss
axes[1].plot(history.history['loss'], label='Training Loss', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
axes[1].set_title('Model Loss Over Epochs', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Epoch', fontsize=11)
axes[1].set_ylabel('Loss', fontsize=11)
axes[1].legend(loc='upper right')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
print("Training history saved as 'training_history.png'")

# -----------------------------
# 8️⃣ Save model
# -----------------------------
model.save('network_intrusion_detection_cnn.h5')
print("\nModel saved as 'network_intrusion_detection_cnn.h5'")
