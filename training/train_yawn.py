import os
import sys
import cv2
import numpy as np

# Check TensorFlow availability
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
    HAS_TF = True
except ImportError:
    HAS_TF = False

from sklearn.model_selection import train_test_split

def generate_synthetic_yawn_data(num_samples_per_class=500):
    """
    Generates synthetic 64x64 mouth images (Yawning vs Not Yawning) for training.
    - Yawning: Large vertical dark ellipse representing the open mouth cavity.
    - Not Yawning: A thin horizontal line or small horizontal ellipse representing closed or resting lips.
    """
    print("Generating synthetic yawn dataset for training...")
    images = []
    labels = []
    
    # Class 0: Not Yawning, Class 1: Yawning
    for i in range(num_samples_per_class * 2):
        # Create black canvas
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        
        # Determine class
        is_yawning = i >= num_samples_per_class
        label = 1 if is_yawning else 0
        
        # Add random skin tone background
        bg_r = np.random.randint(180, 240)
        bg_g = np.random.randint(140, 190)
        bg_b = np.random.randint(110, 160)
        img[:, :] = [bg_b, bg_g, bg_r] # BGR format
        
        # Random scale, center
        center_x = 32 + np.random.randint(-3, 4)
        center_y = 32 + np.random.randint(-3, 4)
        
        if is_yawning:
            # Draw wide open mouth (dark ellipse representing open mouth cavity)
            axes_x = np.random.randint(8, 14)
            axes_y = np.random.randint(16, 24)
            # Draw inner mouth cavity (dark red/black)
            cv2.ellipse(img, (center_x, center_y), (axes_x, axes_y), 0, 0, 360, (20, 20, 40), -1)
            
            # Add teeth (small white details at top/bottom of the cavity)
            if np.random.rand() > 0.3:
                # Top teeth
                cv2.rectangle(img, (center_x - 6, center_y - axes_y + 2), (center_x + 6, center_y - axes_y + 6), (240, 240, 245), -1)
                # Bottom teeth
                cv2.rectangle(img, (center_x - 5, center_y + axes_y - 6), (center_x + 5, center_y + axes_y - 2), (240, 240, 245), -1)
                
            # Draw outer lips outline (reddish pink)
            cv2.ellipse(img, (center_x, center_y), (axes_x + 2, axes_y + 2), 0, 0, 360, (60, 60, 180), 2)
        else:
            # Draw normal closed or slightly parted lips (horizontal ellipse)
            axes_x = np.random.randint(12, 18)
            axes_y = np.random.randint(2, 6)
            
            # Slightly parted mouth
            cv2.ellipse(img, (center_x, center_y), (axes_x, axes_y), 0, 0, 360, (40, 45, 90), -1)
            # Outer lips outline (reddish pink)
            cv2.ellipse(img, (center_x, center_y), (axes_x + 2, axes_y + 2), 0, 0, 360, (65, 70, 190), 2)
            # Center dividing line
            cv2.line(img, (center_x - axes_x, center_y), (center_x + axes_x, center_y), (30, 30, 70), 1)
            
        # Add gaussian noise
        noise = np.random.normal(0, 10, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        
        # Apply random rotation and scale
        angle = np.random.randint(-10, 11)
        scale = np.random.uniform(0.92, 1.08)
        rot_matrix = cv2.getRotationMatrix2D((32, 32), angle, scale)
        img = cv2.warpAffine(img, rot_matrix, (64, 64), borderValue=(bg_b, bg_g, bg_r))
        
        images.append(img)
        labels.append(label)
        
    return np.array(images, dtype=np.float32) / 255.0, np.array(labels, dtype=np.int32)

def build_model():
    """
    Builds the CNN model architecture.
    """
    model = Sequential([
        Input(shape=(64, 64, 3)),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')  # Output close to 1: Yawning, close to 0: Normal
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

def main():
    # Check for TensorFlow
    if not HAS_TF:
        print("\n" + "="*60)
        print("ERROR: TensorFlow is not installed or not compatible.")
        print("TensorFlow does not yet support Python 3.14.")
        print("The system runs in Geometric Mode (EAR/MAR) which")
        print("does not require trained CNN models and is fully functional.")
        print("To use CNN mode, install Python 3.11 and TensorFlow 2.x.")
        print("="*60 + "\n")
        sys.exit(1)

    # Setup directories
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(base_dir, 'dataset')
    yawn_dir = os.path.join(dataset_dir, 'yawn')
    no_yawn_dir = os.path.join(dataset_dir, 'no_yawn')
    models_dir = os.path.join(base_dir, 'models')
    
    os.makedirs(yawn_dir, exist_ok=True)
    os.makedirs(no_yawn_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    # Check if we have actual images in dataset folders
    yawn_images = [f for f in os.listdir(yawn_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    no_yawn_images = [f for f in os.listdir(no_yawn_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    x, y = None, None
    if len(yawn_images) >= 50 and len(no_yawn_images) >= 50:
        print(f"Found existing dataset: {len(yawn_images)} yawn images, {len(no_yawn_images)} no_yawn images.")
        images = []
        labels = []
        
        # Load No Yawn (Label 0)
        for img_name in no_yawn_images:
            img_path = os.path.join(no_yawn_dir, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (64, 64))
                images.append(img)
                labels.append(0)
                
        # Load Yawn (Label 1)
        for img_name in yawn_images:
            img_path = os.path.join(yawn_dir, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (64, 64))
                images.append(img)
                labels.append(1)
                
        x = np.array(images, dtype=np.float32) / 255.0
        y = np.array(labels, dtype=np.int32)
    else:
        # Generate synthetic data
        x, y = generate_synthetic_yawn_data(500)
        # Save a few synthetic samples to directories for reference
        for idx in range(10):
            cv2.imwrite(os.path.join(no_yawn_dir, f"synth_normal_{idx}.jpg"), (x[idx] * 255.0).astype(np.uint8))
            cv2.imwrite(os.path.join(yawn_dir, f"synth_yawn_{idx}.jpg"), (x[500 + idx] * 255.0).astype(np.uint8))
            
    # Train-test split
    x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2, random_state=42)
    
    # Train CNN
    model = build_model()
    model.summary()
    
    print("Starting Yawn CNN model training...")
    model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=8,
        batch_size=32
    )
    
    # Save model
    model_path = os.path.join(models_dir, 'yawn_model.h5')
    model.save(model_path)
    print(f"Model saved successfully to: {model_path}")

if __name__ == '__main__':
    main()
