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

def generate_synthetic_eye_data(num_samples_per_class=500):
    """
    Generates synthetic 64x64 eye images (Open vs Closed) for training when no dataset is present.
    - Open eye: Ellipse with a dark circle inside (pupil).
    - Closed eye: Horizontal line or thin arc.
    """
    print("Generating synthetic eye dataset for training...")
    images = []
    labels = []
    
    # Class 0: Closed Eye, Class 1: Open Eye
    for i in range(num_samples_per_class * 2):
        # Create black canvas
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        
        # Determine class
        is_open = i >= num_samples_per_class
        label = 1 if is_open else 0
        
        # Add random background illumination (dark skin tones or ambient gray)
        bg_val = np.random.randint(20, 60)
        img[:, :] = [bg_val, bg_val, bg_val]
        
        # Random scale, center, rotation
        center_x = 32 + np.random.randint(-4, 5)
        center_y = 32 + np.random.randint(-4, 5)
        
        if is_open:
            # Draw eye outline (white/light gray)
            axes_x = np.random.randint(18, 24)
            axes_y = np.random.randint(10, 16)
            cv2.ellipse(img, (center_x, center_y), (axes_x, axes_y), 0, 0, 360, (180, 200, 220), -1)
            
            # Draw iris (colored circle)
            iris_radius = np.random.randint(6, 9)
            iris_color = (np.random.randint(80, 150), np.random.randint(50, 100), np.random.randint(30, 80))
            cv2.circle(img, (center_x, center_y), iris_radius, iris_color, -1)
            
            # Draw pupil (black circle)
            pupil_radius = np.random.randint(3, 5)
            cv2.circle(img, (center_x, center_y), pupil_radius, (0, 0, 0), -1)
        else:
            # Draw closed eye (arc or straight line)
            axes_x = np.random.randint(18, 24)
            thickness = np.random.randint(2, 5)
            # Draw a curved horizontal line
            cv2.ellipse(img, (center_x, center_y - 4), (axes_x, 6), 0, 0, 180, (180, 200, 220), thickness)
            
        # Add gaussian noise
        noise = np.random.normal(0, 12, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        
        # Apply random rotation and scale
        angle = np.random.randint(-15, 16)
        scale = np.random.uniform(0.9, 1.1)
        rot_matrix = cv2.getRotationMatrix2D((32, 32), angle, scale)
        img = cv2.warpAffine(img, rot_matrix, (64, 64), borderValue=(bg_val, bg_val, bg_val))
        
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
        Dense(1, activation='sigmoid')  # Output close to 1: Open, close to 0: Closed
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
        print("The system will run in Geometric Mode (EAR/MAR) which")
        print("does not require trained CNN models and is fully functional.")
        print("To use CNN mode, install Python 3.11 and TensorFlow 2.x.")
        print("="*60 + "\n")
        sys.exit(1)
    
    # Setup directories
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(base_dir, 'dataset')
    open_eye_dir = os.path.join(dataset_dir, 'open_eye')
    closed_eye_dir = os.path.join(dataset_dir, 'closed_eye')
    models_dir = os.path.join(base_dir, 'models')
    
    os.makedirs(open_eye_dir, exist_ok=True)
    os.makedirs(closed_eye_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    # Check if we have actual images in dataset folders
    open_images = [f for f in os.listdir(open_eye_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    closed_images = [f for f in os.listdir(closed_eye_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    x, y = None, None
    if len(open_images) >= 50 and len(closed_images) >= 50:
        print(f"Found existing dataset: {len(open_images)} open eye images, {len(closed_images)} closed eye images.")
        images = []
        labels = []
        
        # Load Closed Eyes (Label 0)
        for img_name in closed_images:
            img_path = os.path.join(closed_eye_dir, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (64, 64))
                images.append(img)
                labels.append(0)
                
        # Load Open Eyes (Label 1)
        for img_name in open_images:
            img_path = os.path.join(open_eye_dir, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (64, 64))
                images.append(img)
                labels.append(1)
                
        x = np.array(images, dtype=np.float32) / 255.0
        y = np.array(labels, dtype=np.int32)
    else:
        # Generate synthetic data
        x, y = generate_synthetic_eye_data(500)
        # Save a few synthetic samples to directories for reference
        for idx in range(10):
            cv2.imwrite(os.path.join(closed_eye_dir, f"synth_closed_{idx}.jpg"), (x[idx] * 255.0).astype(np.uint8))
            cv2.imwrite(os.path.join(open_eye_dir, f"synth_open_{idx}.jpg"), (x[500 + idx] * 255.0).astype(np.uint8))
            
    # Train-test split
    x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2, random_state=42)
    
    # Train CNN
    model = build_model()
    model.summary()
    
    print("Starting Eye CNN model training...")
    model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=8,
        batch_size=32
    )
    
    # Save model
    model_path = os.path.join(models_dir, 'eye_model.h5')
    model.save(model_path)
    print(f"Model saved successfully to: {model_path}")

if __name__ == '__main__':
    main()
