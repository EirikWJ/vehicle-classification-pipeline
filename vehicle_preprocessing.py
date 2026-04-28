import os
import cv2
import numpy as np
import pandas as pd
import random

from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import albumentations as A

import tensorflow as tf

def read_dir(data_dir):
    images = []
    labels = []

    for label in os.listdir(data_dir):
        label_dir = os.path.join(data_dir, label)

        for img_elem in os.listdir(label_dir):
            img_path = os.path.join(label_dir, img_elem)
            image = cv2.imread(img_path)
            images.append(image)
            labels.append(label)
    
    df = pd.DataFrame({"image": images, "label": labels})

    return df

def standardize(image):
    resized_image = cv2.resize(image, (128, 128))
    grayscaled_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2GRAY)
    return grayscaled_image

# Augmentation for GRAYSCALE images
augment_train = A.Compose([
    A.GaussianBlur(blur_limit=(3, 7), p=0.4),
    A.RandomBrightnessContrast(p=0.4),
    A.Rotate(limit=15, p=0.5),  # Reduced from 90 - cars are usually upright
    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=10, p=0.4),
])

def preprocess_dataset(data_dir, flatten):
    df = read_dir(data_dir)
    
    # Only standardize, NO augmentation yet
    preprocessed_images = [standardize(image) for image in df['image']]
    labels = df['label'].tolist()
    
    # Encode labels
    le = LabelEncoder()
    encoded_labels = le.fit_transform(labels)
    
    # Split FIRST, then augment only training data
    X_train, X_test, y_train, y_test = train_test_split(
        preprocessed_images, 
        encoded_labels, 
        test_size=0.3, 
        random_state=42,
        stratify=encoded_labels  # Keep class balance
    )
    
    # Convert to numpy and normalize
    X_train = np.array(X_train, dtype=np.float32) / 255.0
    X_test = np.array(X_test, dtype=np.float32) / 255.0
    y_train = np.array(y_train)
    y_test = np.array(y_test)
    
    # Add channel dimension for grayscale images (needed for CNN)
    if not flatten:
        X_train = np.expand_dims(X_train, axis=-1)  # (N, 128, 128) -> (N, 128, 128, 1)
        X_test = np.expand_dims(X_test, axis=-1)
        print('Not flattened - shape:', X_train.shape)
    else:
        X_train = X_train.reshape(X_train.shape[0], -1)
        X_test = X_test.reshape(X_test.shape[0], -1)
        print('Flattened - shape:', X_train.shape)
    
    return X_train, X_test, y_train, y_test, le


# Data generator for dynamic augmentation during training
class AugmentedDataGenerator(tf.keras.utils.Sequence):
    """
    Custom data generator that applies augmentation on-the-fly during training.
    Works with GRAYSCALE images.
    """
    def __init__(self, X, y, batch_size=32, augment=None, shuffle=True):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.augment = augment
        self.shuffle = shuffle
        self.indices = np.arange(len(self.X))
        self.on_epoch_end()
    
    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch_size))
    
    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        
        batch_X = []
        for i in batch_indices:
            img = self.X[i]
            
            # Apply augmentation dynamically if provided
            if self.augment:
                # Remove channel dimension for albumentations (expects 2D for grayscale)
                if len(img.shape) == 3:
                    img_2d = img.squeeze()  # (128, 128, 1) -> (128, 128)
                else:
                    img_2d = img
                
                # Convert to uint8 for albumentations
                img_uint8 = (img_2d * 255).astype(np.uint8)
                img_aug = self.augment(image=img_uint8)["image"]
                img_aug = img_aug.astype(np.float32) / 255.0
                
                # Add channel dimension back
                img_aug = np.expand_dims(img_aug, axis=-1)
                batch_X.append(img_aug)
            else:
                batch_X.append(img)
        
        batch_y = self.y[batch_indices]
        return np.array(batch_X), batch_y
    
    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


def create_data_generators(X_train, X_test, y_train, y_test, batch_size=32):
    """
    Create training and validation data generators.
    Training generator includes augmentation, validation does not.
    """
    train_gen = AugmentedDataGenerator(
        X_train, y_train, 
        batch_size=batch_size, 
        augment=augment_train,  # Augmentation ON for training
        shuffle=True
    )
    
    val_gen = AugmentedDataGenerator(
        X_test, y_test, 
        batch_size=batch_size, 
        augment=None,  # Augmentation OFF for validation
        shuffle=False
    )
    
    return train_gen, val_gen

def add_augmentation(X, y, n_augments=1, flatten=False, balance_classes=True):
    """
    Adds augmented images to X and corresponding labels to y.
    Can adaptively augment underrepresented classes more.

    Parameters
    ----------
    X : np.ndarray
        Training images (N, 128, 128) or (N, 128, 128, 1) or flattened
    y : np.ndarray
        Training labels (N,)
    n_augments : int
        Base number of augmented versions per original image
    flatten : bool
        Whether output should be flattened
    balance_classes : bool
        If True, augment underrepresented classes proportionally more

    Returns
    -------
    X_augmented : np.ndarray
    y_augmented : np.ndarray
    """
    augment = augment_train
    X_aug = []
    y_aug = []

    # If flattened, reshape back temporarily
    if flatten:
        X_images = X.reshape(-1, 128, 128)
    else:
        X_images = X.squeeze(-1) if X.ndim == 4 else X

    # Calculate class-specific augmentation counts
    if balance_classes:
        unique, counts = np.unique(y, return_counts=True)
        class_counts = dict(zip(unique, counts))
        max_count = max(counts)
        
        # Calculate augmentation multiplier for each class
        # Underrepresented classes get more augmentations
        augment_multipliers = {}
        for cls, count in class_counts.items():
            # Classes with fewer samples get proportionally more augmentations
            multiplier = int(np.ceil((max_count / count) * n_augments))
            augment_multipliers[cls] = multiplier
        
        print("Class distribution and augmentation strategy:")
        for cls in sorted(unique):
            print(f"  Class {cls}: {class_counts[cls]} samples -> {augment_multipliers[cls]} augmentations per image")
    else:
        # Use uniform augmentation
        augment_multipliers = {cls: n_augments for cls in np.unique(y)}

    # Apply augmentation
    for img, label in zip(X_images, y):
        n_aug = augment_multipliers[label]
        for _ in range(n_aug):
            augmented = augment(image=img)
            aug_img = augmented["image"]

            X_aug.append(aug_img)
            y_aug.append(label)

    X_aug = np.array(X_aug, dtype=np.float32)
    y_aug = np.array(y_aug)

    # Normalize again just to be safe
    X_aug = X_aug / 255.0 if X_aug.max() > 1.0 else X_aug

    # Restore shape
    if flatten:
        X_aug = X_aug.reshape(X_aug.shape[0], -1)
    else:
        X_aug = np.expand_dims(X_aug, axis=-1)

    # Concatenate original + augmented
    X_out = np.concatenate([X, X_aug], axis=0)
    y_out = np.concatenate([y, y_aug], axis=0)
    
    return X_out, y_out
