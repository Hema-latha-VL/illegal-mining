import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from PIL import Image
import os
import json
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import base64
from io import BytesIO

class MiningDataset(Dataset):
    """Custom dataset for mining detection"""
    
    def __init__(self, image_pairs, labels, transform=None, is_training=True):
        self.image_pairs = image_pairs
        self.labels = labels
        self.transform = transform
        self.is_training = is_training
    
    def __len__(self):
        return len(self.image_pairs)
    
    def __getitem__(self, idx):
        before_img_path, after_img_path = self.image_pairs[idx]
        label = self.labels[idx]
        
        # Load images
        before_img = cv2.imread(before_img_path)
        after_img = cv2.imread(after_img_path)
        
        if before_img is None or after_img is None:
            # Return dummy data if image loading fails
            before_img = np.zeros((224, 224, 3), dtype=np.uint8)
            after_img = np.zeros((224, 224, 3), dtype=np.uint8)
        
        # Convert BGR to RGB
        before_img = cv2.cvtColor(before_img, cv2.COLOR_BGR2RGB)
        after_img = cv2.cvtColor(after_img, cv2.COLOR_BGR2RGB)
        
        # Create difference image
        diff_img = cv2.absdiff(before_img, after_img)
        
        # Stack images for multi-channel input
        combined_img = np.concatenate([before_img, after_img, diff_img], axis=2)  # 9 channels
        combined_img = combined_img.astype(np.float32) / 255.0
        
        # Convert to PIL Image for transforms
        combined_pil = Image.fromarray((combined_img[:,:,:3] * 255).astype(np.uint8))
        
        if self.transform:
            combined_pil = self.transform(combined_pil)
        
        # Convert numpy array to tensor for 9-channel input
        combined_tensor = torch.from_numpy(combined_img).permute(2, 0, 1)
        
        return combined_tensor, torch.tensor(label, dtype=torch.long)

class ResNetMiningDetector(nn.Module):
    """ResNet-based model for mining detection"""
    
    def __init__(self, num_classes=4, input_channels=9, pretrained=True):
        super(ResNetMiningDetector, self).__init__()
        
        # Load pretrained ResNet50
        self.resnet = models.resnet50(pretrained=pretrained)
        
        # Modify first conv layer to accept 9 channels (before, after, diff)
        original_conv1 = self.resnet.conv1
        self.resnet.conv1 = nn.Conv2d(
            input_channels, 64, 
            kernel_size=7, stride=2, 
            padding=3, bias=False
        )
        
        if pretrained:
            # Initialize new conv layer with pretrained weights (average across channels)
            with torch.no_grad():
                # Repeat the pretrained weights across the new channels
                old_weights = original_conv1.weight
                new_weights = old_weights.repeat(1, input_channels//3, 1, 1) / (input_channels//3)
                self.resnet.conv1.weight = nn.Parameter(new_weights)
        
        # Modify final layer for mining classification
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )
        
        # Additional layers for bounding box regression
        self.bbox_regressor = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 4)  # x, y, width, height
        )
        
    def forward(self, x):
        # Extract features using ResNet backbone
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        
        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)
        
        # Feature map for bounding box regression
        feature_map = x
        
        # Classification
        x = self.resnet.avgpool(x)
        x = torch.flatten(x, 1)
        classification = self.resnet.fc(x)
        
        # Bounding box regression
        bbox = self.bbox_regressor(feature_map)
        
        return classification, bbox

class ResNetMiningTrainer:
    """Training class for ResNet mining detection model"""
    
    def __init__(self, model_save_path='mining_resnet_model.pth'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = ResNetMiningDetector().to(self.device)
        self.model_save_path = model_save_path
        
        # Data transforms
        self.transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.transform_val = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Loss functions
        self.classification_criterion = nn.CrossEntropyLoss()
        self.bbox_criterion = nn.MSELoss()
        
        # Optimizer
        self.optimizer = optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=0.01)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.1)
        
        # Training history
        self.train_history = {
            'loss': [],
            'accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }
    
    def prepare_training_data(self, data_dir):
        """Prepare training data from directory structure"""
        image_pairs = []
        labels = []
        bbox_targets = []
        
        # Expected directory structure:
        # data_dir/
        #   ├── no_mining/
        #   │   ├── before_1.jpg, after_1.jpg
        #   ├── low_mining/
        #   │   ├── before_2.jpg, after_2.jpg
        #   ├── moderate_mining/
        #   │   ├── before_3.jpg, after_3.jpg
        #   └── high_mining/
        #       ├── before_4.jpg, after_4.jpg
        
        class_map = {
            'no_mining': 0,
            'low_mining': 1,
            'moderate_mining': 2,
            'high_mining': 3
        }
        
        for class_name in class_map.keys():
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.exists(class_dir):
                continue
            
            # Find image pairs
            before_files = [f for f in os.listdir(class_dir) if f.startswith('before_')]
            
            for before_file in before_files:
                after_file = before_file.replace('before_', 'after_')
                before_path = os.path.join(class_dir, before_file)
                after_path = os.path.join(class_dir, after_file)
                
                if os.path.exists(after_path):
                    image_pairs.append((before_path, after_path))
                    labels.append(class_map[class_name])
        
        return image_pairs, labels
    
    def create_synthetic_data(self, num_samples=1000):
        """Create synthetic training data for demonstration"""
        print("Creating synthetic training data...")
        
        image_pairs = []
        labels = []
        
        # Create directories
        os.makedirs('synthetic_data/no_mining', exist_ok=True)
        os.makedirs('synthetic_data/low_mining', exist_ok=True)
        os.makedirs('synthetic_data/moderate_mining', exist_ok=True)
        os.makedirs('synthetic_data/high_mining', exist_ok=True)
        
        for i in range(num_samples):
            # Generate random class
            class_label = np.random.choice([0, 1, 2, 3])
            class_names = ['no_mining', 'low_mining', 'moderate_mining', 'high_mining']
            class_name = class_names[class_label]
            
            # Create synthetic before image
            before_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            # Add some landscape features
            before_img = cv2.GaussianBlur(before_img, (5, 5), 0)
            
            # Create after image based on class
            after_img = before_img.copy()
            
            if class_label > 0:  # Mining activity
                # Add mining-like changes
                intensity = class_label * 30
                
                # Add brownish/sandy patches
                for _ in range(class_label * 2):
                    x, y = np.random.randint(50, 174, 2)
                    size = np.random.randint(20, 50)
                    cv2.rectangle(after_img, (x, y), (x+size, y+size), 
                                (139, 69, 19), -1)  # Brown color
                
                # Add noise for excavation texture
                noise = np.random.normal(0, intensity, after_img.shape).astype(np.uint8)
                after_img = cv2.add(after_img, noise)
            
            # Save images
            before_path = f'synthetic_data/{class_name}/before_{i:04d}.jpg'
            after_path = f'synthetic_data/{class_name}/after_{i:04d}.jpg'
            
            cv2.imwrite(before_path, before_img)
            cv2.imwrite(after_path, after_img)
            
            image_pairs.append((before_path, after_path))
            labels.append(class_label)
        
        print(f"Created {num_samples} synthetic training samples")
        return image_pairs, labels
    
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct_predictions = 0
        total_samples = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            classification_output, bbox_output = self.model(data)
            
            # Calculate losses
            classification_loss = self.classification_criterion(classification_output, target)
            
            # For demonstration, create dummy bbox targets
            dummy_bbox_target = torch.rand_like(bbox_output).to(self.device)
            bbox_loss = self.bbox_criterion(bbox_output, dummy_bbox_target)
            
            # Combined loss
            total_batch_loss = classification_loss + 0.1 * bbox_loss
            
            # Backward pass
            total_batch_loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += total_batch_loss.item()
            _, predicted = classification_output.max(1)
            correct_predictions += predicted.eq(target).sum().item()
            total_samples += target.size(0)
            
            if batch_idx % 10 == 0:
                print(f'Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {total_batch_loss.item():.4f}, '
                      f'Acc: {100.*correct_predictions/total_samples:.2f}%')
        
        epoch_loss = total_loss / len(train_loader)
        epoch_accuracy = 100. * correct_predictions / total_samples
        
        return epoch_loss, epoch_accuracy
    
    def validate_epoch(self, val_loader):
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0
        correct_predictions = 0
        total_samples = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                classification_output, bbox_output = self.model(data)
                
                # Calculate losses
                classification_loss = self.classification_criterion(classification_output, target)
                dummy_bbox_target = torch.rand_like(bbox_output).to(self.device)
                bbox_loss = self.bbox_criterion(bbox_output, dummy_bbox_target)
                
                total_batch_loss = classification_loss + 0.1 * bbox_loss
                total_loss += total_batch_loss.item()
                
                _, predicted = classification_output.max(1)
                correct_predictions += predicted.eq(target).sum().item()
                total_samples += target.size(0)
        
        epoch_loss = total_loss / len(val_loader)
        epoch_accuracy = 100. * correct_predictions / total_samples
        
        return epoch_loss, epoch_accuracy
    
    def train_model(self, epochs=50, batch_size=16, data_dir=None, use_synthetic=True):
        """Train the ResNet mining detection model"""
        print(f"Training ResNet Mining Detection Model on {self.device}")
        
        # Prepare data
        if use_synthetic or data_dir is None:
            image_pairs, labels = self.create_synthetic_data(1000)
        else:
            image_pairs, labels = self.prepare_training_data(data_dir)
        
        # Split data
        train_pairs, val_pairs, train_labels, val_labels = train_test_split(
            image_pairs, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Create datasets
        train_dataset = MiningDataset(train_pairs, train_labels, self.transform_train)
        val_dataset = MiningDataset(val_pairs, val_labels, self.transform_val)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
        
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        
        best_val_accuracy = 0.0
        
        for epoch in range(epochs):
            print(f'\nEpoch {epoch+1}/{epochs}')
            print('-' * 60)
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_acc = self.validate_epoch(val_loader)
            
            # Update scheduler
            self.scheduler.step()
            
            # Save history
            self.train_history['loss'].append(train_loss)
            self.train_history['accuracy'].append(train_acc)
            self.train_history['val_loss'].append(val_loss)
            self.train_history['val_accuracy'].append(val_acc)
            
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            
            # Save best model
            if val_acc > best_val_accuracy:
                best_val_accuracy = val_acc
                self.save_model()
                print(f'New best model saved! Val Acc: {val_acc:.2f}%')
        
        print(f'\nTraining completed! Best validation accuracy: {best_val_accuracy:.2f}%')
        return self.train_history
    
    def save_model(self):
        """Save the trained model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_history': self.train_history
        }, self.model_save_path)
        print(f"Model saved to {self.model_save_path}")
    
    def load_model(self):
        """Load a trained model"""
        if os.path.exists(self.model_save_path):
            checkpoint = torch.load(self.model_save_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.train_history = checkpoint.get('train_history', {})
            print(f"Model loaded from {self.model_save_path}")
            return True
        return False
    
    def plot_training_history(self):
        """Plot training history"""
        if not self.train_history['loss']:
            print("No training history available")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        ax1.plot(self.train_history['loss'], label='Training Loss')
        ax1.plot(self.train_history['val_loss'], label='Validation Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
        # Accuracy plot
        ax2.plot(self.train_history['accuracy'], label='Training Accuracy')
        ax2.plot(self.train_history['val_accuracy'], label='Validation Accuracy')
        ax2.set_title('Model Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png')
        plt.show()

class ResNetMiningInference:
    """Inference class for trained ResNet model"""
    
    def __init__(self, model_path='mining_resnet_model.pth'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = ResNetMiningDetector().to(self.device)
        self.model_path = model_path
        self.class_names = ['No Mining', 'Low Mining', 'Moderate Mining', 'High Mining']
        
        # Load model if exists
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            print(f"ResNet model loaded from {model_path}")
        else:
            print(f"Model not found at {model_path}. Please train the model first.")
    
    def preprocess_images(self, before_img, after_img):
        """Preprocess images for inference"""
        # Resize images
        before_img = cv2.resize(before_img, (224, 224))
        after_img = cv2.resize(after_img, (224, 224))
        
        # Convert BGR to RGB
        before_img = cv2.cvtColor(before_img, cv2.COLOR_BGR2RGB)
        after_img = cv2.cvtColor(after_img, cv2.COLOR_BGR2RGB)
        
        # Create difference image
        diff_img = cv2.absdiff(before_img, after_img)
        
        # Stack images
        combined_img = np.concatenate([before_img, after_img, diff_img], axis=2)
        combined_img = combined_img.astype(np.float32) / 255.0
        
        # Convert to tensor
        combined_tensor = torch.from_numpy(combined_img).permute(2, 0, 1).unsqueeze(0)
        
        return combined_tensor.to(self.device)
    
    def predict(self, before_img_path, after_img_path):
        """Make prediction on image pair"""
        # Load images
        before_img = cv2.imread(before_img_path)
        after_img = cv2.imread(after_img_path)
        
        if before_img is None or after_img is None:
            return None, "Error: Could not load images"
        
        # Preprocess
        input_tensor = self.preprocess_images(before_img, after_img)
        
        # Inference
        with torch.no_grad():
            classification_output, bbox_output = self.model(input_tensor)
            
            # Get predictions
            probabilities = torch.softmax(classification_output, dim=1)
            predicted_class = classification_output.argmax(dim=1).item()
            confidence = probabilities[0][predicted_class].item()
            
            # Get bounding box (normalized coordinates)
            bbox = bbox_output[0].cpu().numpy()
            
        return {
            'predicted_class': predicted_class,
            'class_name': self.class_names[predicted_class],
            'confidence': confidence,
            'probabilities': probabilities[0].cpu().numpy().tolist(),
            'bbox': bbox.tolist(),
            'severity': self.class_names[predicted_class].lower().replace(' ', '_')
        }

# Integration with existing system
def integrate_resnet_with_existing_model():
    """Integration function for existing mining detection system"""
    
    def enhanced_mining_detection_api(before_img_path, after_img_path):
        """Enhanced API with ResNet integration"""
        from mining_detection_ml import mining_detection_api as original_api
        
        # Try ResNet prediction first
        try:
            resnet_inference = ResNetMiningInference()
            resnet_result = resnet_inference.predict(before_img_path, after_img_path)
            
            if resnet_result:
                # Get traditional CV results
                cv_result = original_api(before_img_path, after_img_path)
                
                # Combine results
                combined_result = cv_result.copy()
                combined_result['resnet_prediction'] = resnet_result
                combined_result['enhanced_severity'] = resnet_result['severity']
                combined_result['ml_confidence'] = resnet_result['confidence']
                
                return combined_result
        except Exception as e:
            print(f"ResNet prediction failed: {e}")
        
        # Fallback to original method
        return original_api(before_img_path, after_img_path)
    
    return enhanced_mining_detection_api

# Example usage and training script
if __name__ == "__main__":
    # Initialize trainer
    trainer = ResNetMiningTrainer()
    
    # Option 1: Train new model
    print("Starting ResNet model training...")
    history = trainer.train_model(epochs=20, use_synthetic=True)
    trainer.plot_training_history()
    
    # Option 2: Load existing model and test
    # trainer.load_model()
    
    # Test inference
    print("\nTesting inference...")
    inference_engine = ResNetMiningInference()
    
    # Create test images if they don't exist
    if not os.path.exists('test_before.jpg'):
        test_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        cv2.imwrite('test_before.jpg', test_img)
        cv2.imwrite('test_after.jpg', test_img)
    
    result = inference_engine.predict('test_before.jpg', 'test_after.jpg')
    if result:
        print(f"Predicted class: {result['class_name']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Probabilities: {[f'{p:.3f}' for p in result['probabilities']]}")
    
    print("\nResNet Mining Detection Model setup complete!")