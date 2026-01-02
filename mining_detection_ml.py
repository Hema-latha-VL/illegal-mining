import cv2
import numpy as np
from sklearn.cluster import KMeans
from skimage.segmentation import felzenszwalb
from skimage.measure import regionprops, label
import base64
from io import BytesIO
from PIL import Image
import json

class MiningDetectionModel:
    def __init__(self):
        self.change_threshold = 30
        self.min_area = 1000
        self.mining_color_ranges = [
            # Brown/sandy colors typical in mining
            ([10, 50, 50], [25, 255, 255]),
            # Reddish-brown
            ([0, 50, 50], [10, 255, 200]),
            # Yellowish (sand)
            ([20, 100, 100], [30, 255, 255])
        ]
    
    def preprocess_image(self, image):
        """Preprocess image for better analysis"""
        # Resize to standard size
        height, width = image.shape[:2]
        if width > 1024:
            scale = 1024 / width
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height))
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        return blurred
    
    def detect_changes(self, before_img, after_img):
        """Detect changes between before and after images"""
        # Convert to grayscale
        gray_before = cv2.cvtColor(before_img, cv2.COLOR_BGR2GRAY)
        gray_after = cv2.cvtColor(after_img, cv2.COLOR_BGR2GRAY)
        
        # Calculate absolute difference
        diff = cv2.absdiff(gray_before, gray_after)
        
        # Apply threshold to get binary mask
        _, change_mask = cv2.threshold(diff, self.change_threshold, 255, cv2.THRESH_BINARY)
        
        # Morphological operations to clean up
        kernel = np.ones((5, 5), np.uint8)
        change_mask = cv2.morphologyEx(change_mask, cv2.MORPH_CLOSE, kernel)
        change_mask = cv2.morphologyEx(change_mask, cv2.MORPH_OPEN, kernel)
        
        return change_mask, diff
    
    def detect_mining_areas(self, image, change_mask=None):
        """Detect potential mining areas using color and texture analysis"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mining_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        
        # Detect mining-like colors
        for lower, upper in self.mining_color_ranges:
            lower = np.array(lower)
            upper = np.array(upper)
            color_mask = cv2.inRange(hsv, lower, upper)
            mining_mask = cv2.bitwise_or(mining_mask, color_mask)
        
        # If change mask is provided, focus on changed areas
        if change_mask is not None:
            mining_mask = cv2.bitwise_and(mining_mask, change_mask)
        
        # Clean up the mask
        kernel = np.ones((7, 7), np.uint8)
        mining_mask = cv2.morphologyEx(mining_mask, cv2.MORPH_CLOSE, kernel)
        mining_mask = cv2.morphologyEx(mining_mask, cv2.MORPH_OPEN, kernel)
        
        return mining_mask
    
    def get_bounding_boxes(self, mask):
        """Extract bounding boxes from detected areas"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bounding_boxes = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_area:
                x, y, w, h = cv2.boundingRect(contour)
                confidence = min(area / 10000, 1.0)  # Simple confidence based on area
                bounding_boxes.append({
                    'x': int(x),
                    'y': int(y),
                    'width': int(w),
                    'height': int(h),
                    'area': int(area),
                    'confidence': round(confidence, 2)
                })
        
        return bounding_boxes
    
    def classify_mining_severity(self, boxes, image_area):
        """Classify mining severity based on detected areas"""
        total_mining_area = sum([box['area'] for box in boxes])
        mining_percentage = (total_mining_area / image_area) * 100
        
        if mining_percentage > 15:
            return 'high', mining_percentage
        elif mining_percentage > 5:
            return 'moderate', mining_percentage
        else:
            return 'low', mining_percentage
    
    def draw_detections(self, image, boxes):
        """Draw bounding boxes on image"""
        result_img = image.copy()
        
        for box in boxes:
            x, y, w, h = box['x'], box['y'], box['width'], box['height']
            confidence = box['confidence']
            
            # Color based on confidence
            if confidence > 0.7:
                color = (0, 0, 255)  # Red for high confidence
            elif confidence > 0.4:
                color = (0, 165, 255)  # Orange for medium
            else:
                color = (0, 255, 255)  # Yellow for low
            
            cv2.rectangle(result_img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(result_img, f'Mining: {confidence}', 
                       (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return result_img
    
    def process_images(self, before_img_path, after_img_path):
        """Main processing function"""
        # Load images
        before_img = cv2.imread(before_img_path)
        after_img = cv2.imread(after_img_path)
        
        if before_img is None or after_img is None:
            return None, "Error: Could not load images"
        
        # Preprocess
        before_img = self.preprocess_image(before_img)
        after_img = self.preprocess_image(after_img)
        
        # Ensure same dimensions
        h1, w1 = before_img.shape[:2]
        after_img = cv2.resize(after_img, (w1, h1))
        
        # Detect changes
        change_mask, diff = self.detect_changes(before_img, after_img)
        
        # Detect mining areas in both images
        mining_before = self.detect_mining_areas(before_img)
        mining_after = self.detect_mining_areas(after_img, change_mask)
        
        # Get bounding boxes
        boxes_before = self.get_bounding_boxes(mining_before)
        boxes_after = self.get_bounding_boxes(mining_after)
        
        # Classify severity
        image_area = h1 * w1
        severity_before, percent_before = self.classify_mining_severity(boxes_before, image_area)
        severity_after, percent_after = self.classify_mining_severity(boxes_after, image_area)
        
        # Draw detections
        result_before = self.draw_detections(before_img, boxes_before)
        result_after = self.draw_detections(after_img, boxes_after)
        
        # Create comparison image
        comparison = np.hstack([result_before, result_after])
        
        return {
            'before_boxes': boxes_before,
            'after_boxes': boxes_after,
            'severity_before': severity_before,
            'severity_after': severity_after,
            'mining_percent_before': round(percent_before, 2),
            'mining_percent_after': round(percent_after, 2),
            'change_detected': len(boxes_after) > len(boxes_before),
            'total_detections': len(boxes_after),
            'result_image': result_after,
            'comparison_image': comparison
        }

# Usage example and API interface
def encode_image_to_base64(image):
    """Convert OpenCV image to base64 string"""
    _, buffer = cv2.imencode('.jpg', image)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return img_base64

def mining_detection_api(before_img_path, after_img_path):
    """API function for the backend"""
    model = MiningDetectionModel()
    result = model.process_images(before_img_path, after_img_path)
    
    if result is None:
        return {'error': 'Failed to process images'}
    
    # Convert images to base64 for JSON response
    result['result_image_b64'] = encode_image_to_base64(result['result_image'])
    result['comparison_image_b64'] = encode_image_to_base64(result['comparison_image'])
    
    # Remove numpy arrays from response
    del result['result_image']
    del result['comparison_image']
    
    return result

# Training simulation (for demonstration)
class MiningTrainingSimulator:
    """Simulates training process for mining detection"""
    
    def __init__(self):
        self.training_data = []
        self.model_accuracy = 0.85
    
    def add_training_sample(self, image_path, bounding_boxes, label):
        """Add training sample"""
        self.training_data.append({
            'image': image_path,
            'boxes': bounding_boxes,
            'label': label
        })
    
    def train_model(self):
        """Simulate model training"""
        print(f"Training on {len(self.training_data)} samples...")
        print("Training completed!")
        print(f"Model accuracy: {self.model_accuracy:.2%}")
        return self.model_accuracy
    
    def evaluate_model(self, test_images):
        """Evaluate model performance"""
        results = []
        for img in test_images:
            # Simulate predictions
            predicted_boxes = [
                {'x': 100, 'y': 100, 'width': 200, 'height': 150, 'confidence': 0.87}
            ]
            results.append({
                'image': img,
                'predictions': predicted_boxes,
                'accuracy': np.random.uniform(0.8, 0.95)
            })
        return results

if __name__ == "__main__":
    # Test the model
    detector = MiningDetectionModel()
    
    # For testing, you would call:
    # result = detector.process_images('before.jpg', 'after.jpg')
    # print(json.dumps(result, indent=2))
    
    print("Mining Detection Model initialized successfully!")