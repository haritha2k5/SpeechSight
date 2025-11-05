"""
Lip Region Extraction Module
Detects and crops lip regions from video frames using MediaPipe and OpenCV
"""

import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from typing import List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LipExtractor:
    """
    Extracts lip regions from video frames using MediaPipe Face Mesh
    """
    
    def __init__(self, output_size=(64, 64), margin=0.1):
        """
        Args:
            output_size: Target size for cropped lip region (width, height)
            margin: Additional margin around detected lip region (0.1 = 10%)
        """
        self.output_size = output_size
        self.margin = margin
        
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Lip landmark indices for MediaPipe Face Mesh
        # Outer lip: 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88
        # Inner lip: 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95
        self.outer_lip_indices = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88]
        self.inner_lip_indices = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
        
    def extract_from_video(self, video_path: str) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Extract lip regions from all frames in a video
        
        Args:
            video_path: Path to input video file
            
        Returns:
            lip_frames: Array of shape (n_frames, height, width) - grayscale lip crops
            landmarks_list: List of landmark arrays for each frame
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        lip_frames = []
        landmarks_list = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect face landmarks
            results = self.face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                
                # Extract lip region
                lip_crop, landmarks = self._extract_lip_region(frame, face_landmarks)
                
                if lip_crop is not None:
                    lip_frames.append(lip_crop)
                    landmarks_list.append(landmarks)
                    frame_count += 1
            else:
                logger.warning(f"No face detected in frame {frame_count}")
        
        cap.release()
        logger.info(f"Extracted {len(lip_frames)} lip regions from {video_path}")
        
        return np.array(lip_frames), landmarks_list
    
    def _extract_lip_region(self, frame: np.ndarray, face_landmarks) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Extract and crop lip region from a single frame
        
        Args:
            frame: Input frame (BGR)
            face_landmarks: MediaPipe face landmarks
            
        Returns:
            lip_crop: Cropped and resized lip region (grayscale)
            landmarks: Normalized lip landmark coordinates
        """
        h, w, _ = frame.shape
        
        # Get lip landmark coordinates
        lip_points = []
        for idx in self.outer_lip_indices:
            landmark = face_landmarks.landmark[idx]
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            lip_points.append([x, y])
        
        lip_points = np.array(lip_points)
        
        # Calculate bounding box with margin
        x_min, y_min = lip_points.min(axis=0)
        x_max, y_max = lip_points.max(axis=0)
        
        width = x_max - x_min
        height = y_max - y_min
        
        # Add margin
        margin_x = int(width * self.margin)
        margin_y = int(height * self.margin)
        
        x_min = max(0, x_min - margin_x)
        y_min = max(0, y_min - margin_y)
        x_max = min(w, x_max + margin_x)
        y_max = min(h, y_max + margin_y)
        
        # Crop lip region
        lip_region = frame[y_min:y_max, x_min:x_max]
        
        if lip_region.size == 0:
            return None, None
        
        # Convert to grayscale
        gray_lip = cv2.cvtColor(lip_region, cv2.COLOR_BGR2GRAY)
        
        # Resize to standard size
        resized_lip = cv2.resize(gray_lip, self.output_size, interpolation=cv2.INTER_CUBIC)
        
        # Normalize pixel values to [0, 1]
        normalized_lip = resized_lip.astype(np.float32) / 255.0
        
        # Extract normalized landmarks (relative to crop)
        landmarks = (lip_points - [x_min, y_min]) / [x_max - x_min, y_max - y_min]
        
        return normalized_lip, landmarks
    
    def visualize_extraction(self, frame: np.ndarray, face_landmarks, output_path: str = None):
        """
        Visualize lip region detection on a frame
        
        Args:
            frame: Input frame
            face_landmarks: MediaPipe face landmarks
            output_path: Path to save visualization
        """
        h, w, _ = frame.shape
        vis_frame = frame.copy()
        
        # Draw lip landmarks
        for idx in self.outer_lip_indices:
            landmark = face_landmarks.landmark[idx]
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(vis_frame, (x, y), 2, (0, 255, 0), -1)
        
        if output_path:
            cv2.imwrite(output_path, vis_frame)
        
        return vis_frame


def preprocess_dataset(video_dir: str, output_dir: str):
    """
    Batch process videos from a dataset
    
    Args:
        video_dir: Directory containing video files
        output_dir: Directory to save extracted lip frames
    """
    video_dir = Path(video_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    extractor = LipExtractor()
    
    for video_path in video_dir.glob("*.mp4"):
        logger.info(f"Processing {video_path.name}")
        
        try:
            lip_frames, landmarks = extractor.extract_from_video(str(video_path))
            
            # Save as numpy arrays
            output_file = output_dir / f"{video_path.stem}_lips.npy"
            np.save(output_file, lip_frames)
            
            landmarks_file = output_dir / f"{video_path.stem}_landmarks.npy"
            np.save(landmarks_file, landmarks)
            
            logger.info(f"Saved {len(lip_frames)} frames to {output_file}")
            
        except Exception as e:
            logger.error(f"Error processing {video_path}: {e}")


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python lip_extraction.py <video_path> <output_dir>")
        print("   Or: python lip_extraction.py --batch <video_dir> <output_dir>")
        sys.exit(1)
    
    if sys.argv[1] == "--batch":
        preprocess_dataset(sys.argv[2], sys.argv[3])
    else:
        extractor = LipExtractor()
        lip_frames, landmarks = extractor.extract_from_video(sys.argv[1])
        
        output_path = Path(sys.argv[2]) / "lip_frames.npy"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, lip_frames)
        
        print(f"Extracted {len(lip_frames)} frames")
        print(f"Shape: {lip_frames.shape}")
        print(f"Saved to: {output_path}")