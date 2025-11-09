# # ===== VIDEO FEATURE EXTRACTION =====

# import cv2
# import mediapipe as mp
# import numpy as np
# from tqdm import tqdm
# import os

# class VideoFeatureExtractor:
#     def __init__(self, frames_per_video=10):
#         """Extract N frames evenly from each video"""
#         self.mp_hands = mp.solutions.hands
#         self.hands = self.mp_hands.Hands(
#             static_image_mode=False,
#             max_num_hands=2,
#             min_detection_confidence=0.5
#         )
#         self.frames_per_video = frames_per_video
    
#     def extract_landmarks_from_frame(self, frame):
#         """Extract MediaPipe landmarks from single frame"""
#         image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         results = self.hands.process(image_rgb)
        
#         landmarks = []
#         if results.multi_hand_landmarks:
#             for hand_landmarks in results.multi_hand_landmarks:
#                 for landmark in hand_landmarks.landmark:
#                     landmarks.extend([landmark.x, landmark.y, landmark.z])
        
#         # Pad to 126 features
#         if len(landmarks) < 126:
#             landmarks.extend([0.0] * (126 - len(landmarks)))
#         else:
#             landmarks = landmarks[:126]
        
#         return np.array(landmarks)
    
#     def extract_video_features(self, video_path):
#         """Extract features from video by sampling frames"""
#         cap = cv2.VideoCapture(video_path)
#         total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
#         if total_frames == 0:
#             return None
        
#         # Sample frames evenly
#         frame_indices = np.linspace(0, total_frames-1, 
#                                    self.frames_per_video, dtype=int)
        
#         all_features = []
#         for idx in frame_indices:
#             cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
#             ret, frame = cap.read()
#             if ret:
#                 features = self.extract_landmarks_from_frame(frame)
#                 all_features.append(features)
        
#         cap.release()
        
#         if len(all_features) == 0:
#             return None
        
#         # Average features across frames (simple temporal aggregation)
#         avg_features = np.mean(all_features, axis=0)
#         return avg_features
    
#     def load_video_dataset(self, video_dir, prefix='VIDEO'):
#         """Load all videos and extract features"""
#         features = []
#         labels = []
#         class_names = []
        
#         gesture_folders = sorted([d for d in os.listdir(video_dir)
#                                  if os.path.isdir(os.path.join(video_dir, d))])
        
#         print(f"Found {len(gesture_folders)} gesture classes")
        
#         for gesture in tqdm(gesture_folders, desc="Processing gestures"):
#             gesture_path = os.path.join(video_dir, gesture)
#             class_names.append(f"{prefix}_{gesture.upper()}")
#             class_idx = len(class_names) - 1
            
#             video_files = [f for f in os.listdir(gesture_path)
#                           if f.endswith(('.mp4', '.avi', '.mov'))]
            
#             for video_file in tqdm(video_files, desc=f"  {gesture}", leave=False):
#                 video_path = os.path.join(gesture_path, video_file)
#                 video_features = self.extract_video_features(video_path)
                
#                 if video_features is not None:
#                     features.append(video_features)
#                     labels.append(class_idx)
        
#         return np.array(features), np.array(labels), class_names

# # ===== USE IT =====
# VIDEO_DIR = '../VideoGestures'

# print("Extracting features from videos...")
# video_extractor = VideoFeatureExtractor(frames_per_video=10)
# X_video, y_video, video_class_names = video_extractor.load_video_dataset(VIDEO_DIR)

# print(f"\n✅ Video dataset loaded:")
# print(f"   Samples: {len(X_video)}")
# print(f"   Features: {X_video.shape[1]}")
# print(f"   Classes: {len(video_class_names)}")
# print(f"   Class names: {video_class_names}")

#!/usr/bin/env python3
"""Extract features from video gestures - WITH VERBOSE PROGRESS"""

import cv2
import mediapipe as mp
import numpy as np
import os
import json
import sys

class VideoFeatureExtractor:
    def __init__(self, frames_per_video=15):
        print("Initializing MediaPipe Hands...")
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5
        )
        self.frames_per_video = frames_per_video
        print(f"✅ MediaPipe initialized (sampling {frames_per_video} frames per video)")
    
    def extract_landmarks_from_frame(self, frame):
        """Extract MediaPipe landmarks from frame"""
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(image_rgb)
        
        landmarks = []
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                for landmark in hand_landmarks.landmark:
                    landmarks.extend([landmark.x, landmark.y, landmark.z])
        
        # Pad to 126 features
        if len(landmarks) < 126:
            landmarks.extend([0.0] * (126 - len(landmarks)))
        else:
            landmarks = landmarks[:126]
        
        return np.array(landmarks)
    
    def extract_video_features(self, video_path):
        """Extract averaged features from video"""
        print(f"  Opening: {os.path.basename(video_path)}", end=" ")
        sys.stdout.flush()
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print("❌ FAILED TO OPEN")
            return None
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames == 0:
            print("❌ NO FRAMES")
            cap.release()
            return None
        
        print(f"({total_frames} frames)", end=" ")
        sys.stdout.flush()
        
        # Sample frames evenly
        frame_indices = np.linspace(0, total_frames-1, 
                                   self.frames_per_video, dtype=int)
        
        all_features = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                features = self.extract_landmarks_from_frame(frame)
                all_features.append(features)
        
        cap.release()
        
        if not all_features:
            print("❌ NO LANDMARKS")
            return None
        
        # Average across frames
        avg_features = np.mean(all_features, axis=0)
        print(f"✅ ({len(all_features)} frames processed)")
        return avg_features
    
    def load_video_dataset(self, video_dir, output_file='gesture_features.npz'):
        """Load all videos and extract features"""
        print(f"\n{'='*70}")
        print(f"SCANNING DIRECTORY: {video_dir}")
        print(f"{'='*70}")
        
        if not os.path.exists(video_dir):
            print(f"❌ ERROR: Directory not found: {video_dir}")
            return None, None, None
        
        gesture_folders = sorted([d for d in os.listdir(video_dir)
                                 if os.path.isdir(os.path.join(video_dir, d)) 
                                 and not d.startswith('.')])
        
        if not gesture_folders:
            print(f"❌ ERROR: No gesture folders found in {video_dir}")
            return None, None, None
        
        print(f"\n✅ Found {len(gesture_folders)} gesture classes:")
        for i, gesture in enumerate(gesture_folders, 1):
            gesture_path = os.path.join(video_dir, gesture)
            video_count = len([f for f in os.listdir(gesture_path)
                              if f.endswith(('.mp4', '.avi', '.mov'))])
            print(f"   {i}. {gesture}: {video_count} videos")
        
        print(f"\n{'='*70}")
        print("EXTRACTING FEATURES")
        print(f"{'='*70}\n")
        
        features = []
        labels = []
        class_names = []
        
        total_videos = 0
        successful_videos = 0
        
        for gesture_idx, gesture in enumerate(gesture_folders, 1):
            gesture_path = os.path.join(video_dir, gesture)
            class_names.append(f"VIDEO_{gesture.upper()}")
            class_idx = len(class_names) - 1
            
            video_files = [f for f in os.listdir(gesture_path)
                          if f.endswith(('.mp4', '.avi', '.mov'))]
            
            print(f"\n[{gesture_idx}/{len(gesture_folders)}] Processing: {gesture.upper()}")
            print(f"     Videos: {len(video_files)}")
            print("-" * 70)
            
            for video_idx, video_file in enumerate(video_files, 1):
                total_videos += 1
                video_path = os.path.join(gesture_path, video_file)
                
                print(f"  [{video_idx}/{len(video_files)}]", end=" ")
                video_features = self.extract_video_features(video_path)
                
                if video_features is not None:
                    features.append(video_features)
                    labels.append(class_idx)
                    successful_videos += 1
        
        if not features:
            print("\n❌ ERROR: No features extracted!")
            return None, None, None
        
        features = np.array(features)
        labels = np.array(labels)
        
        # Save extracted features
        print(f"\n{'='*70}")
        print("SAVING RESULTS")
        print(f"{'='*70}")
        
        np.savez(output_file, features=features, labels=labels)
        print(f"✅ Features saved: {output_file}")
        
        # Save class names
        with open('gesture_class_names.json', 'w') as f:
            json.dump(class_names, f, indent=2)
        print(f"✅ Class names saved: gesture_class_names.json")
        
        print(f"\n{'='*70}")
        print("SUMMARY")
        print(f"{'='*70}")
        print(f"Total videos processed: {total_videos}")
        print(f"Successful extractions: {successful_videos}")
        print(f"Failed extractions: {total_videos - successful_videos}")
        print(f"Features shape: {features.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Classes: {len(class_names)}")
        print(f"\nClass names:")
        for i, name in enumerate(class_names):
            count = np.sum(labels == i)
            print(f"  {i}: {name} ({count} samples)")
        
        print(f"\n✅ Feature extraction complete!")
        print(f"Next step: Run train_gesture_model.py")
        
        return features, labels, class_names

if __name__ == "__main__":
    VIDEO_DIR = 'VideoGestures'
    
    print("="*70)
    print("VIDEO FEATURE EXTRACTION - VERBOSE MODE")
    print("="*70)
    print(f"Video directory: {VIDEO_DIR}")
    print(f"Output file: gesture_features.npz")
    print("="*70)
    
    # Check if directory exists
    if not os.path.exists(VIDEO_DIR):
        print(f"\n❌ ERROR: Directory '{VIDEO_DIR}' not found!")
        print(f"   Current directory: {os.getcwd()}")
        print(f"   Please make sure VideoGestures/ folder exists")
        sys.exit(1)
    
    # Count total videos
    total_vids = 0
    for root, dirs, files in os.walk(VIDEO_DIR):
        total_vids += len([f for f in files if f.endswith(('.mp4', '.avi', '.mov'))])
    
    print(f"\nTotal videos found: {total_vids}")
    
    if total_vids == 0:
        print("❌ ERROR: No video files found!")
        sys.exit(1)
    
    print("\nStarting feature extraction...")
    print("This may take a few minutes depending on the number of videos.\n")
    
    extractor = VideoFeatureExtractor(frames_per_video=15)
    X, y, class_names = extractor.load_video_dataset(VIDEO_DIR)
    
    if X is not None:
        print(f"\n{'='*70}")
        print("✅ SUCCESS!")
        print(f"{'='*70}")
        print(f"Features extracted and saved!")
        print(f"You can now run: python3 train_gesture_model.py")
    else:
        print(f"\n{'='*70}")
        print("❌ FAILED")
        print(f"{'='*70}")
        print("Feature extraction failed. Check the error messages above.")
        sys.exit(1)