# import cv2
# import os
# import time

# gestures = ['hi','yes','no']

# output_dir = 'VideoGestures'
# os.makedirs(output_dir, exist_ok=True)

# for gesture in gestures:
#     gesture_dir = os.path.join(output_dir, gesture)
#     os.makedirs(gesture_dir, exist_ok=True)
    
#     print(f"\n{'='*50}")
#     print(f"Recording: {gesture.upper()}")
#     print(f"{'='*50}")
#     input("Press Enter when ready...")
    
#     for i in range(1, 11):  # 20 samples
#         print(f"\nRecording sample {i}/10")
#         print("Get ready in 3...")
#         time.sleep(1)
#         print("2...")
#         time.sleep(1)
#         print("1...")
#         time.sleep(1)
#         print("🔴 RECORDING!")
        
#         cap = cv2.VideoCapture(0)
#         fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#         out_path = os.path.join(gesture_dir, f"{gesture}_{i}.mp4")
#         out = cv2.VideoWriter(out_path, fourcc, 30.0, (640, 480))
        
#         start = time.time()
#         while time.time() - start < 3:  # 3 seconds
#             ret, frame = cap.read()
#             if ret:
#                 frame = cv2.flip(frame, 1)
#                 cv2.putText(frame, f"Recording: {gesture}", (20, 50),
#                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
#                 remaining = 3 - (time.time() - start)
#                 cv2.putText(frame, f"{remaining:.1f}s", (20, 100),
#                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
#                 out.write(frame)
#                 cv2.imshow('Recording', frame)
#             if cv2.waitKey(1) & 0xFF == ord('q'):
#                 break
        
#         cap.release()
#         out.release()
#         cv2.destroyAllWindows()
#         print(f"✅ Saved: {out_path}")
#         time.sleep(1)  # Rest between samples

# print("\n🎉 All recordings complete!")


#!/usr/bin/env python3
"""Record video gestures on Mac"""

import cv2
import os
import time
from datetime import datetime

gestures = [
    'hello','i','father','mother','yes','no','please','thank you','bathroom','fine'
]

OUTPUT_DIR = 'VideoGestures'
SAMPLES_PER_GESTURE = 25
VIDEO_DURATION = 3  # seconds

def record_gesture(gesture_name, sample_num):
    """Record single gesture video"""
    gesture_dir = os.path.join(OUTPUT_DIR, gesture_name)
    os.makedirs(gesture_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = os.path.join(gesture_dir, f"{gesture_name}_{sample_num}_{timestamp}.mp4")
    
    cap = cv2.VideoCapture(0)
    fps = 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"\n🎥 Recording '{gesture_name}' - Sample {sample_num}/{SAMPLES_PER_GESTURE}")
    
    # Countdown
    for i in range(3, 0, -1):
        ret, frame = cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, f"Get Ready: {i}", (50, 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 3)
            cv2.putText(frame, f"Gesture: {gesture_name}", (50, 200),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.imshow('Recording', frame)
            cv2.waitKey(1000)
    
    # Record
    print("🔴 RECORDING!")
    start_time = time.time()
    frame_count = 0
    
    while time.time() - start_time < VIDEO_DURATION:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        elapsed = time.time() - start_time
        remaining = VIDEO_DURATION - elapsed
        
        # Recording indicator
        cv2.circle(frame, (30, 30), 15, (0, 0, 255), -1)
        cv2.putText(frame, f"REC: {remaining:.1f}s", (60, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(frame, f"{gesture_name.upper()}", (50, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        
        out.write(frame)
        cv2.imshow('Recording', frame)
        frame_count += 1
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    print(f"✅ Saved: {output_path} ({frame_count} frames)")
    return output_path

def main():
    print("="*60)
    print("VIDEO GESTURE RECORDER FOR MAC")
    print("="*60)
    print(f"Gestures: {len(gestures)}")
    print(f"Samples per gesture: {SAMPLES_PER_GESTURE}")
    print(f"Duration per video: {VIDEO_DURATION}s")
    print(f"\nTotal videos: {len(gestures) * SAMPLES_PER_GESTURE}")
    print("\nTips:")
    print("- Use good lighting")
    print("- Keep hands in frame")
    print("- Perform gesture clearly")
    print("- Vary speed and position slightly")
    print("- Press 'q' to skip a recording\n")
    
    input("Press Enter to start...")
    
    for gesture in gestures:
        print(f"\n{'='*60}")
        print(f"GESTURE: {gesture.upper().replace('_', ' ')}")
        print(f"{'='*60}")
        input(f"Ready to record {SAMPLES_PER_GESTURE} samples? Press Enter...")
        
        for sample in range(1, SAMPLES_PER_GESTURE + 1):
            record_gesture(gesture, sample)
            if sample < SAMPLES_PER_GESTURE:
                time.sleep(1.5)  # Brief rest
    
    print("\n🎉 All recordings complete!")
    print(f"📁 Videos saved in: {OUTPUT_DIR}/")
    print(f"\nNext step: Run feature.py to extract features")

if __name__ == "__main__":
    main()