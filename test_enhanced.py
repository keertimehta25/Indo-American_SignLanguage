#!/usr/bin/env python3
"""Test ONLY the gesture model (no ASL/ISL)"""

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import json
import time
from collections import deque
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

class GestureOnlyPredictor:
    def __init__(self):
        # MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Model
        self.model = None
        self.class_names = []
        self.preprocessing = {}
        
        # Prediction
        self.prediction_buffer = deque(maxlen=8)
        self.confidence_buffer = deque(maxlen=8)
        self.min_confidence = 0.6
        self.stability_threshold = 0.7
        
        # Sentence
        self.current_sentence = []
        self.last_prediction = ""
        self.last_prediction_time = 0
        self.prediction_cooldown = 1.5
        
        # GUI
        self.root = None
        self.current_sign_label = None
        self.confidence_label = None
        self.sentence_text = None
        self.video_label = None
        self.video_image = None
        self.cap = None
        self.running = False
    
    def load_model(self):
        """Load gesture model"""
        try:
            print("Loading gesture model...")
            self.model = tf.keras.models.load_model('models/gesture_model.h5')
            
            with open('models/gesture_class_names.json', 'r') as f:
                self.class_names = json.load(f)
            
            with open('models/gesture_preprocessing_params.json', 'r') as f:
                self.preprocessing = json.load(f)
            
            print(f"✅ Model loaded: {len(self.class_names)} classes")
            print(f"   Classes: {self.class_names}")
            return True
        except Exception as e:
            print(f"❌ Error: {e}")
            return False
    
    def extract_landmarks(self, image):
        """Extract hand landmarks"""
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = self.hands.process(image_rgb)
        image_rgb.flags.writeable = True
        
        landmarks = []
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                for landmark in hand_landmarks.landmark:
                    landmarks.extend([landmark.x, landmark.y, landmark.z])
                
                self.mp_drawing.draw_landmarks(
                    image, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
        
        if len(landmarks) < 126:
            landmarks.extend([0.0] * (126 - len(landmarks)))
        else:
            landmarks = landmarks[:126]
        
        return np.array(landmarks), image
    
    def predict(self, landmarks):
        """Predict gesture"""
        if not np.any(landmarks):
            return None, 0.0
        
        landmarks = landmarks.astype('float32')
        mean = np.array(self.preprocessing['mean'])
        std = np.array(self.preprocessing['std'])
        normalized = (landmarks - mean) / std
        normalized = normalized.reshape(1, -1)
        
        predictions = self.model.predict(normalized, verbose=0)
        confidence = float(np.max(predictions[0]))
        idx = int(np.argmax(predictions[0]))
        
        if confidence > self.min_confidence:
            sign = self.class_names[idx].replace('VIDEO_', '').replace('_', ' ')
            return sign, confidence
        
        return None, 0.0
    
    def smooth_prediction(self, prediction, confidence):
        """Smooth predictions"""
        if prediction:
            self.prediction_buffer.append(prediction)
            self.confidence_buffer.append(confidence)
        else:
            self.prediction_buffer.append("")
            self.confidence_buffer.append(0.0)
        
        if len(self.prediction_buffer) < 5:
            return None, 0.0
        
        preds = list(self.prediction_buffer)
        non_empty = [p for p in preds if p]
        
        if not non_empty:
            return None, 0.0
        
        most_common = max(set(non_empty), key=non_empty.count)
        stability = non_empty.count(most_common) / len(non_empty)
        
        if stability >= self.stability_threshold:
            matching = [self.confidence_buffer[i] for i, p in enumerate(preds) 
                       if p == most_common]
            avg_conf = float(np.mean(matching)) if matching else 0.0
            return most_common, avg_conf
        
        return None, 0.0
    
    def add_to_sentence(self, prediction):
        """Add to sentence"""
        current_time = time.time()
        
        if (prediction == self.last_prediction and 
            current_time - self.last_prediction_time < self.prediction_cooldown):
            return
        
        self.current_sentence.append(prediction)
        self.current_sentence.append(" ")
        self.last_prediction = prediction
        self.last_prediction_time = current_time
        
        self.update_sentence_display()
    
    def update_sentence_display(self):
        """Update GUI"""
        if self.sentence_text:
            sentence = "".join(self.current_sentence)
            try:
                self.sentence_text.delete(1.0, tk.END)
                self.sentence_text.insert(tk.END, sentence)
            except Exception:
                pass
    
    def clear_sentence(self):
        """Clear sentence"""
        self.current_sentence = []
        self.update_sentence_display()
    
    def create_gui(self):
        """Create GUI"""
        self.root = tk.Tk()
        self.root.title("Gesture Recognition Test")
        self.root.geometry("800x700")
        
        # Title
        title = ttk.Label(self.root, text="Video Gesture Recognition Test", 
                         font=("Arial", 18, "bold"))
        title.pack(pady=10)
        
        info = ttk.Label(self.root, text=f"Gestures: {len(self.class_names)}", 
                        font=("Arial", 11))
        info.pack()
        
        # Controls
        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(pady=10)
        
        self.start_btn = ttk.Button(btn_frame, text="▶ Start Camera", 
                                    command=self.start_camera, width=15)
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_btn = ttk.Button(btn_frame, text="⏹ Stop Camera", 
                                   command=self.stop_camera, width=15, state="disabled")
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        # Prediction
        pred_frame = ttk.LabelFrame(self.root, text="Current Prediction", padding=10)
        pred_frame.pack(pady=10, padx=20, fill=tk.X)
        
        self.current_sign_label = ttk.Label(pred_frame, text="---", 
                                           font=("Arial", 24, "bold"), foreground="green")
        self.current_sign_label.pack()
        
        self.confidence_label = ttk.Label(pred_frame, text="Confidence: 0.00", 
                                         font=("Arial", 12))
        self.confidence_label.pack()
        
        # Video
        video_frame = ttk.LabelFrame(self.root, text="Camera", padding=5)
        video_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=False)
        self.video_label = ttk.Label(video_frame, text="Camera off")
        self.video_label.pack()
        
        # Sentence
        sentence_frame = ttk.LabelFrame(self.root, text="Sentence", padding=10)
        sentence_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        self.sentence_text = tk.Text(sentence_frame, height=5, font=("Arial", 14), wrap=tk.WORD)
        self.sentence_text.pack(fill=tk.BOTH, expand=True)
        
        # Clear button
        ttk.Button(self.root, text="Clear", command=self.clear_sentence).pack(pady=5)
        
        return self.root
    
    def start_camera(self):
        """Start camera"""
        if not self.running:
            self.running = True
            self.start_btn.config(state="disabled")
            self.stop_btn.config(state="normal")
            self.root.after(0, self.camera_loop)
    
    def stop_camera(self):
        """Stop camera"""
        self.running = False
    
    def camera_loop(self):
        """Camera loop"""
        if not self.cap:
            self.cap = cv2.VideoCapture(0)
        
        if not self.running:
            if self.cap:
                self.cap.release()
                self.cap = None
            self.start_btn.config(state="normal")
            self.stop_btn.config(state="disabled")
            self.video_label.config(image='', text="Camera stopped")
            return
        
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            landmarks, annotated = self.extract_landmarks(frame)
            pred, conf = self.predict(landmarks)
            smooth_pred, smooth_conf = self.smooth_prediction(pred, conf)
            
            if smooth_pred:
                self.add_to_sentence(smooth_pred)
                self.current_sign_label.config(text=smooth_pred)
                self.confidence_label.config(text=f"Confidence: {smooth_conf:.2f}")
                
                # Overlay
                cv2.putText(annotated, smooth_pred, (10, 40), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
                cv2.putText(annotated, f"{smooth_conf:.2f}", (10, 80), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            else:
                self.current_sign_label.config(text="---")
                self.confidence_label.config(text="Confidence: 0.00")
            
            # Display
            try:
                img_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(img_rgb)
                imgtk = ImageTk.PhotoImage(image=pil)
                self.video_label.configure(image=imgtk, text="")
                self.video_image = imgtk
            except Exception:
                pass
        
        if self.running:
            self.root.after(15, self.camera_loop)
    
    def run(self):
        """Run"""
        print("="*60)
        print("GESTURE RECOGNITION TEST")
        print("="*60)
        
        if not self.load_model():
            return
        
        root = self.create_gui()
        
        def on_closing():
            self.stop_camera()
            if self.cap:
                self.cap.release()
            cv2.destroyAllWindows()
            root.destroy()
        
        root.protocol("WM_DELETE_WINDOW", on_closing)
        root.mainloop()

if __name__ == "__main__":
    predictor = GestureOnlyPredictor()
    predictor.run()









# #!/usr/bin/env python3
# # Enhanced predictor with BOTH static signs AND video gestures

# import cv2
# import mediapipe as mp
# import numpy as np
# import tensorflow as tf
# import json
# import time
# from collections import deque
# import tkinter as tk
# from tkinter import ttk, messagebox, scrolledtext
# import re
# from PIL import Image, ImageTk

# class DualModelPredictor:
#     def __init__(self):
#         # MediaPipe setup
#         self.mp_hands = mp.solutions.hands
#         self.hands = self.mp_hands.Hands(
#             static_image_mode=False,
#             max_num_hands=2,
#             min_detection_confidence=0.7,
#             min_tracking_confidence=0.5
#         )
#         self.mp_drawing = mp.solutions.drawing_utils
#         self.mp_drawing_styles = mp.solutions.drawing_styles
        
#         # TWO MODELS
#         self.static_model = None  # ASL/ISL A-Z, 0-9
#         self.gesture_model = None  # hello, bye, etc.
        
#         self.static_classes = []
#         self.gesture_classes = []
#         self.static_preprocessing = {}
#         self.gesture_preprocessing = {}
        
#         # Prediction settings
#         self.prediction_buffer = deque(maxlen=8)
#         self.confidence_buffer = deque(maxlen=8)
#         self.min_confidence = 0.6
#         self.stability_threshold = 0.7
        
#         # Sentence management
#         self.current_sentence = []
#         self.last_prediction = ""
#         self.last_prediction_time = 0
#         self.prediction_cooldown = 1.5
#         self.translation_enabled = True
        
#         # GUI components
#         self.root = None
#         self.current_sign_label = None
#         self.confidence_label = None
#         self.dataset_label = None
#         self.sentence_text = None
#         self.video_label = None
#         self.video_image = None
        
#         # Camera
#         self.cap = None
#         self.running = False
#         self.start_button = None
#         self.stop_button = None
        
#         # Word suggestions
#         self.common_words = self.load_common_words()
#         self.user_dictionary = set()
#         self.suggestions_frame = None
#         self.suggestion_buttons = []
#         self.current_word = ""
#         self.suggestions_visible = True
#         self.toggle_suggestions_button = None
#         self.toggle_translation_button = None
        
#     def load_common_words(self):
#         """Load common words for suggestions"""
#         return {
#             'hello', 'hi', 'bye', 'thank', 'you', 'please', 'sorry',
#             'yes', 'no', 'help', 'need', 'want', 'good', 'morning',
#             'night', 'welcome', 'excuse', 'me', 'love', 'family'
#         }
    
#     def load_models(self):
#         """Load both static and gesture models"""
#         try:
#             print("Loading models...")
            
#             # Load static model (ASL/ISL)
#             print("  Loading static sign model...")
#             self.static_model = tf.keras.models.load_model('models/sign_language_model.h5')
            
#             with open('models/class_names.json', 'r') as f:
#                 self.static_classes = json.load(f)
            
#             with open('models/preprocessing_params.json', 'r') as f:
#                 self.static_preprocessing = json.load(f)
            
#             print(f"  ✅ Static model: {len(self.static_classes)} classes")
            
#             # Load gesture model
#             print("  Loading gesture model...")
#             self.gesture_model = tf.keras.models.load_model('models/gesture_model.h5')
            
#             with open('models/gesture_class_names.json', 'r') as f:
#                 self.gesture_classes = json.load(f)
            
#             with open('models/gesture_preprocessing_params.json', 'r') as f:
#                 self.gesture_preprocessing = json.load(f)
            
#             print(f"  ✅ Gesture model: {len(self.gesture_classes)} classes")
#             print(f"\n🎉 Both models loaded successfully!")
#             return True
            
#         except Exception as e:
#             print(f"❌ Error loading models: {e}")
#             return False
    
#     def extract_landmarks(self, image):
#         """Extract hand landmarks"""
#         image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#         image_rgb.flags.writeable = False
#         results = self.hands.process(image_rgb)
#         image_rgb.flags.writeable = True
        
#         landmarks = []
#         if results.multi_hand_landmarks:
#             for hand_landmarks in results.multi_hand_landmarks:
#                 for landmark in hand_landmarks.landmark:
#                     landmarks.extend([landmark.x, landmark.y, landmark.z])
                
#                 self.mp_drawing.draw_landmarks(
#                     image, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
#                     self.mp_drawing_styles.get_default_hand_landmarks_style(),
#                     self.mp_drawing_styles.get_default_hand_connections_style()
#                 )
        
#         if len(landmarks) < 126:
#             landmarks.extend([0.0] * (126 - len(landmarks)))
#         else:
#             landmarks = landmarks[:126]
        
#         return np.array(landmarks), image
    
#     def preprocess_landmarks(self, landmarks, preprocessing_params):
#         """Normalize landmarks"""
#         landmarks = landmarks.astype('float32')
#         mean = np.array(preprocessing_params['mean'])
#         std = np.array(preprocessing_params['std'])
#         normalized = (landmarks - mean) / std
#         return normalized.reshape(1, -1)
    
#     def predict_dual(self, landmarks):
#         """Predict using BOTH models and pick best"""
#         if not np.any(landmarks):
#             return None, 0.0, None
        
#         predictions = []
        
#         # Predict with static model
#         if self.static_model:
#             static_processed = self.preprocess_landmarks(landmarks, self.static_preprocessing)
#             static_pred = self.static_model.predict(static_processed, verbose=0)
#             static_conf = float(np.max(static_pred[0]))
#             static_idx = int(np.argmax(static_pred[0]))
            
#             if static_conf > self.min_confidence:
#                 sign = self.static_classes[static_idx]
#                 # Determine type
#                 if sign.startswith('ASL_'):
#                     type_label = 'ASL'
#                     clean_sign = sign[4:]
#                 elif sign.startswith('ISL_'):
#                     type_label = 'ISL'
#                     clean_sign = sign[4:]
#                 else:
#                     type_label = 'STATIC'
#                     clean_sign = sign
#                 predictions.append((clean_sign, static_conf, type_label))
        
#         # Predict with gesture model
#         if self.gesture_model:
#             gesture_processed = self.preprocess_landmarks(landmarks, self.gesture_preprocessing)
#             gesture_pred = self.gesture_model.predict(gesture_processed, verbose=0)
#             gesture_conf = float(np.max(gesture_pred[0]))
#             gesture_idx = int(np.argmax(gesture_pred[0]))
            
#             if gesture_conf > self.min_confidence:
#                 sign = self.gesture_classes[gesture_idx]
#                 # Remove VIDEO_ prefix
#                 clean_sign = sign.replace('VIDEO_', '').replace('_', ' ')
#                 predictions.append((clean_sign, gesture_conf, 'GESTURE'))
        
#         # Pick prediction with highest confidence
#         if predictions:
#             best = max(predictions, key=lambda x: x[1])
#             return best[0], best[1], best[2]
        
#         return None, 0.0, None
    
#     def smooth_prediction(self, prediction, confidence, pred_type):
#         """Smooth predictions"""
#         pred_data = f"{prediction}_{pred_type}" if prediction and pred_type else ""
        
#         if pred_data:
#             self.prediction_buffer.append(pred_data)
#             self.confidence_buffer.append(confidence)
#         else:
#             self.prediction_buffer.append("")
#             self.confidence_buffer.append(0.0)
        
#         if len(self.prediction_buffer) < 5:
#             return None, 0.0, None
        
#         predictions = list(self.prediction_buffer)
#         non_empty = [p for p in predictions if p]
        
#         if not non_empty:
#             return None, 0.0, None
        
#         most_common = max(set(non_empty), key=non_empty.count)
#         stability = non_empty.count(most_common) / len(non_empty)
        
#         if stability >= self.stability_threshold:
#             matching_confs = [self.confidence_buffer[i] 
#                              for i, p in enumerate(predictions) 
#                              if p == most_common]
#             avg_conf = float(np.mean(matching_confs)) if matching_confs else 0.0
            
#             if '_' in most_common:
#                 sign, ptype = most_common.rsplit('_', 1)
#                 return sign, avg_conf, ptype
#             return most_common, avg_conf, None
        
#         return None, 0.0, None
    
#     def add_to_sentence(self, prediction):
#         """Add prediction to sentence"""
#         if not self.translation_enabled:
#             return
        
#         current_time = time.time()
        
#         if (prediction == self.last_prediction and 
#             current_time - self.last_prediction_time < self.prediction_cooldown):
#             return
        
#         if prediction == "SPACE":
#             if self.current_sentence and self.current_sentence[-1] != " ":
#                 self.current_sentence.append(" ")
#         elif prediction in ["DELETE", "CLEAR"]:
#             if self.current_sentence:
#                 self.current_sentence.pop()
#         else:
#             self.current_sentence.append(prediction)
        
#         self.last_prediction = prediction
#         self.last_prediction_time = current_time
        
#         self.update_sentence_display()
#         self.update_suggestions()
    
#     def update_sentence_display(self):
#         """Update GUI sentence display"""
#         if self.sentence_text:
#             sentence = "".join(self.current_sentence)
#             try:
#                 self.sentence_text.config(state=tk.NORMAL)
#                 self.sentence_text.delete(1.0, tk.END)
#                 self.sentence_text.insert(tk.END, sentence)
#                 self.sentence_text.see(tk.END)
#             except Exception:
#                 pass
    
#     def get_word_suggestions(self, partial, max_sug=6):
#         """Get suggestions"""
#         if not partial or len(partial) < 1:
#             return []
#         partial_lower = partial.lower()
#         suggestions = []
#         for word in self.common_words:
#             if word.startswith(partial_lower):
#                 suggestions.append(word)
#         for word in self.user_dictionary:
#             if word.lower().startswith(partial_lower) and word.lower() not in [s.lower() for s in suggestions]:
#                 suggestions.append(word)
#         suggestions.sort(key=lambda x: (len(x), x.lower()))
#         return suggestions[:max_sug]
    
#     def update_suggestions(self):
#         """Update suggestions"""
#         if not self.suggestions_visible:
#             self.display_suggestions([])
#             return
        
#         if self.sentence_text:
#             try:
#                 text = self.sentence_text.get(1.0, tk.END).rstrip("\n")
#                 if "".join(self.current_sentence) != text:
#                     self.current_sentence = list(text)
#             except Exception:
#                 pass
        
#         current_text = "".join(self.current_sentence)
#         words = current_text.split()
        
#         if words and not current_text.endswith(' '):
#             last_word = words[-1]
#             self.current_word = last_word
#             suggestions = self.get_word_suggestions(last_word)
#             self.display_suggestions(suggestions)
#             return
        
#         self.current_word = ""
#         self.display_suggestions([])
    
#     def display_suggestions(self, suggestions):
#         """Display suggestions"""
#         for button in self.suggestion_buttons:
#             try:
#                 button.destroy()
#             except Exception:
#                 pass
#         self.suggestion_buttons.clear()
        
#         if not suggestions or not self.suggestions_visible:
#             return
        
#         for i, suggestion in enumerate(suggestions):
#             btn = ttk.Button(
#                 self.suggestions_frame, 
#                 text=suggestion,
#                 command=lambda s=suggestion: self.apply_suggestion(s)
#             )
#             btn.grid(row=0, column=i, padx=2, pady=2, sticky="ew")
#             self.suggestion_buttons.append(btn)
        
#         for i in range(len(suggestions)):
#             self.suggestions_frame.columnconfigure(i, weight=1)
    
#     def apply_suggestion(self, suggestion):
#         """Apply suggestion"""
#         if self.sentence_text:
#             current_text = self.sentence_text.get(1.0, tk.END).rstrip("\n")
#             self.current_sentence = list(current_text)
#         else:
#             current_text = "".join(self.current_sentence)
        
#         if self.current_word and current_text.endswith(self.current_word):
#             for _ in range(len(self.current_word)):
#                 if self.current_sentence:
#                     self.current_sentence.pop()
#             for char in suggestion:
#                 self.current_sentence.append(char)
#             self.current_sentence.append(" ")
#             self.user_dictionary.add(suggestion)
#             self.update_sentence_display()
#             self.update_suggestions()
#         else:
#             for char in suggestion:
#                 self.current_sentence.append(char)
#             self.current_sentence.append(" ")
#             self.update_sentence_display()
#             self.update_suggestions()
    
#     def toggle_suggestions(self):
#         """Toggle suggestions"""
#         self.suggestions_visible = not self.suggestions_visible
#         if self.suggestions_visible:
#             self.toggle_suggestions_button.config(text="Hide Suggestions")
#             self.update_suggestions()
#         else:
#             self.toggle_suggestions_button.config(text="Show Suggestions")
#             self.display_suggestions([])
    
#     def toggle_translation(self):
#         """Toggle translation"""
#         self.translation_enabled = not self.translation_enabled
#         if self.translation_enabled:
#             self.toggle_translation_button.config(text="⏸ Pause Translation")
#         else:
#             self.toggle_translation_button.config(text="▶ Resume Translation")
    
#     def clear_sentence(self):
#         """Clear sentence"""
#         self.current_sentence = []
#         self.update_sentence_display()
#         self.update_suggestions()
    
#     def add_space(self):
#         """Add space"""
#         if self.current_sentence and self.current_sentence[-1] != " ":
#             self.current_sentence.append(" ")
#             self.update_sentence_display()
#             self.update_suggestions()
    
#     def delete_last(self):
#         """Delete last character"""
#         if self.current_sentence:
#             self.current_sentence.pop()
#             self.update_sentence_display()
#             self.update_suggestions()
    
#     def save_sentence(self):
#         """Save sentence"""
#         sentence = "".join(self.current_sentence).strip()
#         if sentence:
#             with open("saved_sentences.txt", "a") as f:
#                 f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: {sentence}\n")
#             words = re.findall(r'\b\w+\b', sentence.lower())
#             self.user_dictionary.update(words)
#             messagebox.showinfo("Saved", f"Sentence saved: {sentence}")
#         else:
#             messagebox.showwarning("Warning", "No sentence to save!")
    
#     def on_sentence_edit(self):
#         """Handle manual edits"""
#         try:
#             text = self.sentence_text.get(1.0, tk.END).rstrip("\n")
#             self.current_sentence = list(text)
#         except Exception:
#             pass
#         self.update_suggestions()
    
#     def add_custom_word(self):
#         """Add custom word"""
#         def save_word():
#             word = entry.get().strip().lower()
#             if word and word.isalpha():
#                 self.user_dictionary.add(word)
#                 messagebox.showinfo("Success", f"Added '{word}'!")
#                 dialog.destroy()
#                 self.update_suggestions()
#             else:
#                 messagebox.showwarning("Invalid", "Letters only")
        
#         dialog = tk.Toplevel(self.root)
#         dialog.title("Add Word")
#         dialog.geometry("300x120")
#         dialog.grab_set()
        
#         ttk.Label(dialog, text="Enter word:").pack(pady=10)
#         entry = ttk.Entry(dialog, font=("Arial", 12))
#         entry.pack(pady=5, padx=20, fill=tk.X)
#         entry.focus()
#         ttk.Button(dialog, text="Add", command=save_word).pack(pady=10)
#         entry.bind('<Return>', lambda e: save_word())
    
#     def view_dictionary(self):
#         """View dictionary"""
#         dialog = tk.Toplevel(self.root)
#         dialog.title("Dictionary")
#         dialog.geometry("400x300")
#         dialog.grab_set()
        
#         ttk.Label(dialog, text=f"Words ({len(self.user_dictionary)}):", 
#                  font=("Arial", 12, "bold")).pack(pady=10)
        
#         text_widget = scrolledtext.ScrolledText(dialog, height=12, width=40)
#         text_widget.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
#         if self.user_dictionary:
#             for word in sorted(self.user_dictionary):
#                 text_widget.insert(tk.END, word + "\n")
#         else:
#             text_widget.insert(tk.END, "No custom words yet")
        
#         text_widget.config(state=tk.DISABLED)
#         ttk.Button(dialog, text="Close", command=dialog.destroy).pack(pady=5)
    
#     def view_saved_sentences(self):
#         """View saved sentences"""
#         dialog = tk.Toplevel(self.root)
#         dialog.title("Saved Sentences")
#         dialog.geometry("600x400")
#         dialog.grab_set()
        
#         ttk.Label(dialog, text="Saved Sentences:", 
#                  font=("Arial", 12, "bold")).pack(pady=10)
        
#         text_widget = scrolledtext.ScrolledText(dialog, height=18, width=65)
#         text_widget.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
#         try:
#             with open("saved_sentences.txt", "r") as f:
#                 content = f.read()
#                 text_widget.insert(tk.END, content if content else "No sentences saved")
#         except FileNotFoundError:
#             text_widget.insert(tk.END, "No sentences saved yet")
        
#         text_widget.config(state=tk.DISABLED)
#         ttk.Button(dialog, text="Close", command=dialog.destroy).pack(pady=5)
    
#     def create_gui(self):
#         """Create GUI"""
#         self.root = tk.Tk()
#         self.root.title("Dual Model: ASL/ISL + Video Gestures")
#         self.root.geometry("1100x850")
        
#         # Title
#         title = ttk.Frame(self.root)
#         title.pack(pady=10)
#         ttk.Label(title, text="ASL/ISL + Video Gesture Predictor", 
#                  font=("Arial", 18, "bold")).pack()
        
#         info = ttk.Frame(title)
#         info.pack(pady=5)
#         ttk.Label(info, text=f"Static: {len(self.static_classes)} | Gestures: {len(self.gesture_classes)}", 
#                  font=("Arial", 10)).pack()
        
#         # Camera controls
#         camera_frame = ttk.LabelFrame(self.root, text="Camera Control", padding=10)
#         camera_frame.pack(pady=5, padx=20, fill=tk.X)
        
#         btn_container = ttk.Frame(camera_frame)
#         btn_container.pack()
        
#         self.start_button = ttk.Button(btn_container, text="▶ Start", 
#                                        command=self.start_camera, width=15)
#         self.start_button.pack(side=tk.LEFT, padx=5)
        
#         self.stop_button = ttk.Button(btn_container, text="⏹ Stop", 
#                                       command=self.stop_camera, width=15, state="disabled")
#         self.stop_button.pack(side=tk.LEFT, padx=5)
        
#         self.toggle_translation_button = ttk.Button(btn_container, 
#                                                     text="⏸ Pause Translation",
#                                                     command=self.toggle_translation, width=18)
#         self.toggle_translation_button.pack(side=tk.LEFT, padx=5)
        
#         # Prediction display
#         pred_frame = ttk.LabelFrame(self.root, text="Current Prediction", padding=10)
#         pred_frame.pack(pady=5, padx=20, fill=tk.X)
        
#         self.current_sign_label = ttk.Label(pred_frame, text="---", 
#                                            font=("Arial", 22, "bold"), foreground="blue")
#         self.current_sign_label.pack()
        
#         self.confidence_label = ttk.Label(pred_frame, text="Confidence: 0.00", 
#                                          font=("Arial", 11))
#         self.confidence_label.pack()
        
#         self.dataset_label = ttk.Label(pred_frame, text="", font=("Arial", 12, "bold"))
#         self.dataset_label.pack()
        
#         # Suggestions
#         sug_container = ttk.LabelFrame(self.root, text="Word Suggestions", padding=5)
#         sug_container.pack(pady=5, padx=20, fill=tk.X)
        
#         sug_control = ttk.Frame(sug_container)
#         sug_control.pack(fill=tk.X)
        
#         self.toggle_suggestions_button = ttk.Button(sug_control, 
#                                                     text="Hide Suggestions",
#                                                     command=self.toggle_suggestions, width=18)
#         self.toggle_suggestions_button.pack(side=tk.LEFT, padx=5)
        
#         ttk.Label(sug_control, text="💡 Click to auto-complete", 
#                  font=("Arial", 9), foreground="gray").pack(side=tk.LEFT, padx=10)
        
#         self.suggestions_frame = ttk.Frame(sug_container)
#         self.suggestions_frame.pack(fill=tk.X, pady=5)
        
#         # Video
#         video_frame = ttk.LabelFrame(self.root, text="Camera Feed", padding=5)
#         video_frame.pack(pady=5, padx=20, fill=tk.BOTH, expand=False)
#         self.video_label = ttk.Label(video_frame, text="Camera off", 
#                                      font=("Arial", 11), foreground="gray")
#         self.video_label.pack()
        
#         # Sentence
#         sentence_frame = ttk.LabelFrame(self.root, text="Sentence", padding=10)
#         sentence_frame.pack(pady=5, padx=20, fill=tk.BOTH, expand=True)
        
#         self.sentence_text = scrolledtext.ScrolledText(sentence_frame, height=5, 
#                                                       font=("Arial", 13), wrap=tk.WORD)
#         self.sentence_text.pack(fill=tk.BOTH, expand=True)
#         self.sentence_text.bind("<KeyRelease>", lambda e: self.on_sentence_edit())
        
#         # Controls
#         control_frame = ttk.LabelFrame(self.root, text="Controls", padding=10)
#         control_frame.pack(pady=5, padx=20, fill=tk.X)
        
#         row1 = ttk.Frame(control_frame)
#         row1.pack(fill=tk.X, pady=2)
        
#         ttk.Button(row1, text="Clear", command=self.clear_sentence, width=12).pack(side=tk.LEFT, padx=3)
#         ttk.Button(row1, text="Space", command=self.add_space, width=12).pack(side=tk.LEFT, padx=3)
#         ttk.Button(row1, text="Delete", command=self.delete_last, width=12).pack(side=tk.LEFT, padx=3)
#         ttk.Button(row1, text="Save", command=self.save_sentence, width=12).pack(side=tk.LEFT, padx=3)
        
#         row2 = ttk.Frame(control_frame)
#         row2.pack(fill=tk.X, pady=2)
        
#         ttk.Button(row2, text="Add Word", command=self.add_custom_word, width=18).pack(side=tk.LEFT, padx=3)
#         ttk.Button(row2, text="View Dictionary", command=self.view_dictionary, width=18).pack(side=tk.LEFT, padx=3)
#         ttk.Button(row2, text="Saved Sentences", command=self.view_saved_sentences, width=18).pack(side=tk.LEFT, padx=3)
        
#         return self.root
    
#     def start_camera(self):
#         """Start camera"""
#         if not self.running:
#             self.running = True
#             self.start_button.config(state="disabled")
#             self.stop_button.config(state="normal")
#             self.root.after(0, self.camera_loop)
    
#     def stop_camera(self):
#         """Stop camera"""
#         self.running = False
    
#     def camera_loop(self):
#         """Camera loop"""
#         if not hasattr(self, 'cap') or self.cap is None:
#             self.cap = cv2.VideoCapture(0)
#             self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
#             self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
#         if not self.running:
#             if self.cap:
#                 self.cap.release()
#                 self.cap = None
#             cv2.destroyAllWindows()
#             self.start_button.config(state="normal")
#             self.stop_button.config(state="disabled")
#             self.video_label.config(image='', text="Camera stopped")
#             self.video_image = None
#             return
        
#         ret, frame = self.cap.read()
#         if ret:
#             frame = cv2.flip(frame, 1)
#             landmarks, annotated = self.extract_landmarks(frame)
#             pred, conf, ptype = self.predict_dual(landmarks)
#             smooth_pred, smooth_conf, smooth_type = self.smooth_prediction(pred, conf, ptype)
            
#             if smooth_pred:
#                 self.add_to_sentence(smooth_pred)
                
#                 try:
#                     self.current_sign_label.config(text=smooth_pred)
#                     self.confidence_label.config(text=f"Confidence: {smooth_conf:.2f}")
                    
#                     if smooth_type == 'ASL':
#                         self.dataset_label.config(text="🇺🇸 ASL", foreground="orange")
#                     elif smooth_type == 'ISL':
#                         self.dataset_label.config(text="🇮🇳 ISL", foreground="blue")
#                     elif smooth_type == 'GESTURE':
#                         self.dataset_label.config(text="🎬 Video Gesture", foreground="green")
#                     else:
#                         self.dataset_label.config(text="", foreground="black")
#                 except Exception:
#                     pass
#             else:
#                 try:
#                     self.current_sign_label.config(text="---")
#                     self.confidence_label.config(text="Confidence: 0.00")
#                     self.dataset_label.config(text="")
#                 except Exception:
#                     pass
            
#             # Overlay
#             if smooth_pred:
#                 cv2.putText(annotated, f"{smooth_pred}", (10, 40), 
#                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
#                 cv2.putText(annotated, f"{smooth_conf:.2f}", (10, 75), 
#                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
#                 if smooth_type:
#                     cv2.putText(annotated, f"{smooth_type}", (10, 105), 
#                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
            
#             if not self.translation_enabled:
#                 cv2.putText(annotated, "TRANSLATION PAUSED", (10, annotated.shape[0] - 50), 
#                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
#             # Display
#             try:
#                 img_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
#                 pil = Image.fromarray(img_rgb)
#                 imgtk = ImageTk.PhotoImage(image=pil)
#                 self.video_label.configure(image=imgtk, text="")
#                 self.video_image = imgtk
#             except Exception as e:
#                 print(f"Display error: {e}")
        
#         if self.running:
#             self.root.after(15, self.camera_loop)
    
#     def run(self):
#         """Run application"""
#         print("="*60)
#         print("DUAL MODEL PREDICTOR")
#         print("="*60)
        
#         if not self.load_models():
#             print("❌ Failed to load models")
#             return
        
#         print(f"\n✅ Ready!")
#         print(f"   Static classes: {len(self.static_classes)}")
#         print(f"   Gesture classes: {len(self.gesture_classes)}")
        
#         root = self.create_gui()
        
#         def on_closing():
#             self.stop_camera()
#             if self.cap:
#                 self.cap.release()
#             cv2.destroyAllWindows()
#             root.destroy()
        
#         root.protocol("WM_DELETE_WINDOW", on_closing)
#         root.mainloop()

# if __name__ == "__main__":
#     predictor = DualModelPredictor()
#     predictor.run()