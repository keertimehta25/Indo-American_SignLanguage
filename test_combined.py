# #!/usr/bin/env python3
# # Enhanced ASL/ISL Live Predictor with simultaneous camera and controls

# import cv2
# import mediapipe as mp
# import numpy as np
# import tensorflow as tf
# import json
# import time
# from collections import deque
# import tkinter as tk
# from tkinter import ttk, messagebox, scrolledtext
# import threading
# import queue
# import re
# from PIL import Image, ImageTk

# class CombinedASLISLPredictor:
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
        
#         # Model and preprocessing
#         self.model = None
#         self.class_names = []
#         self.preprocessing_params = {}
        
#         # Model info
#         self.model_info = {}
#         self.asl_classes = []
#         self.isl_classes = []
        
#         # Prediction smoothing
#         self.prediction_buffer = deque(maxlen=8)
#         self.confidence_buffer = deque(maxlen=8)
#         self.min_confidence = 0.6
#         self.stability_threshold = 0.7
        
#         # Sentence management
#         self.current_sentence = []
#         self.last_prediction = ""
#         self.last_prediction_time = 0
#         self.prediction_cooldown = 1.5
        
#         # Translation control
#         self.translation_enabled = True
        
#         # GUI components
#         self.root = None
#         self.current_sign_label = None
#         self.confidence_label = None
#         self.sentence_text = None
#         self.prediction_queue = queue.Queue()
        
#         # Word suggestion components
#         self.suggestions_frame = None
#         self.suggestion_buttons = []
#         self.suggestion_listbox = None
#         self.current_word = ""
#         self.suggestions_visible = True
        
#         # Camera
#         self.cap = None
#         self.running = False
#         self.video_label = None
#         self.video_image = None
#         self.start_button = None
#         self.stop_button = None
#         self.toggle_translation_button = None
#         self.toggle_suggestions_button = None
        
#         # Word suggestion database
#         self.common_words = self.load_common_words()
#         self.user_dictionary = set()
        
#     def load_common_words(self):
#         """Load common English words for suggestions"""
#         common_words = {
#             'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and', 'any', 'are', 'as', 'at',
#             'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by',
#             'can', 'could', 'did', 'do', 'does', 'doing', 'down', 'during', 'each', 'few', 'for', 'from', 'further',
#             'had', 'has', 'have', 'having', 'he', 'her', 'here', 'hers', 'herself', 'him', 'himself', 'his', 'how',
#             'i', 'if', 'in', 'into', 'is', 'it', 'its', 'itself', 'just', 'me', 'more', 'most', 'my', 'myself',
#             'no', 'nor', 'not', 'now', 'of', 'off', 'on', 'once', 'only', 'or', 'other', 'our', 'ours', 'ourselves',
#             'out', 'over', 'own', 'same', 'she', 'should', 'so', 'some', 'such', 'than', 'that', 'the', 'their',
#             'theirs', 'them', 'themselves', 'then', 'there', 'these', 'they', 'this', 'those', 'through', 'to', 'too',
#             'under', 'until', 'up', 'very', 'was', 'we', 'were', 'what', 'when', 'where', 'which', 'while', 'who',
#             'whom', 'why', 'will', 'with', 'would', 'you', 'your', 'yours', 'yourself', 'yourselves',
#             'hello', 'goodbye', 'please', 'thank', 'thanks', 'sorry', 'excuse', 'help', 'need', 'want', 'like',
#             'love', 'good', 'bad', 'yes', 'no', 'maybe', 'sure', 'okay', 'fine', 'great', 'wonderful', 'beautiful',
#             'happy', 'sad', 'angry', 'tired', 'hungry', 'thirsty', 'cold', 'hot', 'big', 'small', 'fast', 'slow',
#             'today', 'tomorrow', 'yesterday', 'morning', 'afternoon', 'evening', 'night', 'time', 'work', 'home',
#             'school', 'family', 'friend', 'money', 'food', 'water', 'house', 'car', 'phone', 'computer', 'book'
#         }
#         return common_words
    
#     def get_word_suggestions(self, partial_word, max_suggestions=6):
#         """Get word suggestions based on partial input"""
#         if not partial_word or len(partial_word) < 1:
#             return []
        
#         partial_lower = partial_word.lower()
#         suggestions = []
        
#         for word in self.common_words:
#             if word.startswith(partial_lower):
#                 suggestions.append(word)
        
#         for word in self.user_dictionary:
#             if word.lower().startswith(partial_lower) and word.lower() not in [s.lower() for s in suggestions]:
#                 suggestions.append(word)
        
#         suggestions.sort(key=lambda x: (len(x), x.lower()))
#         return suggestions[:max_suggestions]
    
#     def update_suggestions(self):
#         """Update word suggestions based on current partial word"""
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
#         """Display word suggestions in the GUI"""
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
#                 command=lambda s=suggestion: self.apply_suggestion(s),
#                 style="Suggestion.TButton"
#             )
#             btn.grid(row=0, column=i, padx=2, pady=2, sticky="ew")
#             self.suggestion_buttons.append(btn)
        
#         for i in range(len(suggestions)):
#             self.suggestions_frame.columnconfigure(i, weight=1)
    
#     def apply_suggestion(self, suggestion):
#         """Apply selected word suggestion"""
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
#             print(f"Applied suggestion: {suggestion}")
#         else:
#             for char in suggestion:
#                 self.current_sentence.append(char)
#             self.current_sentence.append(" ")
#             self.update_sentence_display()
#             self.update_suggestions()
    
#     def toggle_suggestions(self):
#         """Toggle word suggestions visibility"""
#         self.suggestions_visible = not self.suggestions_visible
#         if self.suggestions_visible:
#             self.toggle_suggestions_button.config(text="Hide Suggestions")
#             self.update_suggestions()
#             print("✅ Suggestions enabled")
#         else:
#             self.toggle_suggestions_button.config(text="Show Suggestions")
#             self.display_suggestions([])
#             print("❌ Suggestions hidden")
    
#     def toggle_translation(self):
#         """Toggle translation on/off"""
#         self.translation_enabled = not self.translation_enabled
#         if self.translation_enabled:
#             self.toggle_translation_button.config(text="Pause Translation", style="Warning.TButton")
#             print("✅ Translation enabled")
#         else:
#             self.toggle_translation_button.config(text="Resume Translation", style="Success.TButton")
#             print("⏸️  Translation paused")
    
#     def load_model_files(self, model_path="sign_language_model.h5", 
#                         class_names_path="class_names.json",
#                         preprocessing_path="preprocessing_params.json",
#                         training_info_path="training_info.json"):
#         """Load trained combined ASL/ISL model and associated files"""
#         try:
#             print("Loading combined ASL/ISL model...")
#             self.model = tf.keras.models.load_model(model_path)
#             print("✅ Combined model loaded successfully")
            
#             with open(class_names_path, 'r') as f:
#                 self.class_names = json.load(f)
#             print(f"✅ Loaded {len(self.class_names)} combined class names")
            
#             self.asl_classes = [cls for cls in self.class_names if cls.startswith('ASL_')]
#             self.isl_classes = [cls for cls in self.class_names if cls.startswith('ISL_')]
            
#             with open(preprocessing_path, 'r') as f:
#                 self.preprocessing_params = json.load(f)
#             print("✅ Preprocessing parameters loaded")
            
#             try:
#                 with open(training_info_path, 'r') as f:
#                     self.model_info = json.load(f)
#                 print("✅ Training info loaded")
#                 print(f"   📊 Model accuracy: {self.model_info.get('test_accuracy', 'N/A'):.4f}")
#                 print(f"   🇺🇸 ASL samples: {self.model_info.get('asl_samples', 'N/A')}")
#                 print(f"   🇮🇳 ISL samples: {self.model_info.get('isl_samples', 'N/A')}")
#             except:
#                 print("⚠️  Training info not available")
            
#             return True
            
#         except Exception as e:
#             print(f"❌ Error loading model files: {e}")
#             return False
    
#     def extract_landmarks(self, image):
#         """Extract hand landmarks from image"""
#         image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#         image_rgb.flags.writeable = False
#         results = self.hands.process(image_rgb)
#         image_rgb.flags.writeable = True
        
#         landmarks = []
#         if results.multi_hand_landmarks:
#             for hand_landmarks in results.multi_hand_landmarks:
#                 hand_coords = []
#                 for landmark in hand_landmarks.landmark:
#                     hand_coords.extend([landmark.x, landmark.y, landmark.z])
#                 landmarks.extend(hand_coords)
                
#                 self.mp_drawing.draw_landmarks(
#                     image, 
#                     hand_landmarks, 
#                     self.mp_hands.HAND_CONNECTIONS,
#                     self.mp_drawing_styles.get_default_hand_landmarks_style(),
#                     self.mp_drawing_styles.get_default_hand_connections_style()
#                 )
        
#         if len(landmarks) < 126:
#             landmarks.extend([0.0] * (126 - len(landmarks)))
#         else:
#             landmarks = landmarks[:126]
            
#         return np.array(landmarks), image
    
#     def preprocess_landmarks(self, landmarks):
#         """Normalize landmarks using training parameters"""
#         landmarks = landmarks.astype('float32')
#         mean = np.array(self.preprocessing_params['mean'])
#         std = np.array(self.preprocessing_params['std'])
        
#         normalized = (landmarks - mean) / std
#         return normalized.reshape(1, -1)
    
#     def predict_sign(self, landmarks):
#         """Predict sign from landmarks with dataset identification"""
#         if self.model is None or not np.any(landmarks):
#             return None, 0.0, None
        
#         processed_landmarks = self.preprocess_landmarks(landmarks)
#         predictions = self.model.predict(processed_landmarks, verbose=0)
#         confidence = float(np.max(predictions[0]))
#         predicted_class_idx = int(np.argmax(predictions[0]))
        
#         if confidence > self.min_confidence:
#             predicted_sign = self.class_names[predicted_class_idx]
            
#             if predicted_sign.startswith('ASL_'):
#                 dataset_type = 'ASL'
#                 clean_sign = predicted_sign[4:]
#             elif predicted_sign.startswith('ISL_'):
#                 dataset_type = 'ISL'
#                 clean_sign = predicted_sign[4:]
#             else:
#                 dataset_type = 'UNKNOWN'
#                 clean_sign = predicted_sign
            
#             return clean_sign, confidence, dataset_type
        
#         return None, confidence, None
    
#     def smooth_prediction(self, prediction, confidence, dataset_type=None):
#         """Smooth predictions using buffer and stability check"""
#         prediction_data = f"{prediction}_{dataset_type}" if prediction and dataset_type else ""
        
#         if prediction_data:
#             self.prediction_buffer.append(prediction_data)
#             self.confidence_buffer.append(confidence)
#         else:
#             self.prediction_buffer.append("")
#             self.confidence_buffer.append(0.0)
        
#         if len(self.prediction_buffer) < 5:
#             return None, 0.0, None
        
#         predictions = list(self.prediction_buffer)
#         non_empty_predictions = [p for p in predictions if p]
        
#         if not non_empty_predictions:
#             return None, 0.0, None
        
#         most_common = max(set(non_empty_predictions), 
#                          key=non_empty_predictions.count)
        
#         stability_ratio = non_empty_predictions.count(most_common) / len(non_empty_predictions)
        
#         if stability_ratio >= self.stability_threshold:
#             matching_confidences = [self.confidence_buffer[i] 
#                                   for i, p in enumerate(predictions) 
#                                   if p == most_common]
#             avg_confidence = float(np.mean(matching_confidences)) if matching_confidences else 0.0
            
#             if '_' in most_common:
#                 sign, dataset = most_common.rsplit('_', 1)
#                 return sign, avg_confidence, dataset
#             else:
#                 return most_common, avg_confidence, None
        
#         return None, 0.0, None
    
#     def add_to_sentence(self, prediction):
#         """Add prediction to sentence with timing logic"""
#         if not self.translation_enabled:
#             return
            
#         current_time = time.time()
        
#         if (prediction == self.last_prediction and 
#             current_time - self.last_prediction_time < self.prediction_cooldown):
#             return
        
#         if prediction == "SPACE":
#             if self.current_sentence and self.current_sentence[-1] != " ":
#                 self.current_sentence.append(" ")
#         elif prediction == "DELETE" or prediction == "CLEAR":
#             if self.current_sentence:
#                 self.current_sentence.pop()
#         else:
#             self.current_sentence.append(prediction)
        
#         self.last_prediction = prediction
#         self.last_prediction_time = current_time
        
#         self.update_sentence_display()
#         self.update_suggestions()
    
#     def update_sentence_display(self):
#         """Update sentence display in GUI"""
#         if self.sentence_text:
#             sentence = "".join(self.current_sentence)
#             try:
#                 self.sentence_text.config(state=tk.NORMAL)
#                 self.sentence_text.delete(1.0, tk.END)
#                 self.sentence_text.insert(tk.END, sentence)
#                 self.sentence_text.see(tk.END)
#                 self.sentence_text.config(state=tk.NORMAL)
#             except Exception:
#                 pass
    
#     def clear_sentence(self):
#         """Clear current sentence and suggestions"""
#         self.current_sentence = []
#         self.update_sentence_display()
#         self.update_suggestions()
#         print("Sentence cleared")
    
#     def add_space(self):
#         """Add space to sentence"""
#         if self.current_sentence and self.current_sentence[-1] != " ":
#             self.current_sentence.append(" ")
#             self.update_sentence_display()
#             self.update_suggestions()
#             print("Space added")
    
#     def delete_last(self):
#         """Delete last character/word"""
#         if self.current_sentence:
#             self.current_sentence.pop()
#             self.update_sentence_display()
#             self.update_suggestions()
#             print("Last item deleted")
    
#     def save_sentence(self):
#         """Save current sentence to file"""
#         sentence = "".join(self.current_sentence).strip()
#         if sentence:
#             with open("saved_sentences.txt", "a") as f:
#                 f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: {sentence}\n")
            
#             words = re.findall(r'\b\w+\b', sentence.lower())
#             self.user_dictionary.update(words)
            
#             messagebox.showinfo("Saved", f"Sentence saved: {sentence}")
#             print(f"💾 Saved: {sentence}")
#         else:
#             messagebox.showwarning("Warning", "No sentence to save!")
    
#     def create_gui(self):
#         """Create main GUI with all controls accessible"""
#         self.root = tk.Tk()
#         self.root.title("Combined ASL/ISL Live Predictor - Full Control")
#         self.root.geometry("1100x900")
#         self.root.configure(bg='#f0f0f0')
        
#         # Configure custom styles
#         style = ttk.Style()
#         style.configure("Suggestion.TButton", padding=(5, 2), font=("Arial", 10))
#         style.configure("Warning.TButton", foreground="orange")
#         style.configure("Success.TButton", foreground="green")
#         style.configure("Danger.TButton", foreground="red")
        
#         # Title
#         title_frame = ttk.Frame(self.root)
#         title_frame.pack(pady=10)
        
#         ttk.Label(title_frame, text="ASL/ISL Live Predictor - Full Control Mode", 
#                  font=("Arial", 20, "bold")).pack()
        
#         # Model info
#         info_frame = ttk.Frame(title_frame)
#         info_frame.pack(pady=5)
        
#         if hasattr(self, 'asl_classes') and hasattr(self, 'isl_classes'):
#             ttk.Label(info_frame, text=f"🇺🇸 ASL: {len(self.asl_classes)} | 🇮🇳 ISL: {len(self.isl_classes)} | 💡 Words: {len(self.common_words)}", 
#                      font=("Arial", 11)).pack()
        
#         # Camera control buttons
#         camera_control_frame = ttk.LabelFrame(self.root, text="Camera Control", padding=10)
#         camera_control_frame.pack(pady=5, padx=20, fill=tk.X)
        
#         button_container = ttk.Frame(camera_control_frame)
#         button_container.pack()
        
#         self.start_button = ttk.Button(button_container, text="▶ Start Camera", 
#                                        command=self.start_camera_main_thread,
#                                        width=20)
#         self.start_button.pack(side=tk.LEFT, padx=5)
        
#         self.stop_button = ttk.Button(button_container, text="⏹ Stop Camera", 
#                                       command=self.stop_camera,
#                                       width=20,
#                                       state="disabled")
#         self.stop_button.pack(side=tk.LEFT, padx=5)
        
#         self.toggle_translation_button = ttk.Button(button_container, 
#                                                     text="⏸️ Pause Translation",
#                                                     command=self.toggle_translation,
#                                                     width=20,
#                                                     style="Warning.TButton")
#         self.toggle_translation_button.pack(side=tk.LEFT, padx=5)
        
#         # Current prediction display
#         pred_frame = ttk.LabelFrame(self.root, text="Current Prediction", padding=10)
#         pred_frame.pack(pady=5, padx=20, fill=tk.X)
        
#         self.current_sign_label = ttk.Label(pred_frame, text="---", 
#                                            font=("Arial", 24, "bold"), 
#                                            foreground="blue")
#         self.current_sign_label.pack()
        
#         self.confidence_label = ttk.Label(pred_frame, text="Confidence: 0.00", 
#                                          font=("Arial", 12))
#         self.confidence_label.pack()
        
#         self.dataset_label = ttk.Label(pred_frame, text="", 
#                                       font=("Arial", 14, "bold"))
#         self.dataset_label.pack()
        
#         # Word suggestions
#         suggestions_container = ttk.LabelFrame(self.root, text="Smart Word Suggestions", padding=5)
#         suggestions_container.pack(pady=5, padx=20, fill=tk.X)
        
#         suggestion_control = ttk.Frame(suggestions_container)
#         suggestion_control.pack(fill=tk.X, pady=2)
        
#         self.toggle_suggestions_button = ttk.Button(suggestion_control, 
#                                                     text="Hide Suggestions",
#                                                     command=self.toggle_suggestions,
#                                                     width=20)
#         self.toggle_suggestions_button.pack(side=tk.LEFT, padx=5)
        
#         ttk.Label(suggestion_control, 
#                  text="💡 Click suggestions to auto-complete words", 
#                  font=("Arial", 10), 
#                  foreground="gray").pack(side=tk.LEFT, padx=10)
        
#         self.suggestions_frame = ttk.Frame(suggestions_container)
#         self.suggestions_frame.pack(fill=tk.X, expand=True, pady=5)
        
#         # Video display
#         video_frame = ttk.LabelFrame(self.root, text="Camera Feed", padding=5)
#         video_frame.pack(pady=5, padx=20, fill=tk.BOTH, expand=False)
#         self.video_label = ttk.Label(video_frame, text="Camera will appear here when started", 
#                                      font=("Arial", 12), 
#                                      foreground="gray")
#         self.video_label.pack()
        
#         # Sentence display
#         sentence_frame = ttk.LabelFrame(self.root, text="Translated Sentence (Editable)", padding=10)
#         sentence_frame.pack(pady=5, padx=20, fill=tk.BOTH, expand=True)
        
#         self.sentence_text = scrolledtext.ScrolledText(sentence_frame, 
#                                                       height=6, 
#                                                       font=("Arial", 14),
#                                                       wrap=tk.WORD)
#         self.sentence_text.pack(fill=tk.BOTH, expand=True)
#         self.sentence_text.bind("<KeyRelease>", lambda e: self.on_sentence_edit())
        
#         # Control buttons - always visible
#         button_frame = ttk.LabelFrame(self.root, text="Sentence Controls", padding=10)
#         button_frame.pack(pady=5, padx=20, fill=tk.X)
        
#         btn_row1 = ttk.Frame(button_frame)
#         btn_row1.pack(fill=tk.X, pady=2)
        
#         ttk.Button(btn_row1, text="🗑️ Clear", command=self.clear_sentence, width=15).pack(side=tk.LEFT, padx=5)
#         ttk.Button(btn_row1, text="␣ Space", command=self.add_space, width=15).pack(side=tk.LEFT, padx=5)
#         ttk.Button(btn_row1, text="⌫ Delete", command=self.delete_last, width=15).pack(side=tk.LEFT, padx=5)
#         ttk.Button(btn_row1, text="💾 Save", command=self.save_sentence, width=15).pack(side=tk.LEFT, padx=5)
        
#         btn_row2 = ttk.Frame(button_frame)
#         btn_row2.pack(fill=tk.X, pady=2)
        
#         ttk.Button(btn_row2, text="➕ Add Custom Word", 
#                   command=self.add_custom_word, width=20).pack(side=tk.LEFT, padx=5)
#         ttk.Button(btn_row2, text="📖 View Dictionary", 
#                   command=self.view_dictionary, width=20).pack(side=tk.LEFT, padx=5)
#         ttk.Button(btn_row2, text="📜 View Saved Sentences", 
#                   command=self.view_saved_sentences, width=20).pack(side=tk.LEFT, padx=5)
        
#         # Status
#         status_frame = ttk.Frame(self.root)
#         status_frame.pack(pady=5)
        
#         ttk.Label(status_frame, 
#                  text="📌 All controls remain active during camera operation", 
#                  font=("Arial", 10, "bold"), 
#                  foreground="green").pack()
        
#         return self.root
    
#     def on_sentence_edit(self):
#         """Called when user edits sentence manually"""
#         try:
#             text = self.sentence_text.get(1.0, tk.END).rstrip("\n")
#             self.current_sentence = list(text)
#         except Exception:
#             pass
#         self.update_suggestions()
    
#     def add_custom_word(self):
#         """Add custom word to dictionary"""
#         def save_word():
#             word = entry.get().strip().lower()
#             if word and word.isalpha():
#                 self.user_dictionary.add(word)
#                 messagebox.showinfo("Success", f"✅ Added '{word}' to your dictionary!")
#                 dialog.destroy()
#                 self.update_suggestions()
#                 print(f"✅ Added custom word: {word}")
#             else:
#                 messagebox.showwarning("Invalid", "Please enter a valid word (letters only)")
        
#         dialog = tk.Toplevel(self.root)
#         dialog.title("Add Custom Word")
#         dialog.geometry("350x150")
#         dialog.grab_set()
        
#         ttk.Label(dialog, text="Enter word to add:", font=("Arial", 12)).pack(pady=10)
#         entry = ttk.Entry(dialog, font=("Arial", 12))
#         entry.pack(pady=5, padx=20, fill=tk.X)
#         entry.focus()
        
#         ttk.Button(dialog, text="Add Word", command=save_word).pack(pady=10)
#         entry.bind('<Return>', lambda e: save_word())
    
#     def view_dictionary(self):
#         """View user's custom dictionary"""
#         dialog = tk.Toplevel(self.root)
#         dialog.title("Your Custom Dictionary")
#         dialog.geometry("400x350")
#         dialog.grab_set()
        
#         ttk.Label(dialog, text=f"Custom Words ({len(self.user_dictionary)} words):", 
#                  font=("Arial", 14, "bold")).pack(pady=10)
        
#         text_widget = scrolledtext.ScrolledText(dialog, height=15, width=40)
#         text_widget.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
#         if self.user_dictionary:
#             sorted_words = sorted(self.user_dictionary)
#             for word in sorted_words:
#                 text_widget.insert(tk.END, word + "\n")
#         else:
#             text_widget.insert(tk.END, "No custom words added yet.\n\n")
#             text_widget.insert(tk.END, "Words are automatically added when you save sentences.\n")
#             text_widget.insert(tk.END, "You can also add words manually using 'Add Custom Word'.")
        
#         text_widget.config(state=tk.DISABLED)
#         ttk.Button(dialog, text="Close", command=dialog.destroy).pack(pady=5)
    
#     def view_saved_sentences(self):
#         """View all saved sentences"""
#         dialog = tk.Toplevel(self.root)
#         dialog.title("Saved Sentences")
#         dialog.geometry("600x400")
#         dialog.grab_set()
        
#         ttk.Label(dialog, text="Your Saved Sentences:", 
#                  font=("Arial", 14, "bold")).pack(pady=10)
        
#         text_widget = scrolledtext.ScrolledText(dialog, height=20, width=70, wrap=tk.WORD)
#         text_widget.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
#         try:
#             with open("saved_sentences.txt", "r") as f:
#                 content = f.read()
#                 if content:
#                     text_widget.insert(tk.END, content)
#                 else:
#                     text_widget.insert(tk.END, "No sentences saved yet.")
#         except FileNotFoundError:
#             text_widget.insert(tk.END, "No sentences saved yet.\n\n")
#             text_widget.insert(tk.END, "Use the 'Save' button to save your translated sentences.")
        
#         text_widget.config(state=tk.DISABLED)
        
#         btn_frame = ttk.Frame(dialog)
#         btn_frame.pack(pady=5)
#         ttk.Button(btn_frame, text="Close", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
#         ttk.Button(btn_frame, text="Clear All", 
#                   command=lambda: self.clear_saved_sentences(dialog)).pack(side=tk.LEFT, padx=5)
    
#     def clear_saved_sentences(self, parent_dialog):
#         """Clear all saved sentences"""
#         if messagebox.askyesno("Confirm", "Are you sure you want to clear all saved sentences?"):
#             try:
#                 with open("saved_sentences.txt", "w") as f:
#                     f.write("")
#                 messagebox.showinfo("Success", "All saved sentences cleared!")
#                 parent_dialog.destroy()
#                 print("🗑️ Cleared all saved sentences")
#             except Exception as e:
#                 messagebox.showerror("Error", f"Failed to clear sentences: {e}")
    
#     def start_camera_main_thread(self):
#         """Start camera in main thread"""
#         if not self.running:
#             self.running = True
#             self.start_button.config(state="disabled")
#             self.stop_button.config(state="normal")
            
#             self.root.bind("<Escape>", lambda e: self.stop_camera())
#             self.root.after(0, self.camera_loop_with_gui)
#             print("🎥 Camera started")
    
#     def stop_camera(self):
#         """Stop camera safely"""
#         self.running = False
#         print("🎥 Stopping camera...")
    
#     def camera_loop_with_gui(self):
#         """Camera loop in main thread with GUI updates"""
#         if not hasattr(self, 'cap') or self.cap is None:
#             self.cap = cv2.VideoCapture(0)
#             self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
#             self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
#             print("📹 Camera initialized")
        
#         if not self.running:
#             if self.cap:
#                 try:
#                     self.cap.release()
#                 except Exception:
#                     pass
#                 self.cap = None
#             cv2.destroyAllWindows()
#             self.start_button.config(state="normal")
#             self.stop_button.config(state="disabled")
            
#             # Clear video display
#             self.video_label.config(image='', text="Camera stopped. Click 'Start Camera' to resume.",
#                                    font=("Arial", 12), foreground="gray")
#             self.video_image = None
#             print("🎥 Camera stopped")
#             return
        
#         ret, frame = self.cap.read()
#         if ret:
#             frame = cv2.flip(frame, 1)
            
#             landmarks, annotated_frame = self.extract_landmarks(frame)
#             prediction, confidence, dataset_type = self.predict_sign(landmarks)
            
#             smooth_pred, smooth_conf, smooth_dataset = self.smooth_prediction(prediction, confidence, dataset_type)
            
#             if smooth_pred:
#                 self.add_to_sentence(smooth_pred)
                
#                 try:
#                     self.current_sign_label.config(text=smooth_pred)
#                     self.confidence_label.config(text=f"Confidence: {smooth_conf:.2f}")
                    
#                     if smooth_dataset == 'ASL':
#                         self.dataset_label.config(text="🇺🇸 American Sign Language", foreground="orange")
#                     elif smooth_dataset == 'ISL':
#                         self.dataset_label.config(text="🇮🇳 Indian Sign Language", foreground="blue")
#                     else:
#                         self.dataset_label.config(text="", foreground="black")
#                 except Exception:
#                     pass
#             else:
#                 try:
#                     self.current_sign_label.config(text="---")
#                     self.confidence_label.config(text="Confidence: 0.00")
#                     self.dataset_label.config(text="", foreground="black")
#                 except Exception:
#                     pass
            
#             # Add overlays to frame
#             if smooth_pred:
#                 cv2.putText(annotated_frame, f"{smooth_pred}", 
#                            (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
#                 cv2.putText(annotated_frame, f"Conf: {smooth_conf:.2f}", 
#                            (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
#                 if smooth_dataset:
#                     dataset_text = "ASL" if smooth_dataset == 'ASL' else "ISL"
#                     cv2.putText(annotated_frame, f"{dataset_text}", 
#                                (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
            
#             # Translation status
#             if not self.translation_enabled:
#                 cv2.putText(annotated_frame, "TRANSLATION PAUSED", 
#                            (10, annotated_frame.shape[0] - 60), 
#                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
#             cv2.putText(annotated_frame, "Press ESC or Stop button to quit", 
#                        (10, annotated_frame.shape[0] - 20), 
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
#             # Display in GUI
#             try:
#                 img_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
#                 pil = Image.fromarray(img_rgb)
#                 imgtk = ImageTk.PhotoImage(image=pil)
#                 self.video_label.configure(image=imgtk, text="")
#                 self.video_image = imgtk
#             except Exception as e:
#                 print(f"Frame display error: {e}")
        
#         if self.running:
#             self.root.after(15, self.camera_loop_with_gui)
#         else:
#             if self.cap:
#                 try:
#                     self.cap.release()
#                 except Exception:
#                     pass
#                 self.cap = None
#             self.start_button.config(state="normal")
#             self.stop_button.config(state="disabled")
#             self.video_label.config(image='', text="Camera stopped", 
#                                    font=("Arial", 12), foreground="gray")
#             self.video_image = None
    
#     def run(self):
#         """Main run function"""
#         print("=" * 60)
#         print("Combined ASL/ISL Live Predictor - Full Control Mode")
#         print("=" * 60)
        
#         if not self.load_model_files():
#             print("❌ Failed to load model files. Please ensure all files are present:")
#             print("   - sign_language_model.h5")
#             print("   - class_names.json")
#             print("   - preprocessing_params.json")
#             print("   - training_info.json (optional)")
#             return
        
#         print(f"✅ Model ready: {len(self.class_names)} classes")
#         print(f"🇺🇸 ASL: {len(self.asl_classes)} classes")
#         print(f"🇮🇳 ISL: {len(self.isl_classes)} classes")
#         print(f"💡 Words: {len(self.common_words)} in dictionary")
#         print("\n🚀 Starting GUI with full control features...")
        
#         root = self.create_gui()
        
#         def on_closing():
#             self.stop_camera()
#             if self.cap:
#                 try:
#                     self.cap.release()
#                 except Exception:
#                     pass
#             cv2.destroyAllWindows()
#             print("\n👋 Application closed")
#             root.destroy()
        
#         root.protocol("WM_DELETE_WINDOW", on_closing)
#         root.mainloop()

# if __name__ == "__main__":
#     predictor = CombinedASLISLPredictor()
#     predictor.run()



#!/usr/bin/env python3
"""
Unified Sign Language & Gesture Recognition System (updated)
- Keeps sentence state across model switches
- Allows switching between Sign <-> Gesture at any time (with option to keep running camera)
- Gesture-specific cooldown (wait a few seconds after first gesture before accepting the next)
- Start/Stop/Restart camera controls and safe main-thread UI updates

Save as: test_combined.py
Run: python test_combined.py
"""

import os
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import json
import time
from collections import deque
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import queue
import re
from googletrans import Translator
from functools import partial
from PIL import Image, ImageTk

# ---------------- CONFIG ----------------
SUGGESTION_WORDLIST_PATHS = ['/usr/share/dict/words', '/usr/dict/words']
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

class UnifiedSignGestureSystem:
    def __init__(self):
        # MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # Models
        self.sign_model = None
        self.gesture_model = None
        self.sign_classes = []
        self.gesture_classes = []
        self.sign_preprocessing = {}
        self.gesture_preprocessing = {}

        # Mode selection
        self.current_mode = None  # 'sign' or 'gesture'

        # Prediction smoothing/settings (will be set per-mode by adjust_mode_params)
        self.prediction_buffer = deque(maxlen=8)
        self.confidence_buffer = deque(maxlen=8)
        self.min_confidence = 0.6
        self.stability_threshold = 0.7

        # Sentence management
        self.current_sentence = []
        self.last_prediction = ""
        self.last_prediction_time = 0
        self.prediction_cooldown = 1.2  # base cooldown for repeating same sign (seconds)
        self.gesture_cooldown = 1.2     # cooldown for two different gestures (seconds)
        self.min_hold_time = 1.0
        self.min_hold_time_letter = 0.8  # fast for letters
        self.current_stable_sign = None
        self.stable_sign_start_time = 0

        # Translation
        self.translator = Translator()
        self.target_language = 'hi'  # default
        self.language_name = 'Hindi'
        self._translate_lock = threading.Lock()

        # GUI components
        self.root = None
        self.current_sign_label = None
        self.confidence_label = None
        self.sentence_text = None
        self.translation_label = None
        self.hold_progress_label = None
        self.language_selector = None
        self.suggestion_frame = None
        self.frame_label = None

        # Camera
        self.cap = None
        self.running = False
        self.camera_thread = None
        self.prediction_queue = queue.Queue()
        self.frame_queue = queue.Queue(maxsize=2)
        self.last_frame_time = time.time()

        # Languages
        self.popular_languages = {
            'Hindi': 'hi','Marathi':'mr','Spanish':'es','French':'fr','German':'de',
            'Chinese':'zh-cn','Japanese':'ja','Korean':'ko','Arabic':'ar','Portuguese':'pt',
            'Russian':'ru','Italian':'it'
        }

        # Wordlist
        self.wordlist = set()
        self.load_wordlist()

        # Mode parameters (can tune quickly)
        self.mode_params = {
            'sign': {
                'buffer_len': 5,
                'stability': 0.65,
                'min_hold_letter': 0.8,
                'min_hold_word': 1.5
            },
            'gesture': {
                'buffer_len': 5,
                'stability': 1.0,
                'gesture_cooldown': 1.2,
                'min_hold_time': 0.9 
            }
        }
        # initialize params
        self.adjust_mode_params('sign')

    # ---------------- model loading ----------------
    def load_sign_model(self):
        try:
            print("Loading ASL/ISL model...")
            self.sign_model = tf.keras.models.load_model('sign_language_model.h5')
            with open('class_names.json', 'r', encoding='utf-8') as f:
                self.sign_classes = json.load(f)
            try:
                with open('preprocessing_params.json', 'r', encoding='utf-8') as f:
                    self.sign_preprocessing = json.load(f)
            except FileNotFoundError:
                try:
                    with open('sign_preprocessing_params.json', 'r', encoding='utf-8') as f:
                        self.sign_preprocessing = json.load(f)
                except FileNotFoundError:
                    self.sign_preprocessing = {}
            print(f"✅ ASL/ISL Model loaded: {len(self.sign_classes)} classes")
            return True
        except Exception as e:
            print(f"❌ Error loading sign model: {e}")
            return False

    def load_gesture_model(self):
        try:
            print("Loading Gesture model...")
            self.gesture_model = tf.keras.models.load_model('models/gesture_model.h5')
            with open('models/gesture_class_names.json', 'r', encoding='utf-8') as f:
                self.gesture_classes = json.load(f)
            try:
                with open('models/gesture_preprocessing_params.json', 'r', encoding='utf-8') as f:
                    self.gesture_preprocessing = json.load(f)
            except FileNotFoundError:
                self.gesture_preprocessing = {}
            print(f"✅ Gesture Model loaded: {len(self.gesture_classes)} classes")
            return True
        except Exception as e:
            print(f"❌ Error loading gesture model: {e}")
            return False

    # ---------------- suggestions ----------------
    def load_wordlist(self):
        loaded = False
        for p in SUGGESTION_WORDLIST_PATHS:
            if os.path.exists(p):
                try:
                    with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                        for w in f:
                            w = w.strip()
                            if w and w.isalpha():
                                self.wordlist.add(w.lower())
                    loaded = True
                    break
                except Exception:
                    continue
        if not loaded:
            fallback = ['hello','thanks','please','yes','no','help','water','food','where','when','who','what','sorry','good','bad']
            self.wordlist.update(fallback)
        print(f"Suggestion wordlist loaded: {len(self.wordlist)} words")

    def suggest_completions(self, prefix, max_suggestions=6):
        prefix = prefix.lower()
        if not prefix:
            return []
        suggestions = [w for w in self.wordlist if w.startswith(prefix)]
        suggestions.sort()
        return suggestions[:max_suggestions]

    def suggest_from_model(self, prediction, max_suggestions=4):
        suggestions = []
        if not prediction:
            return suggestions
        candidate = re.sub(r'^(ASL_|ISL_|VIDEO_)', '', prediction, flags=re.IGNORECASE)
        parts = re.split(r'[ _]', candidate)
        for p in parts:
            if p and p.lower() in self.wordlist:
                suggestions.append(p.lower())
        return suggestions[:max_suggestions]

    # ---------------- mode param adjustments ----------------
    def adjust_mode_params(self, mode):
        """Set buffer lengths & thresholds per mode and reset buffers safely."""
        params = self.mode_params.get(mode, {})
        buf_len = params.get('buffer_len', 6)
        self.prediction_buffer = deque(maxlen=buf_len)
        self.confidence_buffer = deque(maxlen=buf_len)
        self.stability_threshold = params.get('stability', 0.7)
        if mode == 'gesture':
            self.gesture_cooldown = params.get('gesture_cooldown', 1.2)
            self.min_hold_time = params.get('min_hold_time', 0.5)
        # sign hold defaults
        self.min_hold_time_letter = params.get('min_hold_letter', 0.8)
        self.min_hold_time = params.get('min_hold_word', 1.5) if mode == 'sign' else 0.5

    # ---------------- GUI / mode selection ----------------
    def show_mode_selection(self):
        self.mode_selection_window = tk.Tk()
        self.mode_selection_window.title("Select Recognition Mode")
        self.mode_selection_window.geometry("520x360")
        ttk.Label(self.mode_selection_window, text="Sign Language & Gesture Recognition", font=("Arial", 16, "bold")).pack(pady=16)
        ttk.Label(self.mode_selection_window, text="Choose Your Mode", font=("Arial", 12)).pack(pady=6)
        frame = ttk.Frame(self.mode_selection_window)
        frame.pack(pady=12, expand=True)
        tk.Button(frame, text=" ASL/ISL Sign Language", font=("Arial", 12), bg="#4CAF50", fg="black",
                  width=34, height=2, command=lambda: self.select_mode('sign')).pack(pady=8)
        tk.Button(frame, text=" Gesture Recognition", font=("Arial", 12), bg="#2196F3", fg="black",
                  width=34, height=2, command=lambda: self.select_mode('gesture')).pack(pady=8)
        ttk.Label(self.mode_selection_window, text="You can switch modes later without losing current translation.", font=("Arial",10)).pack(pady=8)
        self.mode_selection_window.mainloop()

    def select_mode(self, mode):
        self.current_mode = mode
        # adjust buffers for mode BEFORE loading model (reduces startup lag behavior)
        self.adjust_mode_params(mode)
        self.mode_selection_window.destroy()
        if mode == 'sign':
            ok = self.load_sign_model()
        else:
            ok = self.load_gesture_model()
        if not ok:
            messagebox.showerror("Error", "Failed to load model. Check file paths.")
        self.create_main_gui()

    # ---------------- landmarks & prediction ----------------
    def extract_landmarks(self, image):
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

    def preprocess_landmarks(self, landmarks, preprocessing_params):
        landmarks = landmarks.astype('float32')
        mean = np.array(preprocessing_params.get('mean', [0.0]*len(landmarks)))
        std = np.array(preprocessing_params.get('std', [1.0]*len(landmarks)))
        std[std == 0] = 1.0
        normalized = (landmarks - mean) / std
        return normalized.reshape(1, -1)

    def predict(self, landmarks):
        if not np.any(landmarks):
            return None, 0.0, None
        try:
            if self.current_mode == 'sign' and self.sign_model:
                return self.predict_sign(landmarks)
            elif self.current_mode == 'gesture' and self.gesture_model:
                return self.predict_gesture(landmarks)
            else:
                return None, 0.0, None
        except Exception as e:
            print("Prediction error:", e)
            return None, 0.0, None

    def predict_sign(self, landmarks):
        processed = self.preprocess_landmarks(landmarks, self.sign_preprocessing or {})
        try:
            # try fast call path
            if hasattr(self.sign_model, '__call__'):
                preds = self.sign_model(processed, training=False)
                predictions = preds.numpy() if hasattr(preds, 'numpy') else np.array(preds)
            else:
                predictions = self.sign_model.predict(processed, verbose=0)
        except Exception:
            try:
                predictions = self.sign_model.predict(processed, verbose=0)
            except Exception as e:
                print("Sign model predict failed:", e)
                return None, 0.0, None

        confidence = float(np.max(predictions[0]))
        idx = int(np.argmax(predictions[0]))
        if confidence > self.min_confidence and idx < len(self.sign_classes):
            sign = self.sign_classes[idx]
            if sign.startswith('ASL_'):
                dataset_type = 'ASL'
                clean_sign = sign[4:]
            elif sign.startswith('ISL_'):
                dataset_type = 'ISL'
                clean_sign = sign[4:]
            else:
                dataset_type = 'SIGN'
                clean_sign = sign
            return clean_sign, confidence, dataset_type
        return None, 0.0, None

    def predict_gesture(self, landmarks):
        processed = self.preprocess_landmarks(landmarks, self.gesture_preprocessing or {})
        try:
            if hasattr(self.gesture_model, '__call__'):
                preds = self.gesture_model(processed, training=False)
                predictions = preds.numpy() if hasattr(preds, 'numpy') else np.array(preds)
            else:
                predictions = self.gesture_model.predict(processed, verbose=0)
        except Exception:
            try:
                predictions = self.gesture_model.predict(processed, verbose=0)
            except Exception as e:
                print("Gesture model predict failed:", e)
                return None, 0.0, None

        confidence = float(np.max(predictions[0]))
        idx = int(np.argmax(predictions[0]))
        if confidence > self.min_confidence and idx < len(self.gesture_classes):
            gesture = self.gesture_classes[idx]
            clean_gesture = gesture.replace('VIDEO_', '').replace('_', ' ')
            return clean_gesture, confidence, 'GESTURE'
        return None, 0.0, None

    # ---------------- smoothing & add to sentence ----------------
    def smooth_prediction(self, prediction, confidence, pred_type):
        pred_data = f"{prediction}_{pred_type}" if prediction and pred_type else (prediction or "")
        if pred_data:
            self.prediction_buffer.append(pred_data)
            self.confidence_buffer.append(confidence)
        else:
            self.prediction_buffer.append("")
            self.confidence_buffer.append(0.0)
        if len(self.prediction_buffer) < 3:
            return None, 0.0, None

        predictions = list(self.prediction_buffer)
        non_empty = [p for p in predictions if p]
        if not non_empty:
            return None, 0.0, None
        most_common = max(set(non_empty), key=non_empty.count)
        stability = non_empty.count(most_common) / len(non_empty)
        if stability >= self.stability_threshold:
            matching_confs = [self.confidence_buffer[i] for i, p in enumerate(predictions) if p == most_common]
            avg_conf = float(np.mean(matching_confs)) if matching_confs else 0.0
            if '_' in most_common:
                sign, ptype = most_common.rsplit('_', 1)
                return sign, avg_conf, ptype
            return most_common, avg_conf, None
        return None, 0.0, None

    def _is_letter_like(self, prediction):
        """Heuristic: if prediction is a single alphabet char (A-Z or a-z) treat as letter."""
        if not prediction:
            return False
        s = str(prediction).strip()
        return len(s) == 1 and s.isalpha()

    def add_to_sentence(self, prediction):
        current_time = time.time()
        if not prediction:
            self.current_stable_sign = None
            self.stable_sign_start_time = 0
            return
        # special commands
        if prediction == "SPACE":
            if self.current_sentence and self.current_sentence[-1] != " ":
                self.current_sentence.append(" ")
                self.prediction_queue.put({'cmd': 'update_sentence'})
            self.current_stable_sign = None
            return
        elif prediction in ["DELETE", "CLEAR"]:
            if self.current_sentence:
                self.current_sentence.pop()
                self.prediction_queue.put({'cmd': 'update_sentence'})
            self.current_stable_sign = None
            return

        # sign hold logic with adaptive hold time for letters
        if self.current_mode == 'sign':
            # decide per-prediction hold time
            hold_target = self.min_hold_time
            if self._is_letter_like(prediction):
                hold_target = self.min_hold_time_letter
            if self.current_stable_sign != prediction:
                self.current_stable_sign = prediction
                self.stable_sign_start_time = current_time
                # push hold progress immediately
                self.prediction_queue.put({'cmd': 'hold_progress', 'prediction': prediction, 'progress': 0})
                return
            hold_duration = current_time - self.stable_sign_start_time
            if hold_duration < hold_target:
                progress = int((hold_duration / hold_target) * 100)
                self.prediction_queue.put({'cmd': 'hold_progress', 'prediction': prediction, 'progress': progress})
                return
            # cooldown for repeating same sign
            if prediction == self.last_prediction and (current_time - self.last_prediction_time) < self.prediction_cooldown:
                return
        else:
            # gesture mode: handle cooldowns
            hold_target = getattr(self, 'min_hold_time', 0.5)
            if self.current_stable_sign != prediction:
                # start tracking new gesture
                self.current_stable_sign = prediction
                self.stable_sign_start_time = current_time
                # push hold progress immediately (optional)
                self.prediction_queue.put({'cmd': 'hold_progress', 'prediction': prediction, 'progress': 0})
                return
            # check hold duration
            hold_duration = current_time - self.stable_sign_start_time
            if hold_duration < hold_target:
                progress = int((hold_duration / hold_target) * 100)
                self.prediction_queue.put({'cmd': 'hold_progress', 'prediction': prediction, 'progress': progress})
                return
            if prediction == self.last_prediction:
                if (current_time - self.last_prediction_time) < self.prediction_cooldown:
                    return
            else:
                if (current_time - self.last_prediction_time) < self.gesture_cooldown:
                    return

        # commit accepted prediction
        self.current_sentence.append(prediction)
        if self.current_mode == 'gesture':
            # gestures usually map to short words/phrases; add a space
            self.current_sentence.append(' ')
        self.last_prediction = prediction
        self.last_prediction_time = current_time
        self.current_stable_sign = None
        self.prediction_queue.put({'cmd': 'update_sentence'})
        # translate in background (non-blocking)
        self.prediction_queue.put({'cmd': 'auto_translate_async'})
        self.prediction_queue.put({'cmd': 'update_suggestions', 'prediction': prediction})

    # ---------------- GUI helpers ----------------
    def update_sentence_display(self):
        if self.sentence_text:
            sentence = "".join(self.current_sentence)
            try:
                self.sentence_text.delete(1.0, tk.END)
                self.sentence_text.insert(tk.END, sentence)
                self.sentence_text.see(tk.END)
            except Exception as e:
                print("GUI update error:", e)

    def _translate_in_thread(self, sentence, target_lang, language_name):
        """Run translation asynchronously and post result to GUI queue."""
        # use a lock to avoid multiple concurrent translator threads piling up
        if not sentence:
            self.prediction_queue.put({'cmd': 'set_translation', 'text': f"{language_name}: ---"})
            return
        if not self._translate_lock.acquire(blocking=False):
            # a translate is in progress; skip this request (keeps UI responsive)
            return
        def _run():
            try:
                result = self.translator.translate(sentence, dest=target_lang)
                text = result.text if result and hasattr(result, 'text') else "[Translation failed]"
            except Exception as e:
                print("Translation exception:", e)
                text = "[Translation failed]"
            finally:
                self.prediction_queue.put({'cmd': 'set_translation', 'text': f"{language_name}: {text}"})
                try:
                    self._translate_lock.release()
                except Exception:
                    pass
        t = threading.Thread(target=_run, daemon=True)
        t.start()

    def auto_translate(self):
        # legacy synchronous version (kept for compatibility) — but we avoid calling it on UI thread
        sentence = "".join(self.current_sentence).strip()
        if not sentence:
            if self.translation_label:
                self.translation_label.config(text=f"{self.language_name}: ---")
            return
        # run in a thread to avoid blocking
        self._translate_in_thread(sentence, self.target_language, self.language_name)

    def change_language(self, event=None):
        selected = self.language_selector.get()
        self.target_language = self.popular_languages.get(selected, 'hi')
        self.language_name = selected
        # trigger translation (async)
        self.prediction_queue.put({'cmd': 'auto_translate_async'})

    def clear_sentence(self):
        self.current_sentence = []
        self.last_prediction = ""
        self.current_stable_sign = None
        self.prediction_queue.put({'cmd': 'update_sentence'})
        self.prediction_queue.put({'cmd': 'auto_translate_async'})

    def add_space(self):
        if self.current_sentence and self.current_sentence[-1] != " ":
            self.current_sentence.append(" ")
            self.prediction_queue.put({'cmd': 'update_sentence'})

    def delete_last(self):
        if self.current_sentence:
            self.current_sentence.pop()
            self.last_prediction = ""
            self.prediction_queue.put({'cmd': 'update_sentence'})

    def save_sentence(self):
        sentence = "".join(self.current_sentence).strip()
        if sentence:
            try:
                with open("saved_translations.txt", "a", encoding="utf-8") as f:
                    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
                    f.write(f"\n{timestamp}\n")
                    f.write(f"Mode: {self.current_mode.upper()}\n")
                    f.write(f"English: {sentence}\n")
                    # do synchronous translate for save (safe because user expects blocking save)
                    try:
                        result = self.translator.translate(sentence, dest=self.target_language)
                        translated = result.text if result and hasattr(result, 'text') else "[Translation failed]"
                    except Exception:
                        translated = "[Translation failed]"
                    f.write(f"{self.language_name}: {translated}\n")
                    f.write("-" * 50 + "\n")
                messagebox.showinfo("Saved", f"Sentence saved with {self.language_name} translation!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save: {e}")
        else:
            messagebox.showwarning("Warning", "No sentence to save!")

    # ---------------- GUI creation ----------------
    def create_main_gui(self):
        self.root = tk.Tk()
        mode_title = "ASL/ISL Sign Language" if self.current_mode == 'sign' else "Gesture Recognition"
        self.root.title(f"{mode_title} - Real-time Translation")
        self.root.geometry("1150x900")
        self.root.configure(bg='#f0f0f0')

        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        left = ttk.Frame(main_frame)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        right = ttk.Frame(main_frame, width=380)
        right.pack(side=tk.RIGHT, fill=tk.Y)

        cam_frame = ttk.LabelFrame(left, text="Camera")
        cam_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.frame_label = ttk.Label(cam_frame)
        self.frame_label.pack(fill=tk.BOTH, expand=True)

        pred_frame = ttk.LabelFrame(right, text="Current Recognition", padding=10)
        pred_frame.pack(padx=6, pady=6, fill=tk.X)
        self.current_sign_label = ttk.Label(pred_frame, text="---", font=("Arial", 18, "bold"), foreground="blue")
        self.current_sign_label.pack()
        self.confidence_label = ttk.Label(pred_frame, text="Confidence: 0.00", font=("Arial", 11))
        self.confidence_label.pack()
        self.hold_progress_label = ttk.Label(pred_frame, text="", font=("Arial", 10), foreground="orange")
        self.hold_progress_label.pack()

        lang_frame = ttk.LabelFrame(right, text="Translation Language", padding=6)
        lang_frame.pack(padx=6, pady=6, fill=tk.X)
        ttk.Label(lang_frame, text="Translate to:").pack(side=tk.LEFT, padx=4)
        self.language_selector = ttk.Combobox(lang_frame, values=list(self.popular_languages.keys()), state="readonly", width=14)
        self.language_selector.set("Hindi")
        self.language_selector.pack(side=tk.LEFT, padx=4)
        self.language_selector.bind('<<ComboboxSelected>>', self.change_language)

        sentence_frame = ttk.LabelFrame(right, text="Your Sentence (English)", padding=6)
        sentence_frame.pack(padx=6, pady=6, fill=tk.BOTH, expand=False)
        self.sentence_text = scrolledtext.ScrolledText(sentence_frame, height=8, wrap=tk.WORD)
        self.sentence_text.pack(fill=tk.BOTH)

        self.suggestion_frame = ttk.Frame(right)
        self.suggestion_frame.pack(padx=6, pady=4, fill=tk.X)

        translation_frame = ttk.LabelFrame(right, text="Live Translation", padding=6)
        translation_frame.pack(padx=6, pady=6, fill=tk.X)
        self.translation_label = ttk.Label(translation_frame, text=f"{self.language_name}: ---", wraplength=340)
        self.translation_label.pack()

        btn_frame = ttk.Frame(right)
        btn_frame.pack(padx=6, pady=6)
        ttk.Button(btn_frame, text="▶ Start Camera", command=lambda: self.prediction_queue.put({'cmd':'start_camera'})).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text="⏸ Stop Camera", command=lambda: self.prediction_queue.put({'cmd':'stop_camera'})).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text="↻ Restart", command=lambda: self.prediction_queue.put({'cmd':'restart_camera'})).pack(side=tk.LEFT, padx=4)

        # switch mode (keeps sentence)
        switch_frame = ttk.Frame(right)
        switch_frame.pack(padx=6, pady=6, fill=tk.X)
        ttk.Button(switch_frame, text="⇄ Switch Mode (keep sentence)", command=self._ui_switch_mode).pack(fill=tk.X)

        control_frame = ttk.Frame(right)
        control_frame.pack(padx=6, pady=6)
        ttk.Button(control_frame, text="🗑 Clear", command=self.clear_sentence).pack(side=tk.LEFT, padx=4)
        ttk.Button(control_frame, text="␣ Space", command=self.add_space).pack(side=tk.LEFT, padx=4)
        ttk.Button(control_frame, text="⌫ Delete", command=self.delete_last).pack(side=tk.LEFT, padx=4)
        ttk.Button(control_frame, text="💾 Save", command=self.save_sentence).pack(side=tk.LEFT, padx=4)

        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Load Sign Model", command=self.load_sign_model)
        file_menu.add_command(label="Load Gesture Model", command=self.load_gesture_model)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self._on_exit)
        menubar.add_cascade(label="File", menu=file_menu)
        self.root.config(menu=menubar)

        self.root.bind('<Escape>', lambda e: self.prediction_queue.put({'cmd': 'stop_camera'}))
        self.root.bind('<F5>', lambda e: self.prediction_queue.put({'cmd': 'restart_camera'}))

        self.root.after(50, self._poll_frame_queue)
        self.root.after(100, self.update_gui_from_queue)

        self.root.protocol("WM_DELETE_WINDOW", self._on_exit)
        self.root.mainloop()

    def _ui_switch_mode(self):
        new_mode = 'gesture' if self.current_mode == 'sign' else 'sign'
        # request switch via queue (main-thread will handle actual load)
        self.prediction_queue.put({'cmd': 'switch_mode', 'mode': new_mode, 'keep_running': True})

    # ---------------- camera + inference worker ----------------
    def start_camera_thread(self):
        if self.running:
            return
        self.running = True
        self.camera_thread = threading.Thread(target=self._camera_worker, daemon=True)
        self.camera_thread.start()

    def _camera_worker(self):
        try:
            self.cap = cv2.VideoCapture(CAMERA_INDEX)
            if not self.cap.isOpened():
                print("Could not open camera index", CAMERA_INDEX)
                self.prediction_queue.put({'cmd':'camera_error'})
                self.running = False
                return
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

            mode_name = "ASL/ISL" if self.current_mode == 'sign' else "Gesture"
            print(f"🎥 Camera started in {mode_name} mode. Use GUI Stop to quit.")
            self.last_frame_time = time.time()

            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    # allow a short grace period, then break
                    if time.time() - self.last_frame_time > 5.0:
                        print("Camera frame not received for 5s, exiting camera loop")
                        self.prediction_queue.put({'cmd': 'camera_error'})
                        break
                    time.sleep(0.05)
                    continue

                self.last_frame_time = time.time()
                frame = cv2.flip(frame, 1)
                landmarks, annotated_frame = self.extract_landmarks(frame.copy())

                prediction, confidence, pred_type = self.predict(landmarks)
                smooth_pred, smooth_conf, smooth_type = self.smooth_prediction(prediction, confidence, pred_type)

                # add to sentence (handles hold / cooldown / mode logic)
                self.add_to_sentence(smooth_pred)

                if smooth_pred:
                    self.prediction_queue.put({'prediction': smooth_pred, 'confidence': smooth_conf, 'type': smooth_type, 'hold_progress':100})
                else:
                    self.prediction_queue.put({'prediction': '---', 'confidence': 0.0, 'type': None, 'hold_progress':0})

                # push frame for display (drop old if needed)
                try:
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except queue.Empty:
                            pass
                    self.frame_queue.put_nowait(annotated_frame)
                except Exception:
                    pass

                # tiny sleep to yield CPU
                time.sleep(0.005)
        except Exception as e:
            print("Camera thread exception:", e)
        finally:
            try:
                if self.cap:
                    self.cap.release()
            except Exception:
                pass
            self.running = False
            print("Camera worker exiting")

    # ---------------- display poll (main thread) ----------------
    def _poll_frame_queue(self):
        try:
            frame = None
            while not self.frame_queue.empty():
                frame = self.frame_queue.get_nowait()
            if frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                img = img.resize((FRAME_WIDTH, FRAME_HEIGHT))
                imgtk = ImageTk.PhotoImage(image=img)
                self.frame_label.imgtk = imgtk
                self.frame_label.config(image=imgtk)
        except Exception as e:
            print("Frame display error:", e)
        if self.root:
            self.root.after(30, self._poll_frame_queue)

    # ---------------- GUI queue processing ----------------
    def update_gui_from_queue(self):
        try:
            while not self.prediction_queue.empty():
                data = self.prediction_queue.get_nowait()
                if data.get('cmd') is None:
                    prediction = data.get('prediction','---')
                    confidence = data.get('confidence',0.0)
                    if self.current_sign_label:
                        self.current_sign_label.config(text=prediction)
                    if self.confidence_label:
                        self.confidence_label.config(text=f"Confidence: {confidence:.2f}")
                    if self.current_mode == 'sign' and self.hold_progress_label:
                        if data.get('hold_progress',0) and 0 < data['hold_progress'] < 100:
                            progress_bar = '█' * (data['hold_progress'] // 10)
                            self.hold_progress_label.config(text=f"Hold: {progress_bar} {data['hold_progress']}%")
                        else:
                            self.hold_progress_label.config(text="")
                    continue

                cmd = data.get('cmd')
                if cmd == 'update_sentence':
                    self.update_sentence_display()
                elif cmd == 'auto_translate':
                    self.auto_translate()
                elif cmd == 'auto_translate_async':
                    # start async translation for current sentence
                    sentence = "".join(self.current_sentence).strip()
                    self._translate_in_thread(sentence, self.target_language, self.language_name)
                elif cmd == 'hold_progress':
                    if self.current_mode == 'sign' and self.hold_progress_label:
                        prog = data.get('progress',0)
                        if 0 < prog < 100:
                            pb = '█' * (prog // 10)
                            self.hold_progress_label.config(text=f"Hold: {pb} {prog}%")
                        else:
                            self.hold_progress_label.config(text="")
                    if 'prediction' in data and self.current_sign_label:
                        self.current_sign_label.config(text=data['prediction'])
                elif cmd == 'clear_sentence':
                    self.current_sentence = []
                    self.update_sentence_display()
                    self.auto_translate()
                elif cmd == 'stop_camera':
                    self.running = False
                elif cmd == 'start_camera':
                    if not self.running:
                        self.start_camera_thread()
                elif cmd == 'restart_camera':
                    self.running = False
                    if self.root:
                        self.root.after(300, lambda: self.start_camera_thread())
                elif cmd == 'switch_mode':
                    new_mode = data.get('mode')
                    keep_running = data.get('keep_running', False)
                    was_running = self.running
                    # stop camera; main thread will switch safely
                    self.running = False
                    def do_switch():
                        # adjust params for the new mode BEFORE loading (reduces UI freeze)
                        self.adjust_mode_params(new_mode)
                        if new_mode == 'sign':
                            ok = self.load_sign_model()
                            if not ok:
                                messagebox.showerror("Error","Failed to load sign model")
                        else:
                            ok = self.load_gesture_model()
                            if not ok:
                                messagebox.showerror("Error","Failed to load gesture model")
                        # preserve sentence and restart camera if requested
                        self.current_mode = new_mode
                        mode_title = "ASL/ISL Sign Language" if self.current_mode == 'sign' else "Gesture Recognition"
                        if self.root:
                            self.root.title(f"{mode_title} - Real-time Translation")
                        if self.current_sign_label:
                            self.current_sign_label.config(text='---')
                        if self.confidence_label:
                            self.confidence_label.config(text='Confidence: 0.00')
                        # restart camera if it was running or requested to keep running
                        if keep_running or was_running:
                            # small delay to allow camera release
                            self.root.after(300, lambda: self.start_camera_thread())
                    self.root.after(200, do_switch)
                elif cmd == 'update_suggestions':
                    pred = data.get('prediction')
                    self._update_suggestion_buttons(pred)
                elif cmd == 'camera_error':
                    messagebox.showerror("Camera Error","Could not open camera or frames stopped. Check device and permissions.")
                elif cmd == 'set_translation':
                    text = data.get('text', f"{self.language_name}: ---")
                    if self.translation_label:
                        self.translation_label.config(text=text)
        except queue.Empty:
            pass
        if self.root:
            self.root.after(100, self.update_gui_from_queue)

    # ---------------- suggestions UI ----------------
    def _clear_suggestion_frame(self):
        if self.suggestion_frame:
            for w in list(self.suggestion_frame.winfo_children()):
                w.destroy()

    def _apply_suggestion(self, word):
        if self.current_sentence and self.current_sentence[-1] != ' ':
            self.current_sentence.append(' ')
        for ch in word:
            self.current_sentence.append(ch)
        self.current_sentence.append(' ')
        self.prediction_queue.put({'cmd': 'update_sentence'})
        self.prediction_queue.put({'cmd': 'auto_translate_async'})

    def _update_suggestion_buttons(self, last_prediction=None):
        self._clear_suggestion_frame()
        sentence = "".join(self.current_sentence)
        tokens = re.split(r'\s+', sentence.strip()) if sentence.strip() else []
        prefix = tokens[-1] if tokens else ''
        word_suggestions = self.suggest_completions(prefix, max_suggestions=5)
        model_suggestions = self.suggest_from_model(last_prediction, max_suggestions=3)
        suggestions = []
        for s in model_suggestions + word_suggestions:
            if s and s not in suggestions:
                suggestions.append(s)
        if not suggestions and prefix:
            hits = [w for w in self.wordlist if prefix.lower() in w]
            hits.sort()
            suggestions = hits[:4]
        if not suggestions:
            return
        ttk.Label(self.suggestion_frame, text="Suggestions:").pack(side=tk.LEFT, padx=4)
        for s in suggestions[:6]:
            b = ttk.Button(self.suggestion_frame, text=s, command=partial(self._apply_suggestion, s))
            b.pack(side=tk.LEFT, padx=3)

    # ---------------- wrappers & exit ----------------
    def stop_camera(self):
        self.prediction_queue.put({'cmd': 'stop_camera'})

    def restart_camera(self):
        self.prediction_queue.put({'cmd': 'restart_camera'})

    def request_switch_mode(self, new_mode):
        # non-UI entrypoint to request switch (does not force keep_running)
        self.prediction_queue.put({'cmd': 'switch_mode', 'mode': new_mode, 'keep_running': False})

    def _on_exit(self):
        self.running = False
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        if self.root:
            self.root.destroy()

    # ---------------- entry point ----------------
    def run(self):
        print("="*60)
        print("UNIFIED SIGN LANGUAGE & GESTURE RECOGNITION SYSTEM")
        print("="*60)
        print("\nMacOS Compatible Version")
        print("Supports real-time translation to multiple languages\n")
        self.show_mode_selection()

if __name__ == "__main__":
    system = UnifiedSignGestureSystem()
    system.run()
