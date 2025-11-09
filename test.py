#!/usr/bin/env python3
# Enhanced ASL/ISL Live Predictor with simultaneous camera and controls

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
from PIL import Image, ImageTk

class CombinedASLISLPredictor:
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
        
        # Model and preprocessing
        self.model = None
        self.class_names = []
        self.preprocessing_params = {}
        
        # Model info
        self.model_info = {}
        self.asl_classes = []
        self.isl_classes = []
        
        # Prediction smoothing
        self.prediction_buffer = deque(maxlen=8)
        self.confidence_buffer = deque(maxlen=8)
        self.min_confidence = 0.6
        self.stability_threshold = 0.7
        
        # Sentence management
        self.current_sentence = []
        self.last_prediction = ""
        self.last_prediction_time = 0
        self.prediction_cooldown = 1.5
        
        # Translation control
        self.translation_enabled = True
        
        # GUI components
        self.root = None
        self.current_sign_label = None
        self.confidence_label = None
        self.sentence_text = None
        self.prediction_queue = queue.Queue()
        
        # Word suggestion components
        self.suggestions_frame = None
        self.suggestion_buttons = []
        self.suggestion_listbox = None
        self.current_word = ""
        self.suggestions_visible = True
        
        # Camera
        self.cap = None
        self.running = False
        self.video_label = None
        self.video_image = None
        self.start_button = None
        self.stop_button = None
        self.toggle_translation_button = None
        self.toggle_suggestions_button = None
        
        # Word suggestion database
        self.common_words = self.load_common_words()
        self.user_dictionary = set()
        
    def load_common_words(self):
        """Load common English words for suggestions"""
        common_words = {
            'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and', 'any', 'are', 'as', 'at',
            'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by',
            'can', 'could', 'did', 'do', 'does', 'doing', 'down', 'during', 'each', 'few', 'for', 'from', 'further',
            'had', 'has', 'have', 'having', 'he', 'her', 'here', 'hers', 'herself', 'him', 'himself', 'his', 'how',
            'i', 'if', 'in', 'into', 'is', 'it', 'its', 'itself', 'just', 'me', 'more', 'most', 'my', 'myself',
            'no', 'nor', 'not', 'now', 'of', 'off', 'on', 'once', 'only', 'or', 'other', 'our', 'ours', 'ourselves',
            'out', 'over', 'own', 'same', 'she', 'should', 'so', 'some', 'such', 'than', 'that', 'the', 'their',
            'theirs', 'them', 'themselves', 'then', 'there', 'these', 'they', 'this', 'those', 'through', 'to', 'too',
            'under', 'until', 'up', 'very', 'was', 'we', 'were', 'what', 'when', 'where', 'which', 'while', 'who',
            'whom', 'why', 'will', 'with', 'would', 'you', 'your', 'yours', 'yourself', 'yourselves',
            'hello', 'goodbye', 'please', 'thank', 'thanks', 'sorry', 'excuse', 'help', 'need', 'want', 'like',
            'love', 'good', 'bad', 'yes', 'no', 'maybe', 'sure', 'okay', 'fine', 'great', 'wonderful', 'beautiful',
            'happy', 'sad', 'angry', 'tired', 'hungry', 'thirsty', 'cold', 'hot', 'big', 'small', 'fast', 'slow',
            'today', 'tomorrow', 'yesterday', 'morning', 'afternoon', 'evening', 'night', 'time', 'work', 'home',
            'school', 'family', 'friend', 'money', 'food', 'water', 'house', 'car', 'phone', 'computer', 'book'
        }
        return common_words
    
    def get_word_suggestions(self, partial_word, max_suggestions=6):
        """Get word suggestions based on partial input"""
        if not partial_word or len(partial_word) < 1:
            return []
        
        partial_lower = partial_word.lower()
        suggestions = []
        
        for word in self.common_words:
            if word.startswith(partial_lower):
                suggestions.append(word)
        
        for word in self.user_dictionary:
            if word.lower().startswith(partial_lower) and word.lower() not in [s.lower() for s in suggestions]:
                suggestions.append(word)
        
        suggestions.sort(key=lambda x: (len(x), x.lower()))
        return suggestions[:max_suggestions]
    
    def update_suggestions(self):
        """Update word suggestions based on current partial word"""
        if not self.suggestions_visible:
            self.display_suggestions([])
            return
            
        if self.sentence_text:
            try:
                text = self.sentence_text.get(1.0, tk.END).rstrip("\n")
                if "".join(self.current_sentence) != text:
                    self.current_sentence = list(text)
            except Exception:
                pass
        
        current_text = "".join(self.current_sentence)
        words = current_text.split()
        
        if words and not current_text.endswith(' '):
            last_word = words[-1]
            self.current_word = last_word
            suggestions = self.get_word_suggestions(last_word)
            self.display_suggestions(suggestions)
            return
        
        self.current_word = ""
        self.display_suggestions([])
    
    def display_suggestions(self, suggestions):
        """Display word suggestions in the GUI"""
        for button in self.suggestion_buttons:
            try:
                button.destroy()
            except Exception:
                pass
        self.suggestion_buttons.clear()
        
        if not suggestions or not self.suggestions_visible:
            return
        
        for i, suggestion in enumerate(suggestions):
            btn = ttk.Button(
                self.suggestions_frame, 
                text=suggestion,
                command=lambda s=suggestion: self.apply_suggestion(s),
                style="Suggestion.TButton"
            )
            btn.grid(row=0, column=i, padx=2, pady=2, sticky="ew")
            self.suggestion_buttons.append(btn)
        
        for i in range(len(suggestions)):
            self.suggestions_frame.columnconfigure(i, weight=1)
    
    def apply_suggestion(self, suggestion):
        """Apply selected word suggestion"""
        if self.sentence_text:
            current_text = self.sentence_text.get(1.0, tk.END).rstrip("\n")
            self.current_sentence = list(current_text)
        else:
            current_text = "".join(self.current_sentence)
        
        if self.current_word and current_text.endswith(self.current_word):
            for _ in range(len(self.current_word)):
                if self.current_sentence:
                    self.current_sentence.pop()
            for char in suggestion:
                self.current_sentence.append(char)
            self.current_sentence.append(" ")
            self.user_dictionary.add(suggestion)
            self.update_sentence_display()
            self.update_suggestions()
            print(f"Applied suggestion: {suggestion}")
        else:
            for char in suggestion:
                self.current_sentence.append(char)
            self.current_sentence.append(" ")
            self.update_sentence_display()
            self.update_suggestions()
    
    def toggle_suggestions(self):
        """Toggle word suggestions visibility"""
        self.suggestions_visible = not self.suggestions_visible
        if self.suggestions_visible:
            self.toggle_suggestions_button.config(text="Hide Suggestions")
            self.update_suggestions()
            print("✅ Suggestions enabled")
        else:
            self.toggle_suggestions_button.config(text="Show Suggestions")
            self.display_suggestions([])
            print("❌ Suggestions hidden")
    
    def toggle_translation(self):
        """Toggle translation on/off"""
        self.translation_enabled = not self.translation_enabled
        if self.translation_enabled:
            self.toggle_translation_button.config(text="Pause Translation", style="Warning.TButton")
            print("✅ Translation enabled")
        else:
            self.toggle_translation_button.config(text="Resume Translation", style="Success.TButton")
            print("⏸️  Translation paused")
    
    def load_model_files(self, model_path="sign_language_model.h5", 
                        class_names_path="class_names.json",
                        preprocessing_path="preprocessing_params.json",
                        training_info_path="training_info.json"):
        """Load trained combined ASL/ISL model and associated files"""
        try:
            print("Loading combined ASL/ISL model...")
            self.model = tf.keras.models.load_model(model_path)
            print("✅ Combined model loaded successfully")
            
            with open(class_names_path, 'r') as f:
                self.class_names = json.load(f)
            print(f"✅ Loaded {len(self.class_names)} combined class names")
            
            self.asl_classes = [cls for cls in self.class_names if cls.startswith('ASL_')]
            self.isl_classes = [cls for cls in self.class_names if cls.startswith('ISL_')]
            
            with open(preprocessing_path, 'r') as f:
                self.preprocessing_params = json.load(f)
            print("✅ Preprocessing parameters loaded")
            
            try:
                with open(training_info_path, 'r') as f:
                    self.model_info = json.load(f)
                print("✅ Training info loaded")
                print(f"   📊 Model accuracy: {self.model_info.get('test_accuracy', 'N/A'):.4f}")
                print(f"   🇺🇸 ASL samples: {self.model_info.get('asl_samples', 'N/A')}")
                print(f"   🇮🇳 ISL samples: {self.model_info.get('isl_samples', 'N/A')}")
            except:
                print("⚠️  Training info not available")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading model files: {e}")
            return False
    
    def extract_landmarks(self, image):
        """Extract hand landmarks from image"""
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = self.hands.process(image_rgb)
        image_rgb.flags.writeable = True
        
        landmarks = []
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                hand_coords = []
                for landmark in hand_landmarks.landmark:
                    hand_coords.extend([landmark.x, landmark.y, landmark.z])
                landmarks.extend(hand_coords)
                
                self.mp_drawing.draw_landmarks(
                    image, 
                    hand_landmarks, 
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
        
        if len(landmarks) < 126:
            landmarks.extend([0.0] * (126 - len(landmarks)))
        else:
            landmarks = landmarks[:126]
            
        return np.array(landmarks), image
    
    def preprocess_landmarks(self, landmarks):
        """Normalize landmarks using training parameters"""
        landmarks = landmarks.astype('float32')
        mean = np.array(self.preprocessing_params['mean'])
        std = np.array(self.preprocessing_params['std'])
        
        normalized = (landmarks - mean) / std
        return normalized.reshape(1, -1)
    
    def predict_sign(self, landmarks):
        """Predict sign from landmarks with dataset identification"""
        if self.model is None or not np.any(landmarks):
            return None, 0.0, None
        
        processed_landmarks = self.preprocess_landmarks(landmarks)
        predictions = self.model.predict(processed_landmarks, verbose=0)
        confidence = float(np.max(predictions[0]))
        predicted_class_idx = int(np.argmax(predictions[0]))
        
        if confidence > self.min_confidence:
            predicted_sign = self.class_names[predicted_class_idx]
            
            if predicted_sign.startswith('ASL_'):
                dataset_type = 'ASL'
                clean_sign = predicted_sign[4:]
            elif predicted_sign.startswith('ISL_'):
                dataset_type = 'ISL'
                clean_sign = predicted_sign[4:]
            else:
                dataset_type = 'UNKNOWN'
                clean_sign = predicted_sign
            
            return clean_sign, confidence, dataset_type
        
        return None, confidence, None
    
    def smooth_prediction(self, prediction, confidence, dataset_type=None):
        """Smooth predictions using buffer and stability check"""
        prediction_data = f"{prediction}_{dataset_type}" if prediction and dataset_type else ""
        
        if prediction_data:
            self.prediction_buffer.append(prediction_data)
            self.confidence_buffer.append(confidence)
        else:
            self.prediction_buffer.append("")
            self.confidence_buffer.append(0.0)
        
        if len(self.prediction_buffer) < 5:
            return None, 0.0, None
        
        predictions = list(self.prediction_buffer)
        non_empty_predictions = [p for p in predictions if p]
        
        if not non_empty_predictions:
            return None, 0.0, None
        
        most_common = max(set(non_empty_predictions), 
                         key=non_empty_predictions.count)
        
        stability_ratio = non_empty_predictions.count(most_common) / len(non_empty_predictions)
        
        if stability_ratio >= self.stability_threshold:
            matching_confidences = [self.confidence_buffer[i] 
                                  for i, p in enumerate(predictions) 
                                  if p == most_common]
            avg_confidence = float(np.mean(matching_confidences)) if matching_confidences else 0.0
            
            if '_' in most_common:
                sign, dataset = most_common.rsplit('_', 1)
                return sign, avg_confidence, dataset
            else:
                return most_common, avg_confidence, None
        
        return None, 0.0, None
    
    def add_to_sentence(self, prediction):
        """Add prediction to sentence with timing logic"""
        if not self.translation_enabled:
            return
            
        current_time = time.time()
        
        if (prediction == self.last_prediction and 
            current_time - self.last_prediction_time < self.prediction_cooldown):
            return
        
        if prediction == "SPACE":
            if self.current_sentence and self.current_sentence[-1] != " ":
                self.current_sentence.append(" ")
        elif prediction == "DELETE" or prediction == "CLEAR":
            if self.current_sentence:
                self.current_sentence.pop()
        else:
            self.current_sentence.append(prediction)
        
        self.last_prediction = prediction
        self.last_prediction_time = current_time
        
        self.update_sentence_display()
        self.update_suggestions()
    
    def update_sentence_display(self):
        """Update sentence display in GUI"""
        if self.sentence_text:
            sentence = "".join(self.current_sentence)
            try:
                self.sentence_text.config(state=tk.NORMAL)
                self.sentence_text.delete(1.0, tk.END)
                self.sentence_text.insert(tk.END, sentence)
                self.sentence_text.see(tk.END)
                self.sentence_text.config(state=tk.NORMAL)
            except Exception:
                pass
    
    def clear_sentence(self):
        """Clear current sentence and suggestions"""
        self.current_sentence = []
        self.update_sentence_display()
        self.update_suggestions()
        print("Sentence cleared")
    
    def add_space(self):
        """Add space to sentence"""
        if self.current_sentence and self.current_sentence[-1] != " ":
            self.current_sentence.append(" ")
            self.update_sentence_display()
            self.update_suggestions()
            print("Space added")
    
    def delete_last(self):
        """Delete last character/word"""
        if self.current_sentence:
            self.current_sentence.pop()
            self.update_sentence_display()
            self.update_suggestions()
            print("Last item deleted")
    
    def save_sentence(self):
        """Save current sentence to file"""
        sentence = "".join(self.current_sentence).strip()
        if sentence:
            with open("saved_sentences.txt", "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: {sentence}\n")
            
            words = re.findall(r'\b\w+\b', sentence.lower())
            self.user_dictionary.update(words)
            
            messagebox.showinfo("Saved", f"Sentence saved: {sentence}")
            print(f"💾 Saved: {sentence}")
        else:
            messagebox.showwarning("Warning", "No sentence to save!")
    
    def create_gui(self):
        """Create main GUI with all controls accessible"""
        self.root = tk.Tk()
        self.root.title("Combined ASL/ISL Live Predictor - Full Control")
        self.root.geometry("1100x900")
        self.root.configure(bg='#f0f0f0')
        
        # Configure custom styles
        style = ttk.Style()
        style.configure("Suggestion.TButton", padding=(5, 2), font=("Arial", 10))
        style.configure("Warning.TButton", foreground="orange")
        style.configure("Success.TButton", foreground="green")
        style.configure("Danger.TButton", foreground="red")
        
        # Title
        title_frame = ttk.Frame(self.root)
        title_frame.pack(pady=10)
        
        ttk.Label(title_frame, text="ASL/ISL Live Predictor - Full Control Mode", 
                 font=("Arial", 20, "bold")).pack()
        
        # Model info
        info_frame = ttk.Frame(title_frame)
        info_frame.pack(pady=5)
        
        if hasattr(self, 'asl_classes') and hasattr(self, 'isl_classes'):
            ttk.Label(info_frame, text=f"🇺🇸 ASL: {len(self.asl_classes)} | 🇮🇳 ISL: {len(self.isl_classes)} | 💡 Words: {len(self.common_words)}", 
                     font=("Arial", 11)).pack()
        
        # Camera control buttons
        camera_control_frame = ttk.LabelFrame(self.root, text="Camera Control", padding=10)
        camera_control_frame.pack(pady=5, padx=20, fill=tk.X)
        
        button_container = ttk.Frame(camera_control_frame)
        button_container.pack()
        
        self.start_button = ttk.Button(button_container, text="▶ Start Camera", 
                                       command=self.start_camera_main_thread,
                                       width=20)
        self.start_button.pack(side=tk.LEFT, padx=5)
        
        self.stop_button = ttk.Button(button_container, text="⏹ Stop Camera", 
                                      command=self.stop_camera,
                                      width=20,
                                      state="disabled")
        self.stop_button.pack(side=tk.LEFT, padx=5)
        
        self.toggle_translation_button = ttk.Button(button_container, 
                                                    text="⏸️ Pause Translation",
                                                    command=self.toggle_translation,
                                                    width=20,
                                                    style="Warning.TButton")
        self.toggle_translation_button.pack(side=tk.LEFT, padx=5)
        
        # Current prediction display
        pred_frame = ttk.LabelFrame(self.root, text="Current Prediction", padding=10)
        pred_frame.pack(pady=5, padx=20, fill=tk.X)
        
        self.current_sign_label = ttk.Label(pred_frame, text="---", 
                                           font=("Arial", 24, "bold"), 
                                           foreground="blue")
        self.current_sign_label.pack()
        
        self.confidence_label = ttk.Label(pred_frame, text="Confidence: 0.00", 
                                         font=("Arial", 12))
        self.confidence_label.pack()
        
        self.dataset_label = ttk.Label(pred_frame, text="", 
                                      font=("Arial", 14, "bold"))
        self.dataset_label.pack()
        
        # Word suggestions
        suggestions_container = ttk.LabelFrame(self.root, text="Smart Word Suggestions", padding=5)
        suggestions_container.pack(pady=5, padx=20, fill=tk.X)
        
        suggestion_control = ttk.Frame(suggestions_container)
        suggestion_control.pack(fill=tk.X, pady=2)
        
        self.toggle_suggestions_button = ttk.Button(suggestion_control, 
                                                    text="Hide Suggestions",
                                                    command=self.toggle_suggestions,
                                                    width=20)
        self.toggle_suggestions_button.pack(side=tk.LEFT, padx=5)
        
        ttk.Label(suggestion_control, 
                 text="💡 Click suggestions to auto-complete words", 
                 font=("Arial", 10), 
                 foreground="gray").pack(side=tk.LEFT, padx=10)
        
        self.suggestions_frame = ttk.Frame(suggestions_container)
        self.suggestions_frame.pack(fill=tk.X, expand=True, pady=5)
        
        # Video display
        video_frame = ttk.LabelFrame(self.root, text="Camera Feed", padding=5)
        video_frame.pack(pady=5, padx=20, fill=tk.BOTH, expand=False)
        self.video_label = ttk.Label(video_frame, text="Camera will appear here when started", 
                                     font=("Arial", 12), 
                                     foreground="gray")
        self.video_label.pack()
        
        # Sentence display
        sentence_frame = ttk.LabelFrame(self.root, text="Translated Sentence (Editable)", padding=10)
        sentence_frame.pack(pady=5, padx=20, fill=tk.BOTH, expand=True)
        
        self.sentence_text = scrolledtext.ScrolledText(sentence_frame, 
                                                      height=6, 
                                                      font=("Arial", 14),
                                                      wrap=tk.WORD)
        self.sentence_text.pack(fill=tk.BOTH, expand=True)
        self.sentence_text.bind("<KeyRelease>", lambda e: self.on_sentence_edit())
        
        # Control buttons - always visible
        button_frame = ttk.LabelFrame(self.root, text="Sentence Controls", padding=10)
        button_frame.pack(pady=5, padx=20, fill=tk.X)
        
        btn_row1 = ttk.Frame(button_frame)
        btn_row1.pack(fill=tk.X, pady=2)
        
        ttk.Button(btn_row1, text="🗑️ Clear", command=self.clear_sentence, width=15).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_row1, text="␣ Space", command=self.add_space, width=15).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_row1, text="⌫ Delete", command=self.delete_last, width=15).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_row1, text="💾 Save", command=self.save_sentence, width=15).pack(side=tk.LEFT, padx=5)
        
        btn_row2 = ttk.Frame(button_frame)
        btn_row2.pack(fill=tk.X, pady=2)
        
        ttk.Button(btn_row2, text="➕ Add Custom Word", 
                  command=self.add_custom_word, width=20).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_row2, text="📖 View Dictionary", 
                  command=self.view_dictionary, width=20).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_row2, text="📜 View Saved Sentences", 
                  command=self.view_saved_sentences, width=20).pack(side=tk.LEFT, padx=5)
        
        # Status
        status_frame = ttk.Frame(self.root)
        status_frame.pack(pady=5)
        
        ttk.Label(status_frame, 
                 text="📌 All controls remain active during camera operation", 
                 font=("Arial", 10, "bold"), 
                 foreground="green").pack()
        
        return self.root
    
    def on_sentence_edit(self):
        """Called when user edits sentence manually"""
        try:
            text = self.sentence_text.get(1.0, tk.END).rstrip("\n")
            self.current_sentence = list(text)
        except Exception:
            pass
        self.update_suggestions()
    
    def add_custom_word(self):
        """Add custom word to dictionary"""
        def save_word():
            word = entry.get().strip().lower()
            if word and word.isalpha():
                self.user_dictionary.add(word)
                messagebox.showinfo("Success", f"✅ Added '{word}' to your dictionary!")
                dialog.destroy()
                self.update_suggestions()
                print(f"✅ Added custom word: {word}")
            else:
                messagebox.showwarning("Invalid", "Please enter a valid word (letters only)")
        
        dialog = tk.Toplevel(self.root)
        dialog.title("Add Custom Word")
        dialog.geometry("350x150")
        dialog.grab_set()
        
        ttk.Label(dialog, text="Enter word to add:", font=("Arial", 12)).pack(pady=10)
        entry = ttk.Entry(dialog, font=("Arial", 12))
        entry.pack(pady=5, padx=20, fill=tk.X)
        entry.focus()
        
        ttk.Button(dialog, text="Add Word", command=save_word).pack(pady=10)
        entry.bind('<Return>', lambda e: save_word())
    
    def view_dictionary(self):
        """View user's custom dictionary"""
        dialog = tk.Toplevel(self.root)
        dialog.title("Your Custom Dictionary")
        dialog.geometry("400x350")
        dialog.grab_set()
        
        ttk.Label(dialog, text=f"Custom Words ({len(self.user_dictionary)} words):", 
                 font=("Arial", 14, "bold")).pack(pady=10)
        
        text_widget = scrolledtext.ScrolledText(dialog, height=15, width=40)
        text_widget.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        if self.user_dictionary:
            sorted_words = sorted(self.user_dictionary)
            for word in sorted_words:
                text_widget.insert(tk.END, word + "\n")
        else:
            text_widget.insert(tk.END, "No custom words added yet.\n\n")
            text_widget.insert(tk.END, "Words are automatically added when you save sentences.\n")
            text_widget.insert(tk.END, "You can also add words manually using 'Add Custom Word'.")
        
        text_widget.config(state=tk.DISABLED)
        ttk.Button(dialog, text="Close", command=dialog.destroy).pack(pady=5)
    
    def view_saved_sentences(self):
        """View all saved sentences"""
        dialog = tk.Toplevel(self.root)
        dialog.title("Saved Sentences")
        dialog.geometry("600x400")
        dialog.grab_set()
        
        ttk.Label(dialog, text="Your Saved Sentences:", 
                 font=("Arial", 14, "bold")).pack(pady=10)
        
        text_widget = scrolledtext.ScrolledText(dialog, height=20, width=70, wrap=tk.WORD)
        text_widget.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        try:
            with open("saved_sentences.txt", "r") as f:
                content = f.read()
                if content:
                    text_widget.insert(tk.END, content)
                else:
                    text_widget.insert(tk.END, "No sentences saved yet.")
        except FileNotFoundError:
            text_widget.insert(tk.END, "No sentences saved yet.\n\n")
            text_widget.insert(tk.END, "Use the 'Save' button to save your translated sentences.")
        
        text_widget.config(state=tk.DISABLED)
        
        btn_frame = ttk.Frame(dialog)
        btn_frame.pack(pady=5)
        ttk.Button(btn_frame, text="Close", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Clear All", 
                  command=lambda: self.clear_saved_sentences(dialog)).pack(side=tk.LEFT, padx=5)
    
    def clear_saved_sentences(self, parent_dialog):
        """Clear all saved sentences"""
        if messagebox.askyesno("Confirm", "Are you sure you want to clear all saved sentences?"):
            try:
                with open("saved_sentences.txt", "w") as f:
                    f.write("")
                messagebox.showinfo("Success", "All saved sentences cleared!")
                parent_dialog.destroy()
                print("🗑️ Cleared all saved sentences")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to clear sentences: {e}")
    
    def start_camera_main_thread(self):
        """Start camera in main thread"""
        if not self.running:
            self.running = True
            self.start_button.config(state="disabled")
            self.stop_button.config(state="normal")
            
            self.root.bind("<Escape>", lambda e: self.stop_camera())
            self.root.after(0, self.camera_loop_with_gui)
            print("🎥 Camera started")
    
    def stop_camera(self):
        """Stop camera safely"""
        self.running = False
        print("🎥 Stopping camera...")
    
    def camera_loop_with_gui(self):
        """Camera loop in main thread with GUI updates"""
        if not hasattr(self, 'cap') or self.cap is None:
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            print("📹 Camera initialized")
        
        if not self.running:
            if self.cap:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
            cv2.destroyAllWindows()
            self.start_button.config(state="normal")
            self.stop_button.config(state="disabled")
            
            # Clear video display
            self.video_label.config(image='', text="Camera stopped. Click 'Start Camera' to resume.",
                                   font=("Arial", 12), foreground="gray")
            self.video_image = None
            print("🎥 Camera stopped")
            return
        
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            
            landmarks, annotated_frame = self.extract_landmarks(frame)
            prediction, confidence, dataset_type = self.predict_sign(landmarks)
            
            smooth_pred, smooth_conf, smooth_dataset = self.smooth_prediction(prediction, confidence, dataset_type)
            
            if smooth_pred:
                self.add_to_sentence(smooth_pred)
                
                try:
                    self.current_sign_label.config(text=smooth_pred)
                    self.confidence_label.config(text=f"Confidence: {smooth_conf:.2f}")
                    
                    if smooth_dataset == 'ASL':
                        self.dataset_label.config(text="🇺🇸 American Sign Language", foreground="orange")
                    elif smooth_dataset == 'ISL':
                        self.dataset_label.config(text="🇮🇳 Indian Sign Language", foreground="blue")
                    else:
                        self.dataset_label.config(text="", foreground="black")
                except Exception:
                    pass
            else:
                try:
                    self.current_sign_label.config(text="---")
                    self.confidence_label.config(text="Confidence: 0.00")
                    self.dataset_label.config(text="", foreground="black")
                except Exception:
                    pass
            
            # Add overlays to frame
            if smooth_pred:
                cv2.putText(annotated_frame, f"{smooth_pred}", 
                           (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"Conf: {smooth_conf:.2f}", 
                           (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                if smooth_dataset:
                    dataset_text = "ASL" if smooth_dataset == 'ASL' else "ISL"
                    cv2.putText(annotated_frame, f"{dataset_text}", 
                               (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
            
            # Translation status
            if not self.translation_enabled:
                cv2.putText(annotated_frame, "TRANSLATION PAUSED", 
                           (10, annotated_frame.shape[0] - 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            cv2.putText(annotated_frame, "Press ESC or Stop button to quit", 
                       (10, annotated_frame.shape[0] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Display in GUI
            try:
                img_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(img_rgb)
                imgtk = ImageTk.PhotoImage(image=pil)
                self.video_label.configure(image=imgtk, text="")
                self.video_image = imgtk
            except Exception as e:
                print(f"Frame display error: {e}")
        
        if self.running:
            self.root.after(15, self.camera_loop_with_gui)
        else:
            if self.cap:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
            self.start_button.config(state="normal")
            self.stop_button.config(state="disabled")
            self.video_label.config(image='', text="Camera stopped", 
                                   font=("Arial", 12), foreground="gray")
            self.video_image = None
    
    def run(self):
        """Main run function"""
        print("=" * 60)
        print("Combined ASL/ISL Live Predictor - Full Control Mode")
        print("=" * 60)
        
        if not self.load_model_files():
            print("❌ Failed to load model files. Please ensure all files are present:")
            print("   - sign_language_model.h5")
            print("   - class_names.json")
            print("   - preprocessing_params.json")
            print("   - training_info.json (optional)")
            return
        
        print(f"✅ Model ready: {len(self.class_names)} classes")
        print(f"🇺🇸 ASL: {len(self.asl_classes)} classes")
        print(f"🇮🇳 ISL: {len(self.isl_classes)} classes")
        print(f"💡 Words: {len(self.common_words)} in dictionary")
        print("\n🚀 Starting GUI with full control features...")
        
        root = self.create_gui()
        
        def on_closing():
            self.stop_camera()
            if self.cap:
                try:
                    self.cap.release()
                except Exception:
                    pass
            cv2.destroyAllWindows()
            print("\n👋 Application closed")
            root.destroy()
        
        root.protocol("WM_DELETE_WINDOW", on_closing)
        root.mainloop()

if __name__ == "__main__":
    predictor = CombinedASLISLPredictor()
    predictor.run()




















# #!/usr/bin/env python3
# # Enhanced ASL/ISL Live Predictor with Multi-Language Translation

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
# from googletrans import Translator, LANGUAGES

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
        
#         # Multi-language translation
#         self.translator = Translator()
#         self.target_language = 'en'  # Default: English
#         self.available_languages = self.get_popular_languages()
#         self.translated_text = ""
#         self.auto_translate = True
        
#         # GUI components
#         self.root = None
#         self.current_sign_label = None
#         self.confidence_label = None
#         self.sentence_text = None
#         self.translated_text_widget = None
#         self.language_combo = None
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
        
#     def get_popular_languages(self):
#         """Get list of popular languages for translation"""
#         popular = {
#             'en': 'English',
#             'es': 'Spanish',
#             'fr': 'French',
#             'de': 'German',
#             'it': 'Italian',
#             'pt': 'Portuguese',
#             'ru': 'Russian',
#             'ja': 'Japanese',
#             'ko': 'Korean',
#             'zh-cn': 'Chinese (Simplified)',
#             'zh-tw': 'Chinese (Traditional)',
#             'ar': 'Arabic',
#             'hi': 'Hindi',
#             'bn': 'Bengali',
#             'pa': 'Punjabi',
#             'te': 'Telugu',
#             'mr': 'Marathi',
#             'ta': 'Tamil',
#             'gu': 'Gujarati',
#             'kn': 'Kannada',
#             'ml': 'Malayalam',
#             'ur': 'Urdu',
#             'nl': 'Dutch',
#             'pl': 'Polish',
#             'tr': 'Turkish',
#             'vi': 'Vietnamese',
#             'th': 'Thai',
#             'id': 'Indonesian',
#             'ms': 'Malay',
#             'fil': 'Filipino',
#             'sv': 'Swedish',
#             'no': 'Norwegian',
#             'da': 'Danish',
#             'fi': 'Finnish',
#             'el': 'Greek',
#             'he': 'Hebrew',
#             'fa': 'Persian',
#             'uk': 'Ukrainian',
#             'cs': 'Czech',
#             'ro': 'Romanian',
#             'hu': 'Hungarian',
#         }
#         return popular
    
#     def translate_text(self, text, target_lang='en'):
#         """Translate text to target language"""
#         if not text or not text.strip():
#             return ""
        
#         if target_lang == 'en':
#             return text
        
#         try:
#             translation = self.translator.translate(text, dest=target_lang)
#             return translation.text
#         except Exception as e:
#             print(f"Translation error: {e}")
#             return f"[Translation error: {text}]"
    
#     def update_translation(self):
#         """Update translation display"""
#         if not self.auto_translate or self.target_language == 'en':
#             if self.translated_text_widget:
#                 try:
#                     self.translated_text_widget.config(state=tk.NORMAL)
#                     self.translated_text_widget.delete(1.0, tk.END)
#                     if self.target_language == 'en':
#                         self.translated_text_widget.insert(tk.END, "[Select a language for translation]")
#                     else:
#                         self.translated_text_widget.insert(tk.END, "[Auto-translate disabled]")
#                     self.translated_text_widget.config(state=tk.DISABLED)
#                 except Exception:
#                     pass
#             return
        
#         sentence = "".join(self.current_sentence).strip()
#         if sentence:
#             translated = self.translate_text(sentence, self.target_language)
#             self.translated_text = translated
            
#             if self.translated_text_widget:
#                 try:
#                     self.translated_text_widget.config(state=tk.NORMAL)
#                     self.translated_text_widget.delete(1.0, tk.END)
#                     self.translated_text_widget.insert(tk.END, translated)
#                     self.translated_text_widget.see(tk.END)
#                     self.translated_text_widget.config(state=tk.DISABLED)
#                 except Exception:
#                     pass
#         else:
#             if self.translated_text_widget:
#                 try:
#                     self.translated_text_widget.config(state=tk.NORMAL)
#                     self.translated_text_widget.delete(1.0, tk.END)
#                     self.translated_text_widget.insert(tk.END, "")
#                     self.translated_text_widget.config(state=tk.DISABLED)
#                 except Exception:
#                     pass
    
#     def on_language_change(self, event=None):
#         """Handle language selection change"""
#         if self.language_combo:
#             selected = self.language_combo.get()
#             for code, name in self.available_languages.items():
#                 if name == selected:
#                     self.target_language = code
#                     print(f"🌍 Language changed to: {name} ({code})")
#                     self.update_translation()
#                     break
    
#     def toggle_auto_translate(self):
#         """Toggle automatic translation"""
#         self.auto_translate = not self.auto_translate
#         if self.auto_translate:
#             print("✅ Auto-translate enabled")
#             self.update_translation()
#         else:
#             print("⏸️ Auto-translate disabled")
#             if self.translated_text_widget:
#                 try:
#                     self.translated_text_widget.config(state=tk.NORMAL)
#                     self.translated_text_widget.delete(1.0, tk.END)
#                     self.translated_text_widget.insert(tk.END, "[Auto-translate disabled]")
#                     self.translated_text_widget.config(state=tk.DISABLED)
#                 except Exception:
#                     pass
    
#     def manual_translate(self):
#         """Manually trigger translation"""
#         sentence = "".join(self.current_sentence).strip()
#         if not sentence:
#             messagebox.showwarning("Warning", "No text to translate!")
#             return
        
#         if self.target_language == 'en':
#             messagebox.showinfo("Info", "Please select a target language first!")
#             return
        
#         translated = self.translate_text(sentence, self.target_language)
#         self.translated_text = translated
        
#         if self.translated_text_widget:
#             try:
#                 self.translated_text_widget.config(state=tk.NORMAL)
#                 self.translated_text_widget.delete(1.0, tk.END)
#                 self.translated_text_widget.insert(tk.END, translated)
#                 self.translated_text_widget.config(state=tk.DISABLED)
#             except Exception:
#                 pass
        
#         print(f"✅ Translated to {self.available_languages[self.target_language]}")
    
#     def copy_translation(self):
#         """Copy translation to clipboard"""
#         if self.translated_text:
#             self.root.clipboard_clear()
#             self.root.clipboard_append(self.translated_text)
#             messagebox.showinfo("Success", "Translation copied to clipboard!")
#             print("📋 Translation copied to clipboard")
#         else:
#             messagebox.showwarning("Warning", "No translation to copy!")
    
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
#             self.update_translation()
#             print(f"Applied suggestion: {suggestion}")
#         else:
#             for char in suggestion:
#                 self.current_sentence.append(char)
#             self.current_sentence.append(" ")
#             self.update_sentence_display()
#             self.update_suggestions()
#             self.update_translation()
    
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
#         self.update_translation()
    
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
#         self.update_translation()
#         print("Sentence cleared")
    
#     def add_space(self):
#         """Add space to sentence"""
#         if self.current_sentence and self.current_sentence[-1] != " ":
#             self.current_sentence.append(" ")
#             self.update_sentence_display()
#             self.update_suggestions()
#             self.update_translation()
#             print("Space added")
    
#     def delete_last(self):
#         """Delete last character/word"""
#         if self.current_sentence:
#             self.current_sentence.pop()
#             self.update_sentence_display()
#             self.update_suggestions()
#             self.update_translation()
#             print("Last item deleted")
    
#     def save_sentence(self):
#         """Save current sentence to file"""
#         sentence = "".join(self.current_sentence).strip()
#         translated = self.translated_text.strip() if self.translated_text else ""
        
#         if sentence:
#             with open("saved_sentences.txt", "a", encoding='utf-8') as f:
#                 f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: {sentence}\n")
#                 if translated and self.target_language != 'en':
#                     lang_name = self.available_languages.get(self.target_language, 'Unknown')
#                     f.write(f"   [{lang_name}]: {translated}\n")
#                 f.write("\n")
            
#             words = re.findall(r'\b\w+\b', sentence.lower())
#             self.user_dictionary.update(words)
            
#             messagebox.showinfo("Saved", f"Sentence saved:\n{sentence}\n\n{translated if translated else ''}")
#             print(f"💾 Saved: {sentence}")
#             if translated:
#                 print(f"   Translation: {translated}")
#         else:
#             messagebox.showwarning("Warning", "No sentence to save!")
    
#     def create_gui(self):
#         """Create main GUI with all controls accessible"""
#         self.root = tk.Tk()
#         self.root.title("Combined ASL/ISL Live Predictor - Multi-Language Edition")
#         self.root.geometry("1150x950")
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
        
#         ttk.Label(title_frame, text="ASL/ISL Live Predictor - Multi-Language Edition", 
#                  font=("Arial", 20, "bold")).pack()
        
#         # Model info
#         info_frame = ttk.Frame(title_frame)
#         info_frame.pack(pady=5)
        
#         if hasattr(self, 'asl_classes') and hasattr(self, 'isl_classes'):
#             ttk.Label(info_frame, text=f"🇺🇸 ASL: {len(self.asl_classes)} | 🇮🇳 ISL: {len(self.isl_classes)} | 🌍 Languages: {len(self.available_languages)}", 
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
#                                                       height=4, 
#                                                       font=("Arial", 14),
#                                                       wrap=tk.WORD)
#         self.sentence_text.pack(fill=tk.BOTH, expand=True)
#         self.sentence_text.bind("<KeyRelease>", lambda e: self.on_sentence_edit())
        
#         # Language Translation Section
#         translation_frame = ttk.LabelFrame(self.root, text="🌍 Multi-Language Translation", padding=10)
#         translation_frame.pack(pady=5, padx=20, fill=tk.BOTH, expand=True)
        
#         # Language selection row
#         lang_select_frame = ttk.Frame(translation_frame)
#         lang_select_frame.pack(fill=tk.X, pady=5)
        
#         ttk.Label(lang_select_frame, text="Target Language:", 
#                  font=("Arial", 11, "bold")).pack(side=tk.LEFT, padx=5)
        
#         language_names = sorted(self.available_languages.values())
#         self.language_combo = ttk.Combobox(lang_select_frame, 
#                                           values=language_names,
#                                           state="readonly",
#                                           width=25,
#                                           font=("Arial", 11))
#         self.language_combo.set("English")
#         self.language_combo.pack(side=tk.LEFT, padx=5)
#         self.language_combo.bind("<<ComboboxSelected>>", self.on_language_change)
        
#         ttk.Button(lang_select_frame, text="🔄 Translate Now", 
#                   command=self.manual_translate, width=18).pack(side=tk.LEFT, padx=5)
        
#         ttk.Button(lang_select_frame, text="📋 Copy Translation", 
#                   command=self.copy_translation, width=18).pack(side=tk.LEFT, padx=5)
        
#         # Auto-translate toggle
#         auto_frame = ttk.Frame(translation_frame)
#         auto_frame.pack(fill=tk.X, pady=3)
        
#         self.auto_translate_var = tk.BooleanVar(value=True)
#         ttk.Checkbutton(auto_frame, text="Auto-translate as I sign", 
#                        variable=self.auto_translate_var,
#                        command=self.toggle_auto_translate).pack(side=tk.LEFT, padx=5)
        
#         ttk.Label(auto_frame, 
#                  text="(Translations update automatically when enabled)", 
#                  font=("Arial", 9), 
#                  foreground="gray").pack(side=tk.LEFT, padx=5)
        
#         # Translation display
#         ttk.Label(translation_frame, text="Translation:", 
#                  font=("Arial", 11, "bold")).pack(anchor=tk.W, pady=(5, 2))
        
#         self.translated_text_widget = scrolledtext.ScrolledText(translation_frame, 
#                                                                height=4, 
#                                                                font=("Arial", 14),
#                                                                wrap=tk.WORD,
#                                                                state=tk.DISABLED,
#                                                                bg='#f9f9f9')
#         self.translated_text_widget.pack(fill=tk.BOTH, expand=True)
        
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
#                  text="🌍 Translation powered by Google Translate | All controls remain active during camera operation", 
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
#         self.update_translation()
    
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
#         dialog.geometry("700x450")
#         dialog.grab_set()
        
#         ttk.Label(dialog, text="Your Saved Sentences:", 
#                  font=("Arial", 14, "bold")).pack(pady=10)
        
#         text_widget = scrolledtext.ScrolledText(dialog, height=22, width=80, wrap=tk.WORD)
#         text_widget.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
#         try:
#             with open("saved_sentences.txt", "r", encoding='utf-8') as f:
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
#                 with open("saved_sentences.txt", "w", encoding='utf-8') as f:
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
#         print("=" * 70)
#         print("Combined ASL/ISL Live Predictor - Multi-Language Edition")
#         print("=" * 70)
        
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
#         print(f"🌍 Languages: {len(self.available_languages)} available")
#         print(f"💡 Words: {len(self.common_words)} in dictionary")
#         print("\n🚀 Starting GUI with multi-language translation...")
        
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







# import os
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

# # Translation import
# # Install with: pip install googletrans==4.0.0-rc1
# from googletrans import Translator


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

#         # ===== IMPROVED LETTER DETECTION =====
#         self.current_sentence = []
#         self.last_added_letter = ""
#         self.last_letter_time = 0
#         self.letter_cooldown = 2.0  # Wait 2 seconds before adding same letter again
#         self.min_hold_time = 0.8  # Hold sign for 0.8 seconds before registering
#         self.current_stable_sign = None
#         self.stable_sign_start_time = 0

#         # GUI components
#         self.root = None
#         self.current_sign_label = None
#         self.confidence_label = None
#         self.sentence_text = None
#         self.prediction_queue = queue.Queue()
#         self.hold_progress_label = None  # Visual feedback for holding

#         # Video display
#         self.video_label = None
#         self.photo_image = None
#         self.frame_queue = queue.Queue(maxsize=4)  # frames from camera thread

#         # Word suggestion components
#         self.suggestions_frame = None
#         self.suggestion_buttons = []
#         self.current_word = ""

#         # Camera
#         self.cap = None
#         self.running = False

#         # Translation labels
#         self.hindi_translation_label = None
#         self.marathi_translation_label = None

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
#         current_text = "".join(self.current_sentence)
#         words = current_text.split()

#         if words:
#             last_word = words[-1]
#             if not current_text.endswith(' '):
#                 self.current_word = last_word
#                 suggestions = self.get_word_suggestions(last_word)
#                 self.display_suggestions(suggestions)
#                 return

#         self.current_word = ""
#         self.display_suggestions([])

#     def display_suggestions(self, suggestions):
#         """Display word suggestions in the GUI"""
#         for button in self.suggestion_buttons:
#             button.destroy()
#         self.suggestion_buttons.clear()

#         if not suggestions:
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
#         if self.current_word:
#             current_text = "".join(self.current_sentence)
#             if current_text.endswith(self.current_word):
#                 for _ in range(len(self.current_word)):
#                     if self.current_sentence:
#                         self.current_sentence.pop()

#                 for char in suggestion:
#                     self.current_sentence.append(char)
#                 self.current_sentence.append(" ")
#                 self.user_dictionary.add(suggestion)

#                 self.update_sentence_display()
#                 self.update_suggestions()
#                 self.auto_translate()  # Auto-translate after suggestion
#                 print(f"Applied suggestion: {suggestion}")
#         else:
#             for char in suggestion:
#                 self.current_sentence.append(char)
#             self.current_sentence.append(" ")
#             self.update_sentence_display()
#             self.update_suggestions()
#             self.auto_translate()

#     def load_model_files(self, models_folder="models"):
#         """Load trained combined ASL/ISL model and associated files from a 'models' folder"""
#         try:
#             # Construct file paths inside the models folder
#             model_path = os.path.join(models_folder, "sign_language_model.h5")
#             class_names_path = os.path.join(models_folder, "class_names.json")
#             preprocessing_path = os.path.join(models_folder, "preprocessing_params.json")
#             training_info_path = os.path.join(models_folder, "training_info.json")

#             print(f"📁 Loading model files from: {os.path.abspath(models_folder)}")

#             # Basic checks
#             if not os.path.isdir(models_folder):
#                 raise FileNotFoundError(f"Models folder not found: {models_folder}")

#             if not os.path.exists(model_path):
#                 raise FileNotFoundError(f"Model file not found: {model_path}")
#             if not os.path.exists(class_names_path):
#                 raise FileNotFoundError(f"Class names file not found: {class_names_path}")
#             if not os.path.exists(preprocessing_path):
#                 raise FileNotFoundError(f"Preprocessing params file not found: {preprocessing_path}")

#             # Load the model
#             self.model = tf.keras.models.load_model(model_path)
#             print("✅ Combined model loaded successfully")

#             # Load class names
#             with open(class_names_path, 'r', encoding='utf-8') as f:
#                 self.class_names = json.load(f)
#             print(f"✅ Loaded {len(self.class_names)} combined class names")

#             # Separate ASL/ISL
#             self.asl_classes = [cls for cls in self.class_names if cls.startswith('ASL_')]
#             self.isl_classes = [cls for cls in self.class_names if cls.startswith('ISL_')]

#             # Load preprocessing params
#             with open(preprocessing_path, 'r', encoding='utf-8') as f:
#                 self.preprocessing_params = json.load(f)
#             print("✅ Preprocessing parameters loaded")

#             # Load optional training info
#             try:
#                 if os.path.exists(training_info_path):
#                     with open(training_info_path, 'r', encoding='utf-8') as f:
#                         self.model_info = json.load(f)
#                     print("✅ Training info loaded")
#                     # safe print for test_accuracy
#                     test_acc = self.model_info.get('test_accuracy', None)
#                     if isinstance(test_acc, (int, float)):
#                         print(f"   📊 Model accuracy: {test_acc:.4f}")
#                     else:
#                         print(f"   📊 Model accuracy: {test_acc}")
#                     print(f"   🇺🇸 ASL samples: {self.model_info.get('asl_samples', 'N/A')}")
#                     print(f"   🇮🇳 ISL samples: {self.model_info.get('isl_samples', 'N/A')}")
#                 else:
#                     print("⚠️  training_info.json not found (optional)")
#             except Exception as e:
#                 print(f"⚠️ Training info not available: {e}")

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
#         mean = np.array(self.preprocessing_params.get('mean', [0.0]*len(landmarks)))
#         std = np.array(self.preprocessing_params.get('std', [1.0]*len(landmarks)))
#         # avoid division by zero
#         std[std == 0] = 1.0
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

#         if confidence > self.min_confidence and predicted_class_idx < len(self.class_names):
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
#                           key=non_empty_predictions.count)
#         stability_ratio = non_empty_predictions.count(most_common) / len(non_empty_predictions)

#         if stability_ratio >= self.stability_threshold:
#             matching_confidences = [self.confidence_buffer[i]
#                                     for i, p in enumerate(predictions)
#                                     if p == most_common]
#             avg_confidence = float(np.mean(matching_confidences)) if matching_confidences else 0.0

#             if '_' in most_common:
#                 sign, dataset = most_common.rsplit('_', 1)
#                 return sign, avg_confidence, dataset
#             else:
#                 return most_common, avg_confidence, None

#         return None, 0.0, None

#     def add_to_sentence(self, prediction):
#         """IMPROVED: Add prediction to sentence with proper hold time and cooldown"""
#         current_time = time.time()

#         if not prediction:
#             self.current_stable_sign = None
#             self.stable_sign_start_time = 0
#             return

#         # Handle special commands immediately
#         if prediction == "SPACE":
#             if self.current_sentence and self.current_sentence[-1] != " ":
#                 self.current_sentence.append(" ")
#                 self.update_sentence_display()
#                 self.update_suggestions()
#                 self.auto_translate()
#             self.current_stable_sign = None
#             return

#         elif prediction in ["DELETE", "CLEAR"]:
#             if self.current_sentence:
#                 self.current_sentence.pop()
#                 self.update_sentence_display()
#                 self.update_suggestions()
#                 self.auto_translate()
#             self.current_stable_sign = None
#             return

#         # Track stable sign
#         if self.current_stable_sign != prediction:
#             self.current_stable_sign = prediction
#             self.stable_sign_start_time = current_time
#             return

#         # Check if sign has been held long enough
#         hold_duration = current_time - self.stable_sign_start_time
#         if hold_duration < self.min_hold_time:
#             # Still holding, update progress
#             progress = int((hold_duration / self.min_hold_time) * 100)
#             self.prediction_queue.put({
#                 'prediction': prediction,
#                 'confidence': 0.0,
#                 'dataset': None,
#                 'hold_progress': progress
#             })
#             return

#         # Check cooldown for same letter
#         if prediction == self.last_added_letter:
#             time_since_last = current_time - self.last_letter_time
#             if time_since_last < self.letter_cooldown:
#                 return  # Still in cooldown period

#         # Add letter to sentence
#         self.current_sentence.append(prediction)
#         self.last_added_letter = prediction
#         self.last_letter_time = current_time
#         self.current_stable_sign = None

#         print(f"✅ Added letter: {prediction}")
#         self.update_sentence_display()
#         self.update_suggestions()
#         self.auto_translate()

#     def update_sentence_display(self):
#         """Update sentence display in GUI"""
#         if self.sentence_text:
#             sentence = "".join(self.current_sentence)
#             self.sentence_text.delete(1.0, tk.END)
#             self.sentence_text.insert(tk.END, sentence)
#             self.sentence_text.see(tk.END)

#     def auto_translate(self):
#         """Automatically translate current sentence to Hindi and Marathi"""
#         sentence = "".join(self.current_sentence).strip()
#         if not sentence:
#             if self.hindi_translation_label:
#                 self.hindi_translation_label.config(text="Hindi: ---")
#             if self.marathi_translation_label:
#                 self.marathi_translation_label.config(text="Marathi: ---")
#             return

#         try:
#             translator = Translator()
            
#             # Translate to Hindi
#             hindi_result = translator.translate(sentence, dest='hi')
#             if self.hindi_translation_label:
#                 self.hindi_translation_label.config(text=f"Hindi: {hindi_result.text}")
            
#             # Translate to Marathi
#             marathi_result = translator.translate(sentence, dest='mr')
#             if self.marathi_translation_label:
#                 self.marathi_translation_label.config(text=f"Marathi: {marathi_result.text}")

#         except Exception as e:
#             print(f"Auto-translation error: {e}")

#     def clear_sentence(self):
#         """Clear current sentence and translations"""
#         self.current_sentence = []
#         self.last_added_letter = ""
#         self.current_stable_sign = None
#         self.update_sentence_display()
#         self.update_suggestions()
#         self.auto_translate()
#         print("Sentence cleared")

#     def add_space(self):
#         """Add space to sentence"""
#         if self.current_sentence and self.current_sentence[-1] != " ":
#             self.current_sentence.append(" ")
#             self.update_sentence_display()
#             self.update_suggestions()
#             self.auto_translate()
#             print("Space added")

#     def delete_last(self):
#         """Delete last character/word"""
#         if self.current_sentence:
#             self.current_sentence.pop()
#             self.last_added_letter = ""
#             self.update_sentence_display()
#             self.update_suggestions()
#             self.auto_translate()
#             print("Last item deleted")

#     def save_sentence(self):
#         """Save current sentence to file"""
#         sentence = "".join(self.current_sentence).strip()
#         if sentence:
#             with open("saved_sentences.txt", "a", encoding="utf-8") as f:
#                 timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
#                 f.write(f"{timestamp}: {sentence}\n")
                
#                 # Also save translations
#                 try:
#                     translator = Translator()
#                     hindi = translator.translate(sentence, dest='hi').text
#                     marathi = translator.translate(sentence, dest='mr').text
#                     f.write(f"  Hindi: {hindi}\n")
#                     f.write(f"  Marathi: {marathi}\n\n")
#                 except Exception:
#                     pass

#             words = re.findall(r'\b\w+\b', sentence.lower())
#             self.user_dictionary.update(words)

#             messagebox.showinfo("Saved", f"Sentence saved with translations!")
#         else:
#             messagebox.showwarning("Warning", "No sentence to save!")

#     def create_gui(self):
#         """Create main GUI with translation display and embedded video"""
#         self.root = tk.Tk()
#         self.root.title("ASL/ISL Live Predictor with Auto Translation")
#         self.root.geometry("1100x900")
#         self.root.configure(bg='#f0f0f0')

#         # Bind ESC to stop camera and close
#         self.root.bind('<Escape>', lambda e: self.stop_camera())

#         style = ttk.Style()
#         style.configure("Suggestion.TButton", padding=(5, 2), font=("Arial", 10))

#         # Top layout: title + model info + video
#         top_frame = ttk.Frame(self.root)
#         top_frame.pack(pady=8, padx=8, fill=tk.X)

#         title_frame = ttk.Frame(top_frame)
#         title_frame.pack(side=tk.LEFT, padx=8)
#         ttk.Label(title_frame, text="ASL/ISL Live Predictor with Auto Translation",
#                   font=("Arial", 20, "bold")).pack()
#         info_frame = ttk.Frame(title_frame)
#         info_frame.pack(pady=4)
#         if hasattr(self, 'asl_classes') and hasattr(self, 'isl_classes'):
#             ttk.Label(info_frame, text=f"🇺🇸 ASL: {len(self.asl_classes)} | 🇮🇳 ISL: {len(self.isl_classes)}",
#                       font=("Arial", 12)).pack()

#         # Video display on the right
#         video_frame = ttk.Frame(top_frame)
#         video_frame.pack(side=tk.RIGHT, padx=8)
#         self.video_label = ttk.Label(video_frame)
#         self.video_label.pack()

#         # Current prediction
#         pred_frame = ttk.LabelFrame(self.root, text="Current Sign", padding=10)
#         pred_frame.pack(pady=10, padx=20, fill=tk.X)

#         self.current_sign_label = ttk.Label(pred_frame, text="---",
#                                            font=("Arial", 24, "bold"),
#                                            foreground="blue")
#         self.current_sign_label.pack()

#         self.confidence_label = ttk.Label(pred_frame, text="Confidence: 0.00",
#                                          font=("Arial", 12))
#         self.confidence_label.pack()

#         self.hold_progress_label = ttk.Label(pred_frame, text="",
#                                             font=("Arial", 10),
#                                             foreground="orange")
#         self.hold_progress_label.pack()

#         # Word suggestions
#         suggestions_container = ttk.LabelFrame(self.root, text="Smart Word Suggestions", padding=5)
#         suggestions_container.pack(pady=5, padx=20, fill=tk.X)

#         self.suggestions_frame = ttk.Frame(suggestions_container)
#         self.suggestions_frame.pack(fill=tk.X, expand=True)

#         ttk.Label(suggestions_container,
#                   text="💡 Click suggested words to auto-complete",
#                   font=("Arial", 10),
#                   foreground="gray").pack(pady=2)

#         # Sentence display
#         sentence_frame = ttk.LabelFrame(self.root, text="Your Sentence", padding=10)
#         sentence_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)

#         self.sentence_text = scrolledtext.ScrolledText(sentence_frame,
#                                                       height=5,
#                                                       font=("Arial", 14),
#                                                       wrap=tk.WORD)
#         self.sentence_text.pack(fill=tk.BOTH, expand=True)

#         # Translation display
#         translation_frame = ttk.LabelFrame(self.root, text="Live Translations", padding=10)
#         translation_frame.pack(pady=10, padx=20, fill=tk.X)

#         self.hindi_translation_label = ttk.Label(translation_frame,
#                                                  text="Hindi: ---",
#                                                  font=("Arial", 12),
#                                                  foreground="darkgreen",
#                                                  wraplength=900)
#         self.hindi_translation_label.pack(pady=5, anchor="w")

#         self.marathi_translation_label = ttk.Label(translation_frame,
#                                                    text="Marathi: ---",
#                                                    font=("Arial", 12),
#                                                    foreground="darkblue",
#                                                    wraplength=900)
#         self.marathi_translation_label.pack(pady=5, anchor="w")

#         # Control buttons
#         button_frame = ttk.Frame(self.root)
#         button_frame.pack(pady=10)

#         ttk.Button(button_frame, text="Start Camera", command=self.start_camera_thread).pack(side=tk.LEFT, padx=5)
#         ttk.Button(button_frame, text="Stop Camera", command=self.stop_camera).pack(side=tk.LEFT, padx=5)
#         ttk.Button(button_frame, text="Clear", command=self.clear_sentence).pack(side=tk.LEFT, padx=5)
#         ttk.Button(button_frame, text="Space", command=self.add_space).pack(side=tk.LEFT, padx=5)
#         ttk.Button(button_frame, text="Delete", command=self.delete_last).pack(side=tk.LEFT, padx=5)
#         ttk.Button(button_frame, text="Save", command=self.save_sentence).pack(side=tk.LEFT, padx=5)

#         # Instructions
#         status_frame = ttk.Frame(self.root)
#         status_frame.pack(pady=5)

#         ttk.Label(status_frame,
#                   text=f"⏱️ Hold each sign for {self.min_hold_time}s | ⏸️ Wait {self.letter_cooldown}s before repeating",
#                   font=("Arial", 10),
#                   foreground="blue").pack()
#         ttk.Label(status_frame,
#                   text="Press ESC to stop camera and close window",
#                   font=("Arial", 10),
#                   foreground="red").pack()

#         # Start GUI updater for frames and predictions
#         self.root.after(100, self.update_gui_from_queue)
#         self.root.after(30, self.update_video_frame)  # video updater

#         return self.root

#     def start_camera_thread(self):
#         """Start camera in separate thread"""
#         if not self.running:
#             self.running = True
#             camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
#             camera_thread.start()
#             print("🎥 Camera thread started.")

#     def stop_camera(self):
#         """Stop camera safely"""
#         if self.running:
#             print("🛑 Stopping camera...")
#         self.running = False
#         # release will be done in camera thread; but try to release here too
#         try:
#             if self.cap:
#                 self.cap.release()
#                 self.cap = None
#         except Exception:
#             pass

#     def camera_loop(self):
#         """Main camera loop (background thread). Puts annotated frames into frame_queue."""
#         try:
#             self.cap = cv2.VideoCapture(0, cv2.CAP_V4L2) if os.name != 'nt' else cv2.VideoCapture(0)
#             if not self.cap or not self.cap.isOpened():
#                 # fallback simple open
#                 self.cap = cv2.VideoCapture(0)

#             # Prefer a sensible size
#             try:
#                 self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
#                 self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
#             except Exception:
#                 pass

#             print("🎥 Camera started. Processing frames...")

#             while self.running:
#                 ret, frame = self.cap.read()
#                 if not ret:
#                     time.sleep(0.05)
#                     continue

#                 frame = cv2.flip(frame, 1)  # mirror view
#                 landmarks, annotated_frame = self.extract_landmarks(frame)
#                 prediction, confidence, dataset_type = self.predict_sign(landmarks)
#                 smooth_pred, smooth_conf, smooth_dataset = self.smooth_prediction(prediction, confidence, dataset_type)

#                 # Process prediction (add to sentence with hold/cooldown)
#                 # NOTE: add_to_sentence updates queues for GUI progress but does not touch Tk calls
#                 self.add_to_sentence(smooth_pred)

#                 # Send prediction/stats to GUI queue
#                 if smooth_pred:
#                     try:
#                         self.prediction_queue.put_nowait({
#                             'prediction': smooth_pred,
#                             'confidence': smooth_conf,
#                             'dataset': smooth_dataset,
#                             'hold_progress': 100
#                         })
#                     except queue.Full:
#                         pass
#                 else:
#                     try:
#                         self.prediction_queue.put_nowait({
#                             'prediction': "---",
#                             'confidence': 0.0,
#                             'dataset': None,
#                             'hold_progress': 0
#                         })
#                     except queue.Full:
#                         pass

#                 # Annotate frame with overlay text
#                 display_frame = annotated_frame.copy()
#                 if smooth_pred:
#                     cv2.putText(display_frame, f"{smooth_pred}", (10, 40),
#                                 cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2, cv2.LINE_AA)
#                     cv2.putText(display_frame, f"Confidence: {smooth_conf:.2f}", (10, 80),
#                                 cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)
#                 cv2.putText(display_frame, f"Hold sign for {self.min_hold_time}s | Press ESC to stop",
#                             (10, display_frame.shape[0] - 20),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

#                 # Convert BGR -> RGB -> PIL image
#                 try:
#                     rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
#                     pil_img = Image.fromarray(rgb)
#                     # Resize to reasonable display size if needed
#                     pil_img = pil_img.resize((480, 360), Image.ANTIALIAS)
#                 except Exception:
#                     pil_img = None

#                 # Put into frame queue (replace old if full)
#                 try:
#                     if pil_img is not None:
#                         if self.frame_queue.full():
#                             try:
#                                 _ = self.frame_queue.get_nowait()
#                             except Exception:
#                                 pass
#                         self.frame_queue.put_nowait(pil_img)
#                 except Exception:
#                     pass

#             # Release capture when loop ends
#             if self.cap:
#                 try:
#                     self.cap.release()
#                 except Exception:
#                     pass
#                 self.cap = None

#             print("🎥 Camera thread stopped.")

#         except Exception as e:
#             print(f"Camera loop exception: {e}")
#             self.running = False
#             try:
#                 if self.cap:
#                     self.cap.release()
#             except Exception:
#                 pass

#     def update_video_frame(self):
#         """Called on main thread to update video_label from frame_queue"""
#         try:
#             if not self.frame_queue.empty():
#                 pil_img = self.frame_queue.get_nowait()
#                 self.photo_image = ImageTk.PhotoImage(pil_img)
#                 if self.video_label:
#                     self.video_label.config(image=self.photo_image)
#         except queue.Empty:
#             pass
#         except Exception as e:
#             # any GUI exceptions should not crash the app
#             print(f"Video update error: {e}")

#         # schedule next update
#         if self.root:
#             self.root.after(30, self.update_video_frame)

#     def update_gui_from_queue(self):
#         """Update GUI from prediction queue"""
#         try:
#             while not self.prediction_queue.empty():
#                 data = self.prediction_queue.get_nowait()
#                 if self.current_sign_label:
#                     self.current_sign_label.config(text=data['prediction'])
#                 if self.confidence_label:
#                     self.confidence_label.config(text=f"Confidence: {data['confidence']:.2f}")
                
#                 # Show hold progress
#                 if 'hold_progress' in data and data['hold_progress'] > 0 and data['hold_progress'] < 100:
#                     if self.hold_progress_label:
#                         self.hold_progress_label.config(text=f"Hold: {'█' * (data['hold_progress']//10)}")
#                 else:
#                     if self.hold_progress_label:
#                         self.hold_progress_label.config(text="")

#         except queue.Empty:
#             pass
#         except Exception as e:
#             print(f"GUI queue update error: {e}")

#         if self.root:
#             self.root.after(100, self.update_gui_from_queue)

#     def run(self):
#         """Main run function"""
#         print("=== ASL/ISL Live Predictor with Auto Translation ===")

#         # Load from models/ folder by default
#         if not self.load_model_files(models_folder="models"):
#             print("❌ Failed to load model files (expected in ./models/). Please check files and try again.")
#             return

#         print(f"✅ Model ready: {len(self.class_names)} classes")
#         print(f"⏱️  Hold time: {self.min_hold_time}s | Cooldown: {self.letter_cooldown}s")

#         root = self.create_gui()

#         def on_closing():
#             self.stop_camera()
#             # give a short moment for camera thread to release
#             time.sleep(0.2)
#             try:
#                 if self.cap:
#                     self.cap.release()
#             except Exception:
#                 pass
#             cv2.destroyAllWindows()
#             root.destroy()

#         root.protocol("WM_DELETE_WINDOW", on_closing)
#         root.mainloop()


# if __name__ == "__main__":
#     predictor = CombinedASLISLPredictor()
#     predictor.run()






















# #!/usr/bin/env python3
# """Enhanced ASL/ISL Predictor with Translation and Full Controls"""

# import os
# import sys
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

# # Translation import
# # pip install googletrans==4.0.0-rc1
# from googletrans import Translator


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

#         # Letter detection
#         self.current_sentence = []
#         self.last_added_letter = ""
#         self.last_letter_time = 0
#         self.letter_cooldown = 2.0
#         self.min_hold_time = 0.8
#         self.current_stable_sign = None
#         self.stable_sign_start_time = 0

#         # GUI components
#         self.root = None
#         self.current_sign_label = None
#         self.confidence_label = None
#         self.sentence_text = None
#         self.prediction_queue = queue.Queue()
#         self.hold_progress_label = None

#         # Video display
#         self.video_label = None
#         self.photo_image = None
#         self.frame_queue = queue.Queue(maxsize=4)

#         # Word suggestion components
#         self.suggestions_frame = None
#         self.suggestion_buttons = []
#         self.current_word = ""
#         self.suggestions_visible = True

#         # Camera
#         self.cap = None
#         self.running = False
#         self.camera_thread = None

#         # Translation controls
#         self.translation_enabled = True
#         self.translation_queue = queue.Queue(maxsize=4)
#         self.translator_thread = None
#         self.translator_stop = threading.Event()

#         # Translation labels
#         self.hindi_translation_label = None
#         self.marathi_translation_label = None

#         # Control buttons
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
#         if self.current_word:
#             current_text = "".join(self.current_sentence)
#             if current_text.endswith(self.current_word):
#                 for _ in range(len(self.current_word)):
#                     if self.current_sentence:
#                         self.current_sentence.pop()

#                 for char in suggestion:
#                     self.current_sentence.append(char)
#                 self.current_sentence.append(" ")
#                 self.user_dictionary.add(suggestion)

#                 self.update_sentence_display()
#                 self.update_suggestions()
#                 self.auto_translate()
#                 print(f"Applied suggestion: {suggestion}")
#         else:
#             for char in suggestion:
#                 self.current_sentence.append(char)
#             self.current_sentence.append(" ")
#             self.update_sentence_display()
#             self.update_suggestions()
#             self.auto_translate()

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
#             self.toggle_translation_button.config(text="⏸ Pause Translation")
#             self.auto_translate()  # Translate current text
#             print("✅ Translation enabled")
#         else:
#             self.toggle_translation_button.config(text="▶ Resume Translation")
#             print("⏸️ Translation paused")

#     def load_model_files(self, models_folder="models"):
#         """Load trained combined ASL/ISL model and associated files"""
#         try:
#             model_path = os.path.join(models_folder, "sign_language_model.h5")
#             class_names_path = os.path.join(models_folder, "class_names.json")
#             preprocessing_path = os.path.join(models_folder, "preprocessing_params.json")
#             training_info_path = os.path.join(models_folder, "training_info.json")

#             print(f"📁 Loading model files from: {os.path.abspath(models_folder)}")

#             if not os.path.isdir(models_folder):
#                 raise FileNotFoundError(f"Models folder not found: {models_folder}")
#             if not os.path.exists(model_path):
#                 raise FileNotFoundError(f"Model file not found: {model_path}")
#             if not os.path.exists(class_names_path):
#                 raise FileNotFoundError(f"Class names file not found: {class_names_path}")
#             if not os.path.exists(preprocessing_path):
#                 raise FileNotFoundError(f"Preprocessing params file not found: {preprocessing_path}")

#             self.model = tf.keras.models.load_model(model_path)
#             print("✅ Combined model loaded successfully")

#             with open(class_names_path, 'r', encoding='utf-8') as f:
#                 self.class_names = json.load(f)
#             print(f"✅ Loaded {len(self.class_names)} combined class names")

#             self.asl_classes = [cls for cls in self.class_names if cls.startswith('ASL_')]
#             self.isl_classes = [cls for cls in self.class_names if cls.startswith('ISL_')]

#             with open(preprocessing_path, 'r', encoding='utf-8') as f:
#                 self.preprocessing_params = json.load(f)
#             print("✅ Preprocessing parameters loaded")

#             try:
#                 if os.path.exists(training_info_path):
#                     with open(training_info_path, 'r', encoding='utf-8') as f:
#                         self.model_info = json.load(f)
#                     print("✅ Training info loaded")
#             except Exception as e:
#                 print(f"⚠️ Training info not available: {e}")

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
#         mean = np.array(self.preprocessing_params.get('mean', [0.0]*len(landmarks)))
#         std = np.array(self.preprocessing_params.get('std', [1.0]*len(landmarks)))
#         std[std == 0] = 1.0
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

#         if confidence > self.min_confidence and predicted_class_idx < len(self.class_names):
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
#                           key=non_empty_predictions.count)
#         stability_ratio = non_empty_predictions.count(most_common) / len(non_empty_predictions)

#         if stability_ratio >= self.stability_threshold:
#             matching_confidences = [self.confidence_buffer[i]
#                                     for i, p in enumerate(predictions)
#                                     if p == most_common]
#             avg_confidence = float(np.mean(matching_confidences)) if matching_confidences else 0.0

#             if '_' in most_common:
#                 sign, dataset = most_common.rsplit('_', 1)
#                 return sign, avg_confidence, dataset
#             else:
#                 return most_common, avg_confidence, None

#         return None, 0.0, None

#     def add_to_sentence(self, prediction):
#         """Add prediction to sentence with proper hold time and cooldown"""
#         current_time = time.time()

#         if not prediction:
#             self.current_stable_sign = None
#             self.stable_sign_start_time = 0
#             return

#         # Handle special commands immediately
#         if prediction == "SPACE":
#             if self.current_sentence and self.current_sentence[-1] != " ":
#                 self.current_sentence.append(" ")
#                 self.update_sentence_display()
#                 self.update_suggestions()
#                 self.auto_translate()
#             self.current_stable_sign = None
#             return

#         elif prediction in ["DELETE", "CLEAR"]:
#             if self.current_sentence:
#                 self.current_sentence.pop()
#                 self.update_sentence_display()
#                 self.update_suggestions()
#                 self.auto_translate()
#             self.current_stable_sign = None
#             return

#         # Track stable sign
#         if self.current_stable_sign != prediction:
#             self.current_stable_sign = prediction
#             self.stable_sign_start_time = current_time
#             return

#         # Check if sign has been held long enough
#         hold_duration = current_time - self.stable_sign_start_time
#         if hold_duration < self.min_hold_time:
#             progress = int((hold_duration / self.min_hold_time) * 100)
#             try:
#                 self.prediction_queue.put_nowait({
#                     'prediction': prediction,
#                     'confidence': 0.0,
#                     'dataset': None,
#                     'hold_progress': progress
#                 })
#             except queue.Full:
#                 pass
#             return

#         # Check cooldown for same letter
#         if prediction == self.last_added_letter:
#             time_since_last = current_time - self.last_letter_time
#             if time_since_last < self.letter_cooldown:
#                 return

#         # Add letter to sentence
#         self.current_sentence.append(prediction)
#         self.last_added_letter = prediction
#         self.last_letter_time = current_time
#         self.current_stable_sign = None

#         print(f"✅ Added letter: {prediction}")
#         self.update_sentence_display()
#         self.update_suggestions()
#         self.auto_translate()

#     def update_sentence_display(self):
#         """Update sentence display in GUI"""
#         if self.sentence_text:
#             sentence = "".join(self.current_sentence)
#             try:
#                 self.sentence_text.delete(1.0, tk.END)
#                 self.sentence_text.insert(tk.END, sentence)
#                 self.sentence_text.see(tk.END)
#             except Exception:
#                 pass

#     def _translation_worker(self):
#         """Background translator worker"""
#         translator = Translator()
#         while not self.translator_stop.is_set():
#             try:
#                 sentence = self.translation_queue.get(timeout=0.5)
#             except queue.Empty:
#                 continue

#             if not sentence:
#                 if self.root:
#                     self.root.after(0, lambda: (
#                         self.hindi_translation_label.config(text="Hindi: ---") if self.hindi_translation_label else None,
#                         self.marathi_translation_label.config(text="Marathi: ---") if self.marathi_translation_label else None
#                     ))
#                 continue

#             try:
#                 hindi_result = translator.translate(sentence, dest='hi')
#                 marathi_result = translator.translate(sentence, dest='mr')
#                 if self.root:
#                     self.root.after(0, lambda hi=hindi_result.text, mr=marathi_result.text: (
#                         self.hindi_translation_label.config(text=f"Hindi: {hi}") if self.hindi_translation_label else None,
#                         self.marathi_translation_label.config(text=f"Marathi: {mr}") if self.marathi_translation_label else None
#                     ))
#             except Exception as e:
#                 print(f"Translation error: {e}")
#             finally:
#                 try:
#                     self.translation_queue.task_done()
#                 except Exception:
#                     pass

#     def auto_translate(self):
#         """Queue the current sentence for translation"""
#         if not self.translation_enabled:
#             return

#         sentence = "".join(self.current_sentence).strip()
#         try:
#             if self.translation_queue.full():
#                 try:
#                     _ = self.translation_queue.get_nowait()
#                     self.translation_queue.task_done()
#                 except Exception:
#                     pass
#             self.translation_queue.put_nowait(sentence)
#         except Exception as e:
#             print(f"Translation enqueue error: {e}")

#     def clear_sentence(self):
#         """Clear current sentence and translations"""
#         self.current_sentence = []
#         self.last_added_letter = ""
#         self.current_stable_sign = None
#         self.update_sentence_display()
#         self.update_suggestions()
#         self.auto_translate()
#         print("Sentence cleared")

#     def add_space(self):
#         """Add space to sentence"""
#         if self.current_sentence and self.current_sentence[-1] != " ":
#             self.current_sentence.append(" ")
#             self.update_sentence_display()
#             self.update_suggestions()
#             self.auto_translate()
#             print("Space added")

#     def delete_last(self):
#         """Delete last character/word"""
#         if self.current_sentence:
#             self.current_sentence.pop()
#             self.last_added_letter = ""
#             self.update_sentence_display()
#             self.update_suggestions()
#             self.auto_translate()
#             print("Last item deleted")

#     def save_sentence(self):
#         """Save current sentence to file"""
#         sentence = "".join(self.current_sentence).strip()
#         if sentence:
#             with open("saved_sentences.txt", "a", encoding="utf-8") as f:
#                 timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
#                 f.write(f"{timestamp}: {sentence}\n")
#                 try:
#                     translator = Translator()
#                     hindi = translator.translate(sentence, dest='hi').text
#                     marathi = translator.translate(sentence, dest='mr').text
#                     f.write(f"  Hindi: {hindi}\n")
#                     f.write(f"  Marathi: {marathi}\n\n")
#                 except Exception:
#                     pass

#             words = re.findall(r'\b\w+\b', sentence.lower())
#             self.user_dictionary.update(words)

#             messagebox.showinfo("Saved", "Sentence saved with translations!")
#         else:
#             messagebox.showwarning("Warning", "No sentence to save!")

#     def add_custom_word(self):
#         """Add custom word to dictionary"""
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
#         """Create main GUI with ALL controls ALWAYS visible and accessible"""
#         self.root = tk.Tk()
#         self.root.title("ASL/ISL Live Predictor - Full Control")
#         self.root.geometry("1200x900")
#         self.root.configure(bg='#f0f0f0')

#         style = ttk.Style()
#         style.configure("Suggestion.TButton", padding=(5, 2), font=("Arial", 10))

#         # ===== TOP SECTION: Title & Info =====
#         title_frame = ttk.Frame(self.root)
#         title_frame.pack(pady=8, fill=tk.X)

#         ttk.Label(title_frame, text="ASL/ISL Live Predictor with Translation - Full Control",
#                  font=("Arial", 18, "bold")).pack()

#         info_frame = ttk.Frame(title_frame)
#         info_frame.pack(pady=3)
#         if hasattr(self, 'asl_classes') and hasattr(self, 'isl_classes'):
#             ttk.Label(info_frame, text=f"🇺🇸 ASL: {len(self.asl_classes)} | 🇮🇳 ISL: {len(self.isl_classes)}",
#                      font=("Arial", 11)).pack()

#         # ===== CAMERA & TRANSLATION CONTROLS (ALWAYS VISIBLE) =====
#         camera_control_frame = ttk.LabelFrame(self.root, text="🎥 Camera & Translation Control", padding=8)
#         camera_control_frame.pack(pady=5, padx=15, fill=tk.X)

#         cam_btn_container = ttk.Frame(camera_control_frame)
#         cam_btn_container.pack()

#         self.start_button = ttk.Button(cam_btn_container, text="▶ Start Camera",
#                                        command=self.start_camera_thread,
#                                        width=16)
#         self.start_button.pack(side=tk.LEFT, padx=4)

#         self.stop_button = ttk.Button(cam_btn_container, text="⏹ Stop Camera",
#                                       command=self.stop_camera,
#                                       width=16)
#         self.stop_button.pack(side=tk.LEFT, padx=4)

#         self.toggle_translation_button = ttk.Button(cam_btn_container,
#                                                     text="⏸ Pause Translation",
#                                                     command=self.toggle_translation,
#                                                     width=18)
#         self.toggle_translation_button.pack(side=tk.LEFT, padx=4)

#         self.toggle_suggestions_button = ttk.Button(cam_btn_container,
#                                                     text="Hide Suggestions",
#                                                     command=self.toggle_suggestions,
#                                                     width=16)
#         self.toggle_suggestions_button.pack(side=tk.LEFT, padx=4)

#         # ===== CURRENT PREDICTION DISPLAY =====
#         pred_frame = ttk.LabelFrame(self.root, text="📊 Current Sign Detection", padding=8)
#         pred_frame.pack(pady=5, padx=15, fill=tk.X)

#         self.current_sign_label = ttk.Label(pred_frame, text="---",
#                                            font=("Arial", 22, "bold"),
#                                            foreground="blue")
#         self.current_sign_label.pack()

#         self.confidence_label = ttk.Label(pred_frame, text="Confidence: 0.00",
#                                          font=("Arial", 11))
#         self.confidence_label.pack()

#         self.hold_progress_label = ttk.Label(pred_frame, text="",
#                                             font=("Arial", 10),
#                                             foreground="orange")
#         self.hold_progress_label.pack()

#         # ===== WORD SUGGESTIONS (ALWAYS VISIBLE) =====
#         suggestions_container = ttk.LabelFrame(self.root, text="💡 Smart Word Suggestions", padding=5)
#         suggestions_container.pack(pady=5, padx=15, fill=tk.X)

#         ttk.Label(suggestions_container,
#                  text="Click suggested words to auto-complete",
#                  font=("Arial", 9),
#                  foreground="gray").pack(pady=2)

#         self.suggestions_frame = ttk.Frame(suggestions_container)
#         self.suggestions_frame.pack(fill=tk.X, expand=True, pady=3)

#         # ===== VIDEO DISPLAY (COLLAPSIBLE) =====
#         self.video_container = ttk.LabelFrame(self.root, text="📹 Camera Feed", padding=5)
#         # Don't pack initially - will pack/unpack based on camera state
        
#         self.video_label = ttk.Label(self.video_container, text="Camera starting...",
#                                      font=("Arial", 11), foreground="gray")
#         self.video_label.pack()

#         # ===== SENTENCE DISPLAY (ALWAYS VISIBLE) =====
#         sentence_frame = ttk.LabelFrame(self.root, text="✍️ Your Sentence", padding=8)
#         sentence_frame.pack(pady=5, padx=15, fill=tk.BOTH, expand=True)

#         self.sentence_text = scrolledtext.ScrolledText(sentence_frame,
#                                                       height=5,
#                                                       font=("Arial", 13),
#                                                       wrap=tk.WORD)
#         self.sentence_text.pack(fill=tk.BOTH, expand=True)

#         # ===== TRANSLATION DISPLAY (ALWAYS VISIBLE) =====
#         translation_frame = ttk.LabelFrame(self.root, text="🌐 Live Translations", padding=8)
#         translation_frame.pack(pady=5, padx=15, fill=tk.X)

#         self.hindi_translation_label = ttk.Label(translation_frame,
#                                                  text="Hindi: ---",
#                                                  font=("Arial", 12),
#                                                  foreground="darkgreen",
#                                                  wraplength=1000)
#         self.hindi_translation_label.pack(pady=3, anchor="w")

#         self.marathi_translation_label = ttk.Label(translation_frame,
#                                                    text="Marathi: ---",
#                                                    font=("Arial", 12),
#                                                    foreground="darkblue",
#                                                    wraplength=1000)
#         self.marathi_translation_label.pack(pady=3, anchor="w")

#         # ===== SENTENCE CONTROL BUTTONS (ALWAYS VISIBLE & ENABLED) =====
#         control_frame = ttk.LabelFrame(self.root, text="⚙️ Sentence Controls (Always Active)", padding=8)
#         control_frame.pack(pady=5, padx=15, fill=tk.X)

#         row1 = ttk.Frame(control_frame)
#         row1.pack(fill=tk.X, pady=2)

#         ttk.Button(row1, text="🗑️ Clear", command=self.clear_sentence, width=14).pack(side=tk.LEFT, padx=3)
#         ttk.Button(row1, text="␣ Add Space", command=self.add_space, width=14).pack(side=tk.LEFT, padx=3)
#         ttk.Button(row1, text="⌫ Delete Last", command=self.delete_last, width=14).pack(side=tk.LEFT, padx=3)
#         ttk.Button(row1, text="💾 Save Sentence", command=self.save_sentence, width=14).pack(side=tk.LEFT, padx=3)

#         row2 = ttk.Frame(control_frame)
#         row2.pack(fill=tk.X, pady=2)

#         ttk.Button(row2, text="➕ Add Custom Word", command=self.add_custom_word, width=20).pack(side=tk.LEFT, padx=3)
#         ttk.Button(row2, text="📖 View Dictionary", command=self.view_dictionary, width=20).pack(side=tk.LEFT, padx=3)
#         ttk.Button(row2, text="📜 View Saved Sentences", command=self.view_saved_sentences, width=20).pack(side=tk.LEFT, padx=3)

#         # ===== STATUS BAR (ALWAYS VISIBLE) =====
#         status_frame = ttk.Frame(self.root, relief=tk.SUNKEN, borderwidth=1)
#         status_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=3)

#         ttk.Label(status_frame,
#                  text=f"⏱️ Hold Time: {self.min_hold_time}s | ⏸️ Cooldown: {self.letter_cooldown}s | 📌 ALL FEATURES WORK WITH OR WITHOUT CAMERA",
#                  font=("Arial", 10, "bold"),
#                  foreground="green").pack(pady=3)

#         # Start GUI updaters
#         self.root.after(100, self.update_gui_from_queue)
#         self.root.after(30, self.update_video_frame)

#         return self.root

#     def start_camera_thread(self):
#         """Start camera in separate thread"""
#         if not self.running:
#             self.running = True
#             self.start_button.config(state="disabled")
#             self.stop_button.config(state="normal")
#             self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
#             self.camera_thread.start()
#             print("🎥 Camera thread started.")

#     def stop_camera(self):
#         """Stop camera and hide video feed"""
#         if not self.running:
#             print("⚠️ Camera already stopped")
#             return
            
#         print("🛑 Stopping camera...")
#         self.running = False

#         # Wait for camera thread to finish
#         try:
#             if self.camera_thread is not None and self.camera_thread.is_alive():
#                 self.camera_thread.join(timeout=2.0)
#         except Exception as e:
#             print(f"Thread join error: {e}")

#         # Small delay for macOS camera cleanup
#         time.sleep(0.3)

#         # Hide video container (camera disappears!)
#         try:
#             self.video_container.pack_forget()
#         except Exception:
#             pass

#         # Clear video image
#         try:
#             self.video_label.config(image='', text="Camera stopped")
#             self.photo_image = None
#         except Exception:
#             pass

#         # Reset prediction display
#         try:
#             self.current_sign_label.config(text="---")
#             self.confidence_label.config(text="Confidence: 0.00")
#             self.hold_progress_label.config(text="")
#         except Exception:
#             pass

#         print("🎥 Camera stopped (video feed hidden, GUI fully functional)")

#     def open_capture(self):
#         """Open cv2 capture with platform-appropriate backends"""
#         backends = []
#         if sys.platform == "darwin":
#             backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
#         elif os.name == 'nt':
#             backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
#         else:
#             backends = [cv2.CAP_V4L2, cv2.CAP_ANY]

#         for b in backends:
#             try:
#                 cap = cv2.VideoCapture(0, b) if b is not None else cv2.VideoCapture(0)
#                 if cap is not None and cap.isOpened():
#                     return cap
#                 if cap is not None:
#                     cap.release()
#             except Exception:
#                 pass

#         try:
#             cap = cv2.VideoCapture(0)
#             if cap is not None and cap.isOpened():
#                 return cap
#             if cap is not None:
#                 cap.release()
#         except Exception:
#             pass

#         return None

#     def camera_loop(self):
#         """Main camera loop (background thread) - macOS safe version"""
#         cap_local = None
#         try:
#             cap_local = self.open_capture()
#             if not cap_local:
#                 print("❌ Camera open failed")
#                 self.running = False
#                 return

#             # Store in instance variable
#             self.cap = cap_local

#             try:
#                 cap_local.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
#                 cap_local.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
#             except Exception:
#                 pass

#             print("🎥 Camera started. Processing frames...")

#             frame_count = 0
#             while self.running:
#                 ret, frame = cap_local.read()
#                 if not ret or frame is None:
#                     time.sleep(0.05)
#                     continue

#                 frame_count += 1
#                 frame = cv2.flip(frame, 1)
#                 landmarks, annotated_frame = self.extract_landmarks(frame)
#                 prediction, confidence, dataset_type = self.predict_sign(landmarks)
#                 smooth_pred, smooth_conf, smooth_dataset = self.smooth_prediction(prediction, confidence, dataset_type)

#                 # Process prediction
#                 self.add_to_sentence(smooth_pred)

#                 # Send to GUI queue
#                 try:
#                     if smooth_pred:
#                         self.prediction_queue.put_nowait({
#                             'prediction': smooth_pred,
#                             'confidence': smooth_conf,
#                             'dataset': smooth_dataset,
#                             'hold_progress': 100
#                         })
#                     else:
#                         self.prediction_queue.put_nowait({
#                             'prediction': "---",
#                             'confidence': 0.0,
#                             'dataset': None,
#                             'hold_progress': 0
#                         })
#                 except queue.Full:
#                     pass

#                 # Annotate frame
#                 display_frame = annotated_frame.copy()
#                 try:
#                     if smooth_pred:
#                         cv2.putText(display_frame, f"{smooth_pred}", (10, 40),
#                                     cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2, cv2.LINE_AA)
#                         cv2.putText(display_frame, f"Conf: {smooth_conf:.2f}", (10, 80),
#                                     cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)
#                         if smooth_dataset:
#                             cv2.putText(display_frame, f"{smooth_dataset}", (10, 120),
#                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2, cv2.LINE_AA)

#                     # Status overlay
#                     status_text = "Translation: " + ("ON" if self.translation_enabled else "PAUSED")
#                     cv2.putText(display_frame, status_text, (10, display_frame.shape[0] - 50),
#                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255) if self.translation_enabled else (0, 0, 255), 2, cv2.LINE_AA)

#                     cv2.putText(display_frame, f"Hold: {self.min_hold_time}s | Click Stop to pause",
#                                 (10, display_frame.shape[0] - 20),
#                                 cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
#                 except Exception:
#                     pass

#                 # Convert to PIL
#                 try:
#                     rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
#                     pil_img = Image.fromarray(rgb)
#                     try:
#                         resample = Image.Resampling.LANCZOS
#                     except AttributeError:
#                         resample = Image.ANTIALIAS
#                     pil_img = pil_img.resize((480, 360), resample)
#                 except Exception:
#                     pil_img = None

#                 # Put in frame queue
#                 try:
#                     if pil_img is not None:
#                         if self.frame_queue.full():
#                             try:
#                                 _ = self.frame_queue.get_nowait()
#                             except Exception:
#                                 pass
#                         self.frame_queue.put_nowait(pil_img)
#                 except Exception:
#                     pass

#             # Clean exit: release capture properly
#             print(f"🎥 Camera loop ending (processed {frame_count} frames)")
            
#             # Critical for macOS: proper release sequence
#             if cap_local:
#                 try:
#                     # Read one more frame to ensure buffer is clear
#                     cap_local.read()
#                 except Exception:
#                     pass
                
#                 try:
#                     cap_local.release()
#                     print("✅ Camera released successfully")
#                 except Exception as e:
#                     print(f"⚠️ Camera release error: {e}")
                
#                 cap_local = None
#                 self.cap = None

#             # Small delay for macOS
#             time.sleep(0.2)
            
#             print("🎥 Camera thread stopped cleanly.")

#         except Exception as e:
#             print(f"❌ Camera loop exception: {e}")
#             import traceback
#             traceback.print_exc()
#         finally:
#             # Final cleanup
#             self.running = False
#             if cap_local:
#                 try:
#                     cap_local.release()
#                 except Exception:
#                     pass
#             self.cap = None
#             print("🧹 Camera cleanup complete")

#     def update_video_frame(self):
#         """Update video display from frame queue"""
#         try:
#             if not self.frame_queue.empty():
#                 pil_img = self.frame_queue.get_nowait()
#                 self.photo_image = ImageTk.PhotoImage(pil_img)
#                 if self.video_label:
#                     self.video_label.config(image=self.photo_image, text="")
#         except queue.Empty:
#             pass
#         except Exception as e:
#             print(f"Video update error: {e}")

#         if self.root:
#             self.root.after(30, self.update_video_frame)

#     def update_gui_from_queue(self):
#         """Update GUI from prediction queue"""
#         try:
#             while not self.prediction_queue.empty():
#                 data = self.prediction_queue.get_nowait()
#                 if self.current_sign_label:
#                     self.current_sign_label.config(text=data['prediction'])
#                 if self.confidence_label:
#                     self.confidence_label.config(text=f"Confidence: {data['confidence']:.2f}")

#                 # Show hold progress
#                 if 'hold_progress' in data and 0 < data['hold_progress'] < 100:
#                     if self.hold_progress_label:
#                         bars = '█' * (data['hold_progress']//10)
#                         self.hold_progress_label.config(text=f"Hold: {bars}")
#                 else:
#                     if self.hold_progress_label:
#                         self.hold_progress_label.config(text="")

#         except queue.Empty:
#             pass
#         except Exception as e:
#             print(f"GUI queue update error: {e}")

#         if self.root:
#             self.root.after(100, self.update_gui_from_queue)

#     def run(self):
#         """Main run function"""
#         print("=" * 60)
#         print("ASL/ISL Live Predictor with Full Controls")
#         print("=" * 60)

#         if not self.load_model_files(models_folder="models"):
#             print("❌ Failed to load model files. Check models/ directory.")
#             return

#         print(f"✅ Model ready: {len(self.class_names)} classes")
#         print(f"⏱️  Hold time: {self.min_hold_time}s | Cooldown: {self.letter_cooldown}s")

#         # Start translation worker
#         self.translator_stop.clear()
#         self.translator_thread = threading.Thread(target=self._translation_worker, daemon=True)
#         self.translator_thread.start()

#         root = self.create_gui()

#         def on_closing():
#             """Handle window close event"""
#             print("\n🚪 Closing application...")
            
#             # Stop camera first
#             if self.running:
#                 self.stop_camera()
            
#             # Stop translator
#             self.translator_stop.set()
#             try:
#                 if self.translator_thread:
#                     self.translator_thread.join(timeout=1.0)
#             except Exception:
#                 pass

#             # Wait for proper cleanup
#             time.sleep(0.3)
            
#             # Final camera cleanup
#             try:
#                 if self.cap:
#                     self.cap.release()
#                     self.cap = None
#             except Exception:
#                 pass
            
#             # Destroy OpenCV windows
#             try:
#                 cv2.destroyAllWindows()
#             except Exception:
#                 pass
            
#             # Close GUI
#             try:
#                 root.quit()
#                 root.destroy()
#             except Exception:
#                 pass
            
#             print("👋 Application closed cleanly")

#         root.protocol("WM_DELETE_WINDOW", on_closing)
#         root.mainloop()


# if __name__ == "__main__":
#     predictor = CombinedASLISLPredictor()
#     predictor.run()