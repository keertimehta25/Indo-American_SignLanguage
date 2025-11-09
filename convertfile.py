# # import tensorflow as tf

# # # Load your existing .h5 model
# # model = tf.keras.models.load_model("sign_language_model.h5")

# # # Convert to TensorFlow Lite
# # converter = tf.lite.TFLiteConverter.from_keras_model(model)
# # tflite_model = converter.convert()

# # # Save the model
# # with open("model.tflite", "wb") as f:
# #     f.write(tflite_model)

# # print("Model converted and saved as model.tflite")



# import tensorflow as tf

# # Load your existing model
# model = tf.keras.models.load_model('sign_language_model.h5')

# # Convert to TensorFlow Lite
# converter = tf.lite.TFLiteConverter.from_keras_model(model)
# converter.optimizations = [tf.lite.Optimize.DEFAULT]

# # Optional: Use float16 quantization for smaller model size
# converter.target_spec.supported_types = [tf.float16]

# tflite_model = converter.convert()

# # Save the model
# with open('sign_language_model.tflite', 'wb') as f:
#     f.write(tflite_model)

# print("✅ Model converted to TensorFlow Lite format")


import tensorflow as tf
import tensorflowjs as tfjs

# Load your trained Keras model from H5 file
model = tf.keras.models.load_model("sign_language_model.h5")

# Convert and save to TensorFlow.js format
tfjs.converters.save_keras_model(model, "web_model/")
