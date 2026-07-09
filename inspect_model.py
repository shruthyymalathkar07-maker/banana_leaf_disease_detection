import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
import tensorflow as tf

try:
    model = tf.keras.models.load_model("banana_model.h5", compile=False)
    print("Model loaded.")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    
    # Check if there are class names stored in the model (sometimes Keras models have them)
    if hasattr(model, 'class_names'):
        print("Class names found in model:", model.class_names)
except Exception as e:
    print("Error:", e)
