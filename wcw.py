import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load the saved model
model_path = r"C:\Users\Neeraj\Desktop\work\global_model_round10.h5"
try:
    loaded_model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully!")
    loaded_model.summary()
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# Path to the test image
img_path = r"C:\Users\Neeraj\Desktop\work\dataset\val\Viral Pneumonia\Viral Pneumonia-569.png"

# Load and preprocess the image
try:
    img = image.load_img(img_path, target_size=(299, 299))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    print("Image preprocessed successfully. Shape:", img_array.shape)
except Exception as e:
    print(f"Error processing image: {e}")
    exit()

# Make prediction
try:
    prediction = loaded_model.predict(img_array)
    print("Prediction probabilities:", prediction)
    predicted_class = np.argmax(prediction, axis=1)[0]
    print("Predicted class:", predicted_class)
    
    # Print label based on predicted class
    if predicted_class == 0:
        print("Covid")
    elif predicted_class == 1:
        print("Viral Pneumonia")
    else:
        print("Unknown class")
except Exception as e:
    print(f"Error during prediction: {e}")
    exit()