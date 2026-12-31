
import numpy as np, tensorflow as tf, gradio as gr
from google import genai
import os

model = tf.keras.models.load_model("crop_model.keras")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

def predict(img):
    img = tf.image.resize(img, (224, 224))
    x = np.expand_dims(np.array(img), 0)
    p = model.predict(x)[0]
    i = int(np.argmax(p))
    return f"வகுப்பு எண் {i}, நம்பிக்கை {p[i]*100:.1f}%"

def chat(msg, history):
    r = client.models.generate_content(
        model="gemini-3.6-flash",
        contents="நீ விவசாய உதவியாளர். எளிய தமிழில் பதில் சொல்: " + msg)
    return r.text

with gr.Blocks() as app:
    gr.Interface(predict, gr.Image(), "text")
    gr.ChatInterface(chat)

app.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 10000)))
