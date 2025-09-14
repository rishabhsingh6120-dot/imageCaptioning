from flask import Flask, request, render_template, jsonify
from PIL import Image
import io
import base64

# For image captioning
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch

app = Flask(__name__)

# Load pre-trained BLIP model & processor (image captioning)
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/caption", methods=["POST"])
def caption():
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    
    img_file = request.files['image']
    img = Image.open(img_file.stream).convert('RGB')
    
    # Prepare inputs
    inputs = processor(images=img, return_tensors="pt")
    
    # Generate caption
    out = model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)
    
    return jsonify({"caption": caption})

if __name__ == "__main__":
    app.run(debug=True)
