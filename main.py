import os
import cv2
import numpy as np
import io
from flask import Flask, request, send_file, jsonify
from flask_cors import CORS # This allows other websites to talk to this API

app = Flask(__name__)

# 1. ALLOW WEBSITES TO ACCESS THIS API
CORS(app) 

# 2. LOAD SECURITY KEY
API_KEY = os.environ.get("API_KEY")

# 3. LOAD THE AI MODEL
model_path = "ESPCN_x4.pb"
sr = cv2.dnn_superres.DnnSuperResImpl_create()
sr.readModel(model_path)
sr.setModel("espcn", 4) # 4x Upscaling

# --- SECURITY CHECK FUNCTION ---
def check_auth():
    # Look for the password in the headers
    key = request.headers.get('x-api-key')
    if key != API_KEY:
        return False
    return True

@app.route('/')
def home():
    return "API is Online. Use POST /upscale"

@app.route('/upscale', methods=['POST'])
def upscale():
    # A. Check Security
    if not check_auth():
        return jsonify({"error": "Unauthorized. Wrong API Key."}), 401

    # B. Check if image is uploaded
    if 'image' not in request.files:
        return jsonify({"error": "No image sent."}), 400
    
    file = request.files['image']
    
    try:
        # C. Read Image into Memory
        in_memory_file = file.read()
        nparr = np.frombuffer(in_memory_file, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # D. PROTECTION: Prevent crashing Replit Free Tier
        # If image is larger than 600x600, reject it (or the server will run out of RAM)
        h, w = img.shape[:2]
        if w > 800 or h > 800:
            return jsonify({"error": f"Image too big ({w}x{h}). Max allowed is 800x800px."}), 400

        # E. Run the AI Upscaler
        result = sr.upsample(img)

        # F. Convert back to PNG to send to user
        _, buffer = cv2.imencode('.png', result)
        io_buf = io.BytesIO(buffer)

        return send_file(io_buf, mimetype='image/png', as_attachment=True, download_name='upscaled.png')

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": "Failed to process image"}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)
