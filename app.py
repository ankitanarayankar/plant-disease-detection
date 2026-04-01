# app.py
import os, json, uuid
from flask import Flask, request, render_template, redirect, url_for
from infer import predict

UPLOAD_FOLDER = 'static/uploads'
MODEL_PATH = "saved_models/tomato_model_final.keras"

CLASS_PATH = 'saved_models/class_names.json'

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Basic route
@app.route('/', methods=['GET','POST'])
def index():
    result = None
    img_filename = None
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', error="No file part", result=None)
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', error="No selected file", result=None)
        # save file
        ext = os.path.splitext(file.filename)[1]
        fname = f"{uuid.uuid4().hex}{ext}"
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], fname)
        file.save(save_path)
        # predict
        cls, prob, raw = predict(save_path)
        result = {'class': cls, 'probability': prob, 'raw': raw}
        img_filename = fname
    return render_template('index.html', result=result, img_filename=img_filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
