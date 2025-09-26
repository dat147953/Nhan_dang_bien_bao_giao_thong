# -*- coding: utf-8 -*-
import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
import numpy as np
import cv2
import tensorflow as tf
import joblib
import json
import io
import sys
from PIL import Image
import base64

# --- Khởi tạo ứng dụng FastAPI ---
app = FastAPI(title="Nhận dạng Biển báo Giao thông")

# --- Tải các model và file cần thiết ---
try:
    # Tải model mà không cần biên dịch lại
    feature_extractor = tf.keras.models.load_model('feature_extractor_model.h5', compile=False)
    knn_model = joblib.load('knn_model.joblib')
    with open('classes.json', 'r', encoding='utf-8') as f:
        # Chuyển key từ string (trong JSON) sang integer
        classes = json.load(f)
        classes = {int(k): v for k, v in classes.items()}
    print("Tải model và các file thành công!")
except Exception as e:
    print(f"Lỗi nghiêm trọng khi tải model: {e}")
    print("Ứng dụng không thể khởi động. Vui lòng kiểm tra lại các file model và thư viện.")
    sys.exit(1)

# --- Giao diện HTML, CSS và JavaScript ---
html_content = """
<!DOCTYPE html>
<html lang="vi">
    <head>
        <title>Nhận dạng Biển báo Giao thông</title>
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap" rel="stylesheet">
        <style>
            :root {
                --primary-color: #007bff;
                --secondary-color: #6c757d;
                --background-color: #f8f9fa;
                --card-bg-color: #ffffff;
                --text-color: #333;
                --success-color: #28a745;
                --border-radius: 12px;
                --box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            }
            body {
                font-family: 'Roboto', sans-serif;
                margin: 0;
                padding: 20px;
                background-color: var(--background-color);
                display: flex;
                justify-content: center;
                align-items: center;
                min-height: 100vh;
            }
            .container {
                width: 100%;
                max-width: 800px;
                background-color: var(--card-bg-color);
                padding: 30px;
                border-radius: var(--border-radius);
                box-shadow: var(--box-shadow);
                text-align: center;
            }
            h1 {
                color: var(--text-color);
                margin-bottom: 25px;
            }
            .upload-area {
                margin-bottom: 20px;
                border: 2px dashed var(--secondary-color);
                border-radius: var(--border-radius);
                padding: 30px;
                background-color: #fdfdfd;
            }
            .upload-area p {
                margin: 0;
                color: var(--secondary-color);
                font-size: 1.1em;
            }
            .button-group {
                display: flex;
                justify-content: center;
                gap: 15px;
                margin-top: 20px;
            }
            .file-input-wrapper {
                position: relative;
                overflow: hidden;
                display: inline-block;
                padding: 12px 25px;
                background-color: var(--primary-color);
                color: white;
                border-radius: 8px;
                cursor: pointer;
                font-weight: 500;
                transition: background-color 0.3s ease;
            }
            .file-input-wrapper:hover {
                background-color: #0056b3;
            }
            .file-input-wrapper input[type=file] {
                position: absolute;
                left: 0;
                top: 0;
                opacity: 0;
                font-size: 100px;
                cursor: pointer;
            }
            #file-name {
                margin-top: 15px;
                color: var(--secondary-color);
                font-style: italic;
            }
            .result-container {
                display: none;
                margin-top: 30px;
                padding: 20px;
                border: 1px solid #e0e0e0;
                border-radius: var(--border-radius);
            }
            #image-preview {
                max-width: 150px;
                max-height: 150px;
                border-radius: 8px;
                margin-bottom: 20px;
                border: 1px solid #ddd;
            }
            #result {
                font-size: 1.5em;
                color: var(--success-color);
                font-weight: 700;
            }
            #loader {
                display: none;
                margin-top: 20px;
                border: 4px solid #f3f3f3;
                border-radius: 50%;
                border-top: 4px solid var(--primary-color);
                width: 40px;
                height: 40px;
                animation: spin 1s linear infinite;
                margin-left: auto;
                margin-right: auto;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Nhận dạng Biển báo Giao thông</h1>
            
            <div class="upload-area">
                <p>Nhấn Ctrl+V để dán ảnh, hoặc</p>
                <div class="button-group">
                    <form id="upload-form" style="display:inline;">
                        <label class="file-input-wrapper">
                            Chọn tệp từ máy tính
                            <input name="file" id="file-input" type="file" accept="image/*">
                        </label>
                    </form>
                </div>
                <div id="file-name">Chưa có tệp nào được chọn</div>
            </div>

            <div id="loader"></div>
            
            <div class="result-container" id="result-container">
                <h3>Kết quả Dự đoán</h3>
                <img id="image-preview" src="#" alt="Ảnh đã tải lên" />
                <div id="result"></div>
            </div>
        </div>

        <script>
            const form = document.getElementById('upload-form');
            const fileInput = document.getElementById('file-input');
            const fileNameDisplay = document.getElementById('file-name');
            const resultContainer = document.getElementById('result-container');
            const resultDiv = document.getElementById('result');
            const imagePreview = document.getElementById('image-preview');
            const loader = document.getElementById('loader');

            // Xử lý khi chọn file
            fileInput.addEventListener('change', () => {
                if (fileInput.files.length > 0) {
                    const file = fileInput.files[0];
                    handleFile(file);
                }
            });

            // Xử lý khi dán ảnh
            window.addEventListener('paste', e => {
                const items = e.clipboardData.items;
                for (let i = 0; i < items.length; i++) {
                    if (items[i].type.indexOf('image') !== -1) {
                        const blob = items[i].getAsFile();
                        const file = new File([blob], "pasted_image.png", { type: blob.type });
                        handleFile(file);
                        break; 
                    }
                }
            });

            function handleFile(file) {
                fileNameDisplay.textContent = `Đã chọn: ${file.name}`;
                
                // Tạo preview ảnh
                const reader = new FileReader();
                reader.onload = function(e) {
                    imagePreview.src = e.target.result;
                }
                reader.readAsDataURL(file);

                // Gửi form
                const formData = new FormData();
                formData.append('file', file);
                submitFormData(formData);
            }

            async function submitFormData(formData) {
                if (!formData.get('file').size) {
                    return;
                }

                // Hiển thị loader, ẩn kết quả cũ
                loader.style.display = 'block';
                resultContainer.style.display = 'none';
                resultDiv.textContent = '';

                try {
                    const response = await fetch('/predict/', {
                        method: 'POST',
                        body: formData
                    });

                    if (!response.ok) {
                        throw new Error('Lỗi từ server: ' + response.statusText);
                    }

                    const data = await response.json();
                    
                    if (data.error) {
                         resultDiv.textContent = data.error;
                    } else {
                         resultDiv.textContent = data.ten_bien_bao;
                    }
                    resultContainer.style.display = 'block';

                } catch (error) {
                    console.error('Lỗi:', error);
                    resultDiv.textContent = 'Đã xảy ra lỗi khi dự đoán.';
                    resultContainer.style.display = 'block';
                } finally {
                    // Ẩn loader
                    loader.style.display = 'none';
                }
            }
        </script>
    </body>
</html>
"""

# --- Hàm xử lý ảnh ---
def process_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img_np = np.array(img)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    img_resized = cv2.resize(img_bgr, (32, 32))
    img_normalized = img_resized / 255.0
    img_expanded = np.expand_dims(img_normalized, axis=0)
    return img_expanded

# --- Định nghĩa các Endpoints ---
@app.get("/", response_class=HTMLResponse)
async def main_page():
    return HTMLResponse(content=html_content)

@app.post("/predict/")
async def predict_image(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        processed_image = process_image(image_bytes)
        features = feature_extractor.predict(processed_image)
        prediction_index = knn_model.predict(features)[0]
        class_name = classes.get(prediction_index, "Không xác định")
        
        return {"ten_bien_bao": class_name, "id_lop": int(prediction_index)}
    except Exception as e:
        return {"error": f"Lỗi xử lý ảnh: {str(e)}"}


# --- Chạy server ---
if __name__ == "__main__":
    uvicorn.run("run_model:app", host="127.0.0.1", port=8000, reload=True)

