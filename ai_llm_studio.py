#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI LLM Studio Alpha - Production-Ready Offline LLM Web Interface
Supports GGUF models via llama.cpp, persistent memory, model management.
"""

import os
import sys
import json
import time
import threading
import webbrowser
import subprocess
import logging
from pathlib import Path

# ------------------------------------------------------------
#  خودکار نصب وابستگی‌های مورد نیاز
# ------------------------------------------------------------
def install_and_import(package, import_name=None):
    if import_name is None:
        import_name = package
    try:
        __import__(import_name)
    except ImportError:
        print(f"📦 نصب {package} در حال انجام است...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ {package} با موفقیت نصب شد.")

install_and_import("flask")
install_and_import("llama-cpp-python", "llama_cpp")

from flask import Flask, request, jsonify, send_from_directory, abort
from llama_cpp import Llama

# ------------------------------------------------------------
#  پیکربندی اولیه
# ------------------------------------------------------------
app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False

# مسیرهای پیش‌فرض
BASE_DIR = Path(__file__).parent.absolute()
MODELS_DIR = BASE_DIR / "models"
MEMORY_FILE = BASE_DIR / "memory.json"
SETTINGS_FILE = BASE_DIR / "settings.json"

# اطمینان از وجود پوشه مدل‌ها
MODELS_DIR.mkdir(exist_ok=True)

# تنظیمات پیش‌فرض
DEFAULT_SETTINGS = {
    "temperature": 0.7,
    "max_tokens": 512,
    "top_p": 0.95,
    "repeat_penalty": 1.1,
    "model": None,          # نام فایل مدل فعال
    "context_size": 2048,
    "gpu_layers": 0         # 0 = CPU only
}

# بارگذاری تنظیمات از فایل
if SETTINGS_FILE.exists():
    with open(SETTINGS_FILE, 'r', encoding='utf-8') as f:
        settings = json.load(f)
else:
    settings = DEFAULT_SETTINGS.copy()
    with open(SETTINGS_FILE, 'w', encoding='utf-8') as f:
        json.dump(settings, f, indent=2, ensure_ascii=False)

# بارگذاری حافظه مکالمات
if MEMORY_FILE.exists():
    with open(MEMORY_FILE, 'r', encoding='utf-8') as f:
        memory = json.load(f)
else:
    memory = {"conversations": [], "current_session": []}
    with open(MEMORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(memory, f, indent=2, ensure_ascii=False)

# نمونه مدل (lazy loading)
model_instance = None
model_lock = threading.Lock()

# ------------------------------------------------------------
#  توابع کمکی
# ------------------------------------------------------------
def save_settings():
    with open(SETTINGS_FILE, 'w', encoding='utf-8') as f:
        json.dump(settings, f, indent=2, ensure_ascii=False)

def save_memory():
    with open(MEMORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(memory, f, indent=2, ensure_ascii=False)

def get_available_models():
    """لیست فایل‌های GGUF در پوشه models"""
    models = []
    for f in MODELS_DIR.glob("*.gguf"):
        models.append({
            "name": f.name,
            "path": str(f),
            "size": f.stat().st_size
        })
    return models

def load_model(model_name):
    global model_instance
    model_path = MODELS_DIR / model_name
    if not model_path.exists():
        raise FileNotFoundError(f"مدل {model_name} یافت نشد.")
    with model_lock:
        if model_instance is not None:
            del model_instance   # آزادسازی حافظه
        model_instance = Llama(
            model_path=str(model_path),
            n_ctx=settings.get("context_size", 2048),
            n_gpu_layers=settings.get("gpu_layers", 0),
            verbose=False
        )
        settings["model"] = model_name
        save_settings()
    return True

def get_model():
    global model_instance
    if model_instance is None:
        if settings["model"] is None:
            return None
        load_model(settings["model"])
    return model_instance

# ------------------------------------------------------------
#  مسیرهای API
# ------------------------------------------------------------
@app.route('/')
def index():
    """ارسال صفحه اصلی (رابط کاربری)"""
    return '''
<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI LLM Studio Alpha</title>
    <style>
        /* استایل‌های کامل از فایل PDF - به دلیل طولانی بودن خلاصه شده */
        * { margin:0; padding:0; box-sizing:border-box; }
        body { font-family: 'Segoe UI', sans-serif; background: linear-gradient(135deg, #0f172a, #0a0f1d); color: #f8fafc; line-height:1.6; overflow-x:hidden; height:100vh; display:flex; flex-direction:column; }
        .app-header { height:60px; background:rgba(15,23,42,0.92); backdrop-filter:blur(10px); border-bottom:1px solid rgba(255,255,255,0.1); display:flex; align-items:center; justify-content:space-between; padding:0 24px; box-shadow:0 10px 25px -5px rgba(0,0,0,0.3); z-index:100; }
        .logo { font-size:28px; font-weight:800; background:linear-gradient(45deg,#6366f1,#8b5cf6); -webkit-background-clip:text; background-clip:text; color:transparent; display:flex; align-items:center; }
        .main-content { display:flex; flex:1; overflow:hidden; }
        .sidebar { width:280px; background:rgba(25,35,60,0.95); border-right:1px solid rgba(255,255,255,0.1); display:flex; flex-direction:column; overflow-y:auto; }
        .editor-container { flex:1; display:flex; flex-direction:column; background:rgba(18,25,45,0.98); overflow:hidden; }
        .chat-area { flex:1; padding:20px; overflow-y:auto; }
        .message { margin-bottom:16px; display:flex; }
        .user-message { justify-content:flex-end; }
        .message-content { max-width:70%; padding:12px 16px; border-radius:18px; background:#2d3a5e; color:white; }
        .user-message .message-content { background:#6366f1; }
        .input-area { display:flex; padding:16px; border-top:1px solid rgba(255,255,255,0.1); background:rgba(15,23,42,0.95); }
        #user-input { flex:1; padding:12px; border-radius:24px; border:1px solid rgba(255,255,255,0.2); background:rgba(30,41,59,0.7); color:white; font-size:16px; outline:none; }
        #send-btn { margin-right:12px; padding:12px 24px; border-radius:24px; border:none; background:#6366f1; color:white; font-weight:600; cursor:pointer; }
        .models-panel { padding:16px; border-bottom:1px solid rgba(255,255,255,0.1); }
        .model-item { padding:10px; margin-bottom:6px; border-radius:8px; background:rgba(255,255,255,0.05); cursor:pointer; display:flex; align-items:center; gap:10px; }
        .model-item.active { background:rgba(99,102,241,0.3); border-left:3px solid #6366f1; }
        .settings-panel { padding:16px; }
        .slider { width:100%; margin:8px 0; }
        @media (max-width:768px) { .sidebar { position:absolute; right:-280px; } }
    </style>
</head>
<body>
    <div class="app-header">
        <div class="logo">🤖 AI LLM Studio Alpha</div>
        <div><span class="badge">آفلاین · GGUF</span></div>
    </div>
    <div class="main-content">
        <aside class="sidebar" id="sidebar">
            <div class="models-panel">
                <h3>📂 مدل‌های موجود</h3>
                <div id="models-list"></div>
                <button class="btn btn-secondary" id="refresh-models" style="width:100%; margin-top:12px;">🔄 بروزرسانی لیست</button>
            </div>
            <div class="settings-panel">
                <h3>⚙️ تنظیمات</h3>
                <label>دما (Temperature)</label>
                <input type="range" id="temperature" min="0" max="2" step="0.1" value="0.7" class="slider">
                <label>حداکثر توکن</label>
                <input type="number" id="max-tokens" value="512" min="1" max="4096">
                <label>Top-P</label>
                <input type="range" id="top-p" min="0" max="1" step="0.05" value="0.95" class="slider">
                <button class="btn btn-primary" id="save-settings" style="width:100%; margin-top:16px;">💾 ذخیره تنظیمات</button>
            </div>
        </aside>
        <div class="editor-container">
            <div class="chat-area" id="chat-area">
                <div class="message ai-message">
                    <div class="message-content">سلام! مدل خود را انتخاب کنید و گفتگو را آغاز نمایید.</div>
                </div>
            </div>
            <div class="input-area">
                <input type="text" id="user-input" placeholder="پیام خود را بنویسید..." autocomplete="off">
                <button id="send-btn">ارسال</button>
            </div>
        </div>
    </div>
    <script>
        //  ~~~~~~~~~~~~~~~~~~~~  JavaScript  ~~~~~~~~~~~~~~~~~~~~
        let currentModel = null;
        let loading = false;

        function loadModels() {
            fetch('/api/models')
                .then(res => res.json())
                .then(data => {
                    const listDiv = document.getElementById('models-list');
                    listDiv.innerHTML = '';
                    data.models.forEach(model => {
                        const div = document.createElement('div');
                        div.className = 'model-item' + (model.name === currentModel ? ' active' : '');
                        div.innerHTML = `<span>🧠</span><span>${model.name}</span>`;
                        div.onclick = () => selectModel(model.name);
                        listDiv.appendChild(div);
                    });
                });
        }

        function selectModel(name) {
            fetch('/api/load_model', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({model: name})
            })
            .then(res => res.json())
            .then(data => {
                if (data.success) {
                    currentModel = name;
                    loadModels();
                    addMessage('ai', `مدل ${name} با موفقیت بارگذاری شد.`);
                } else {
                    alert('خطا در بارگذاری مدل: ' + data.error);
                }
            });
        }

        function addMessage(sender, text) {
            const chat = document.getElementById('chat-area');
            const msgDiv = document.createElement('div');
            msgDiv.className = 'message ' + (sender === 'user' ? 'user-message' : 'ai-message');
            msgDiv.innerHTML = `<div class="message-content">${text.replace(/\\n/g, '<br>')}</div>`;
            chat.appendChild(msgDiv);
            chat.scrollTop = chat.scrollHeight;
        }

        document.getElementById('send-btn').addEventListener('click', sendMessage);
        document.getElementById('user-input').addEventListener('keypress', (e) => {
            if (e.key === 'Enter') sendMessage();
        });

        function sendMessage() {
            const input = document.getElementById('user-input');
            const text = input.value.trim();
            if (!text || loading) return;
            input.value = '';
            addMessage('user', text);
            loading = true;

            const temp = parseFloat(document.getElementById('temperature').value);
            const maxTokens = parseInt(document.getElementById('max-tokens').value);
            const topP = parseFloat(document.getElementById('top-p').value);

            fetch('/api/chat', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({prompt: text, temperature: temp, max_tokens: maxTokens, top_p: topP})
            })
            .then(res => res.json())
            .then(data => {
                if (data.response) {
                    addMessage('ai', data.response);
                } else if (data.error) {
                    addMessage('ai', 'خطا: ' + data.error);
                }
                loading = false;
            })
            .catch(err => {
                addMessage('ai', 'خطا در ارتباط با سرور.');
                loading = false;
            });
        }

        document.getElementById('save-settings').addEventListener('click', () => {
            const settings = {
                temperature: parseFloat(document.getElementById('temperature').value),
                max_tokens: parseInt(document.getElementById('max-tokens').value),
                top_p: parseFloat(document.getElementById('top-p').value)
            };
            fetch('/api/settings', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(settings)
            }).then(res => res.json()).then(data => {
                if (data.success) addMessage('ai', '✅ تنظیمات ذخیره شد.');
            });
        });

        document.getElementById('refresh-models').addEventListener('click', loadModels);

        // بارگذاری اولیه
        loadModels();
        fetch('/api/settings').then(res => res.json()).then(data => {
            document.getElementById('temperature').value = data.temperature || 0.7;
            document.getElementById('max-tokens').value = data.max_tokens || 512;
            document.getElementById('top-p').value = data.top_p || 0.95;
            currentModel = data.model;
            if (currentModel) loadModels();
        });
    </script>
</body>
</html>
    '''

@app.route('/api/models', methods=['GET'])
def list_models():
    models = get_available_models()
    return jsonify({"models": models, "current": settings.get("model")})

@app.route('/api/load_model', methods=['POST'])
def load_model_api():
    data = request.get_json()
    model_name = data.get('model')
    if not model_name:
        return jsonify({"success": False, "error": "نام مدل مشخص نشده است."}), 400
    try:
        load_model(model_name)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.get_json()
    prompt = data.get('prompt', '').strip()
    if not prompt:
        return jsonify({"error": "پیام خالی است."}), 400

    model = get_model()
    if model is None:
        return jsonify({"error": "هیچ مدلی بارگذاری نشده است. لطفاً یک مدل انتخاب کنید."}), 400

    # دریافت پارامترها (با اولویت درخواست، سپس تنظیمات سراسری)
    temperature = data.get('temperature', settings.get('temperature', 0.7))
    max_tokens = data.get('max_tokens', settings.get('max_tokens', 512))
    top_p = data.get('top_p', settings.get('top_p', 0.95))
    repeat_penalty = settings.get('repeat_penalty', 1.1)

    try:
        # تولید پاسخ
        output = model(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            echo=False
        )
        response_text = output['choices'][0]['text'].strip()

        # ذخیره در حافظه
        memory["current_session"].append({"role": "user", "content": prompt})
        memory["current_session"].append({"role": "assistant", "content": response_text})
        save_memory()

        return jsonify({"response": response_text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/settings', methods=['GET', 'POST'])
def handle_settings():
    if request.method == 'GET':
        return jsonify(settings)
    else:
        data = request.get_json()
        for key in ['temperature', 'max_tokens', 'top_p', 'context_size', 'gpu_layers']:
            if key in data:
                settings[key] = data[key]
        save_settings()
        return jsonify({"success": True})

@app.route('/api/history', methods=['GET'])
def get_history():
    return jsonify(memory["current_session"])

@app.route('/api/clear', methods=['POST'])
def clear_history():
    memory["current_session"] = []
    save_memory()
    return jsonify({"success": True})

# ------------------------------------------------------------
#  راه‌اندازی سرور
# ------------------------------------------------------------
def open_browser():
    time.sleep(1.5)
    webbrowser.open("http://127.0.0.1:5000")

if __name__ == '__main__':
    print("🚀 AI LLM Studio Alpha در حال راه‌اندازی...")
    print(f"📁 پوشه مدل‌ها: {MODELS_DIR}")
    print("🌐 پس از راه‌اندازی، مرورگر به طور خودکار باز می‌شود.")
    threading.Thread(target=open_browser, daemon=True).start()
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
