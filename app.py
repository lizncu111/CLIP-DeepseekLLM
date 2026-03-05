import os
import time
import uuid
import json
import gc
import random
from datetime import datetime

# linux环境下注释这个
os.environ['XFORMERS_DISABLE_TRITON'] = '1'
os.environ['XFORMERS_FORCE_DISABLE_TRITON'] = '1'
os.environ['DIFFUSERS_USE_XFORMERS'] = 'false'
os.environ['DISABLE_XFORMERS'] = '1'
os.environ['XFORMERS_DISABLE'] = '1'


os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn.functional as F
from PIL import Image
from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS
import requests
from diffusers import StableDiffusionPipeline
from torchvision import transforms

# 导入你的CLIP相关模块
from CompareLearning import CLIPModel
from TextEncoder import CLIPTokenizer



app = Flask(__name__)
app.secret_key = 'sk-fc7b827330364b0a9ee654d971e9ca2a'
app.config.update(
    SESSION_TYPE='filesystem',
    SESSION_PERMANENT=False,
    SESSION_USE_SIGNER=True,
    SESSION_FILE_DIR='./flask_session',
    PERMANENT_SESSION_LIFETIME=3600
)
CORS(app)

# 创建必要目录
for dir_name in ['uploads', 'generated', 'clip_checkpoints', './flask_session']:
    os.makedirs(dir_name, exist_ok=True)


# ============ 模型管理器 ============
class ModelManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备 {self.device}")

        # 加载模型
        self.clip_model = self._load_clip_model()
        self.tokenizer = CLIPTokenizer()
        self.sd_pipe = self._load_sd_model()

        # 加载词库
        self.keywords = []
        self.keyword_features = None
        self.keyword_categories = {}
        self._load_keyword_cache()

        self._initialized = True

    def _load_clip_model(self):
        """加载CLIP模型"""
        model_path = './clip_checkpoints/best_model_epoch20_acc0.8465.pth'

        if not os.path.exists(model_path):
            print(f"CLIP模型不存在: {model_path}")
            return None

        model = CLIPModel(embed_dim=512)
        checkpoint = torch.load(model_path, map_location=self.device)

        state_dict = checkpoint.get('model_state_dict', checkpoint)
        new_state_dict = {}
        for key, value in state_dict.items():
            new_key = key[10:] if key.startswith('_orig_mod.') else key
            new_state_dict[new_key] = value

        model.load_state_dict(new_state_dict)
        print(f"CLIP模型加载成功 Epoch: {checkpoint.get('epoch', 'unknown')}")

        model = model.to(self.device)
        model.eval()
        return model

    def _load_sd_model(self):
        """加载Stable Diffusion"""
        try:
            pipe = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                safety_checker=None
            )
            pipe = pipe.to(self.device)
            pipe.enable_attention_slicing()
            print("Stable Diffusion加载成功！")
            return pipe
        except Exception as e:
            print(f"Stable Diffusion加载失败: {e}")
            return None

    def _load_keyword_cache(self):
        """加载关键词词库"""
        import hashlib

        keyword_file = "keywords.txt"
        cache_file = "keyword_cache.pt"

        if not os.path.exists(keyword_file):
            print("keywords.txt不存在")
            return

        with open(keyword_file, "rb") as f:
            file_hash = hashlib.md5(f.read()).hexdigest()

        if os.path.exists(cache_file):
            cache = torch.load(cache_file, map_location="cpu")
            if cache.get("hash") == file_hash:
                self.keywords = cache["keywords"]
                self.keyword_categories = cache["categories"]
                self.keyword_features = F.normalize(cache["features"].to(self.device), dim=-1)
                print(f"词库缓存加载成功: {len(self.keywords)} 个词")
                return

        # 读取keywords.txt
        keywords, categories = [], []
        with open(keyword_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) == 2:
                    keywords.append(parts[0].strip())
                    categories.append(parts[1].strip())

        self.keywords = keywords
        self.keyword_categories = dict(zip(keywords, categories))
        print(f"词库加载: {len(self.keywords)} 个词")

        # 编码关键词
        features = []
        with torch.no_grad():
            for i in range(0, len(self.keywords), 128):
                batch_words = self.keywords[i:i + 128]
                encoding = self.tokenizer(batch_words)
                input_ids = encoding["input_ids"].to(self.device)
                attention_mask = encoding["attention_mask"].to(self.device)
                text_feat = self.clip_model.text_encoder(input_ids, attention_mask)
                features.append(text_feat.cpu())

        self.keyword_features = F.normalize(torch.cat(features, dim=0), dim=-1)

        # 保存缓存
        torch.save({
            "hash": file_hash,
            "keywords": self.keywords,
            "categories": self.keyword_categories,
            "features": self.keyword_features.cpu()
        }, cache_file)
        print("词库缓存已保存")

    @torch.no_grad()
    def encode_image(self, image):
        """编码图像为特征向量"""
        if self.clip_model is None:
            return None

        transform = transforms.Compose([
            transforms.Resize(224, interpolation=Image.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            )
        ])

        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, Image.Image):
            image = image.convert('RGB')

        image_tensor = transform(image).unsqueeze(0).to(self.device)
        return self.clip_model.image_encoder(image_tensor)

    @torch.no_grad()
    def extract_keywords(self, image, top_k=10, min_similarity=0.4):
        """从图像中提取关键词"""
        if self.clip_model is None or self.keyword_features is None:
            return []

        image_features = self.encode_image(image)
        if image_features is None:
            return []

        image_features = F.normalize(image_features, dim=-1)
        similarities = (image_features @ self.keyword_features.T).squeeze(0)
        scores, indices = torch.topk(similarities, min(30, len(self.keywords)))

        results = []
        for score, idx in zip(scores, indices):
            if score >= min_similarity:
                keyword = self.keywords[idx]
                category = self.keyword_categories.get(keyword, "未知")
                results.append((keyword, float(score), category))
                if len(results) >= top_k:
                    break
        return results


# 初始化模型管理器
model_manager = ModelManager()

# ============ DeepSeek API ============
DEEPSEEK_API_KEY = "sk-fc7b827330364b0a9ee654d971e9ca2a"
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"


def call_deepseek(messages, temperature=0.7):
    """调用DeepSeek API"""
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json"
    }

    data = {
        "model": "deepseek-chat",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 1000,
    }

    try:
        response = requests.post(DEEPSEEK_API_URL, headers=headers, json=data, timeout=30)
        response.raise_for_status()
        return response.json()['choices'][0]['message']['content']
    except Exception as e:
        print(f"DeepSeek API调用失败: {e}")
        return f"抱歉，我暂时无法回应。错误: {str(e)}"


# ============ Flask路由 ============
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/chat', methods=['POST'])
def chat():
    """普通聊天"""
    data = request.json
    user_message = data.get('message', '')

    if 'conversation_history' not in session:
        session['conversation_history'] = []

    history = session['conversation_history']

    # 构建消息
    messages = [{"role": "system", "content": "你是一个有用的AI助手，请用中文回答用户的问题。"}]
    for msg in history[-20:]:
        messages.append({"role": msg['role'], "content": msg['content']})
    messages.append({"role": "user", "content": user_message})

    # 调用API
    response = call_deepseek(messages)

    # 保存历史
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": response})

    if len(history) > 50:
        history = history[-50:]

    session['conversation_history'] = history
    session.modified = True

    return jsonify({
        'response': response,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/analyze_image', methods=['POST'])
def analyze_image():
    """分析上传的图片"""
    if 'image' not in request.files:
        return jsonify({'error': '没有上传图片'}), 400

    image_file = request.files['image']
    user_text = request.form.get('text', '')

    # 保存图片
    filename = f"{uuid.uuid4()}_{image_file.filename}"
    image_path = os.path.join('uploads', filename)
    image_file.save(image_path)

    # 提取关键词
    keywords = model_manager.extract_keywords(image_path, top_k=10)

    # 构建系统提示
    keyword_text = ", ".join([f"{kw}({score:.2f})" for kw, score, _ in keywords])
    system_prompt = f"""你是一个专业的图像分析助手。请根据图片内容给出详细回答。

图片分析结果（关键词）：
{keyword_text}

用户问题：{user_text if user_text else '请分析这张图片'}

请给出口语化简洁的回答。"""

    # 构建消息
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text if user_text else "请分析这张图片"}
    ]

    # 调用API
    response = call_deepseek(messages, temperature=0.8)

    return jsonify({
        'response': response,
        'keywords': [{'word': kw, 'score': score} for kw, score, _ in keywords],
        'image_url': f'/uploads/{filename}',
        'timestamp': datetime.now().isoformat()
    })


@app.route('/generate_image', methods=['POST'])
def generate_image():
    """生成图片"""
    data = request.json
    prompt = data.get('prompt', '')

    if not model_manager.sd_pipe:
        return jsonify({'error': 'Stable Diffusion模型未加载'}), 500

    if not prompt:
        return jsonify({'error': '请输入图片描述'}), 400

    # 从prompt中提取关键词
    keywords = []
    words = prompt.lower().split()
    for word in words:
        if word in model_manager.keywords:
            keywords.append(word)

    # 构建增强提示词
    keyword_str = ", ".join(keywords[:5])
    if keyword_str and keyword_str not in prompt:
        enhanced_prompt = f"{prompt}, {keyword_str}"
    else:
        enhanced_prompt = prompt

    # 添加风格词
    style_words = ["highly detailed", "professional", "4k", "masterpiece"]
    selected_styles = random.sample(style_words, min(2, len(style_words)))
    enhanced_prompt = f"{enhanced_prompt}, {', '.join(selected_styles)}"

    if len(enhanced_prompt) > 200:
        enhanced_prompt = enhanced_prompt[:200]

    try:
        # 生成图片
        with torch.autocast("cuda" if torch.cuda.is_available() else "cpu"):
            result = model_manager.sd_pipe(
                enhanced_prompt,
                num_inference_steps=30,
                guidance_scale=7.5,
                height=512,
                width=512
            )
            image = result.images[0]

        # 保存图片
        filename = f"gen_{uuid.uuid4()}.png"
        image_path = os.path.join('generated', filename)
        image.save(image_path)

        # 清理显存
        torch.cuda.empty_cache()
        gc.collect()

        return jsonify({
            'success': True,
            'image_url': f'/generated/{filename}',
            'used_keywords': keywords[:5],
            'enhanced_prompt': enhanced_prompt,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        print(f"生图失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    from flask import send_from_directory
    return send_from_directory('uploads', filename)


@app.route('/generated/<filename>')
def generated_file(filename):
    from flask import send_from_directory
    return send_from_directory('generated', filename)


@app.route('/clear_history', methods=['POST'])
def clear_history():
    session['conversation_history'] = []
    session.modified = True
    return jsonify({'success': True})


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False, threaded=True)