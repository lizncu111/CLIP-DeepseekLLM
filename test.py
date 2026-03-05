import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import os
from typing import List, Tuple, Union
import numpy as np

from CLIP.ImageEncoder import ImageEncoder
from CLIP.TextEncoder import TextEncoder, CLIPTokenizer
from CLIP.CompareLearning import CLIPModel, ContrastiveLoss  # 根据你的实际导入路径调整


class CLIPTester:
    """CLIP模型测试器：支持文本→图像和图像→文本检索"""

    def __init__(self, model_path: str, embed_dim: int = 512, device: str = None):
        """
        初始化测试器

        参数:
            model_path: 训练好的模型路径（.pth文件）
            embed_dim: 模型嵌入维度，必须与训练时一致
            device: 运行设备，默认自动选择cuda/cpu
        """
        # 设置设备
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")

        # 创建模型
        self.model = CLIPModel(embed_dim=embed_dim)

        # 加载训练好的权重
        if os.path.exists(model_path):
            # 加载checkpoint到CPU
            checkpoint = torch.load(model_path, map_location='cpu')

            # 获取state_dict
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint

            # ===== 关键修复：移除 _orig_mod. 前缀 =====
            new_state_dict = {}
            for key, value in state_dict.items():
                if key.startswith('_orig_mod.'):
                    # 去掉 '_orig_mod.' 前缀（10个字符）
                    new_key = key[10:]
                    new_state_dict[new_key] = value
                else:
                    new_state_dict[key] = value

            # 加载处理后的state_dict
            self.model.load_state_dict(new_state_dict, strict=True)

            print(f"✅ 加载模型成功！")
            if 'epoch' in checkpoint:
                print(f"   训练轮次: {checkpoint['epoch']}")
            if 'val_acc' in checkpoint:
                print(f"   验证准确率: {checkpoint['val_acc']:.4f}")


        self.model = self.model.to(self.device)
        self.model.eval()  # 设置为评估模式

        # 初始化分词器
        self.tokenizer = CLIPTokenizer(max_length=77)

        # 图像预处理
        from torchvision import transforms
        self.transform = transforms.Compose([
            transforms.Resize(224, interpolation=Image.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            )
        ])

        print("CLIP测试器初始化完成！")

    @torch.no_grad()
    def encode_text(self, text: Union[str, List[str]]) -> torch.Tensor:
        """编码文本为特征向量"""
        if isinstance(text, str):
            text = [text]

        encoding = self.tokenizer(text)
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)

        text_features = self.model.text_encoder(input_ids, attention_mask)
        return text_features

    @torch.no_grad()
    def encode_image(self, image: Union[str, Image.Image, List[str]]) -> torch.Tensor:
        """编码图像为特征向量"""
        if isinstance(image, str):
            # 如果是文件路径
            image = Image.open(image).convert('RGB')
        elif isinstance(image, list):
            # 如果是路径列表
            images = [Image.open(p).convert('RGB') for p in image]
            image_tensors = torch.stack([self.transform(img) for img in images]).to(self.device)
            return self.model.image_encoder(image_tensors)

        # 单张图像
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        image_features = self.model.image_encoder(image_tensor)
        return image_features

    @torch.no_grad()
    def text_to_image(self, query_text: str, candidate_images: List[str], top_k: int = 5):
        """
        文本→图像检索：输入文本，找出最匹配的图像

        参数:
            query_text: 查询文本
            candidate_images: 候选图像路径列表
            top_k: 返回前k个最匹配的图像

        返回:
            results: 排序后的(图像路径, 相似度)列表
        """
        print(f"\n🔍 文本查询: '{query_text}'")
        print(f"   候选图像数量: {len(candidate_images)}")

        # 编码查询文本
        text_features = self.encode_text(query_text)  # [1, D]

        # 编码所有候选图像
        image_features_list = []
        valid_paths = []

        for img_path in candidate_images:
            try:
                img_features = self.encode_image(img_path)
                image_features_list.append(img_features)
                valid_paths.append(img_path)
            except Exception as e:
                print(f"⚠️ 跳过无法加载的图像: {img_path} - {e}")

        if not image_features_list:
            print("❌ 没有有效的候选图像")
            return []

        image_features = torch.cat(image_features_list, dim=0)  # [N, D]

        # 计算相似度
        similarities = (text_features @ image_features.T).squeeze(0)  # [N]

        # 排序
        scores = similarities.cpu().numpy()
        sorted_indices = np.argsort(scores)[::-1][:top_k]

        results = [(valid_paths[i], scores[i]) for i in sorted_indices]

        # 打印结果
        print(f"\n📊 最匹配的 {top_k} 张图像:")
        for i, (path, score) in enumerate(results):
            print(f"  {i + 1}. [相似度 {score:.4f}] {os.path.basename(path)}")

        return results

    @torch.no_grad()
    def image_to_text(self, query_image: Union[str, Image.Image], candidate_texts: List[str], top_k: int = 5):
        """
        图像→文本检索：输入图像，找出最匹配的文本描述

        参数:
            query_image: 查询图像（路径或PIL Image）
            candidate_texts: 候选文本列表
            top_k: 返回前k个最匹配的文本

        返回:
            results: 排序后的(文本, 相似度)列表
        """
        print(f"\n🖼️ 图像查询")
        print(f"   候选文本数量: {len(candidate_texts)}")

        # 编码查询图像
        image_features = self.encode_image(query_image)  # [1, D]

        # 编码所有候选文本
        text_features_list = []
        for text in candidate_texts:
            text_feat = self.encode_text(text)
            text_features_list.append(text_feat)

        text_features = torch.cat(text_features_list, dim=0)  # [N, D]

        # 计算相似度
        similarities = (image_features @ text_features.T).squeeze(0)  # [N]

        # 排序
        scores = similarities.cpu().numpy()
        sorted_indices = np.argsort(scores)[::-1][:top_k]

        results = [(candidate_texts[i], scores[i]) for i in sorted_indices]

        # 打印结果
        print(f"\n📝 最匹配的 {top_k} 条文本:")
        for i, (text, score) in enumerate(results):
            print(f"  {i + 1}. [相似度 {score:.4f}] {text[:50]}..." if len(
                text) > 50 else f"  {i + 1}. [相似度 {score:.4f}] {text}")

        return results

    def visualize_text_to_image(self, query_text: str, candidate_images: List[str], top_k: int = 5):
        """可视化文本→图像检索结果"""
        results = self.text_to_image(query_text, candidate_images, top_k)

        if not results:
            return

        fig, axes = plt.subplots(1, min(top_k, len(results)), figsize=(15, 4))
        if top_k == 1:
            axes = [axes]

        for i, (img_path, score) in enumerate(results):
            img = Image.open(img_path)
            axes[i].imshow(img)
            axes[i].set_title(f"相似度: {score:.3f}")
            axes[i].axis('off')

        plt.suptitle(f"文本查询: '{query_text}'")
        plt.tight_layout()
        plt.show()

    def visualize_image_to_text(self, query_image: Union[str, Image.Image], candidate_texts: List[str], top_k: int = 5):
        """可视化图像→文本检索结果"""
        results = self.image_to_text(query_image, candidate_texts, top_k)

        # 显示查询图像
        if isinstance(query_image, str):
            query_img = Image.open(query_image)
        else:
            query_img = query_image

        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.imshow(query_img)
        plt.title("查询图像")
        plt.axis('off')

        # 显示文本结果
        plt.subplot(1, 2, 2)
        plt.axis('off')
        y_pos = 0.9
        for i, (text, score) in enumerate(results):
            plt.text(0.1, y_pos - i * 0.15, f"{i + 1}. [{score:.3f}] {text}",
                     wrap=True, fontsize=10)

        plt.tight_layout()
        plt.show()


# ============ 使用示例 ============
def demo():
    """演示如何使用CLIP测试器"""

    # 1. 初始化测试器
    tester = CLIPTester(
        model_path='./clip_checkpoints/best_model_epoch20_acc0.8465.pth',  # 替换为你的模型路径
        embed_dim=512
    )

    # 2. 文本→图像检索示例
    print("\n" + "=" * 50)
    print("文本→图像检索演示")
    print("=" * 50)

    # 假设有一批候选图像
    candidate_images = [
        '../data/000000000034.jpg',
        '../data/000000000328.jpg',
        '../data/000000000692.jpg',
        '../data/test.jpg',
        '../data/flower.jpg',
        '../data/vase.jpg',
        '../data/pizza.jpg',
        '../data/woman sitting.jpg',
        '../data/man with bat.jpg',
        '../data/man with skateboard.jpg',
        '../data/cake.jpg',
        '../data/banana.jpg',
        # ... 添加更多图像路径
    ]

    query_text = "a woman sitting on a bench"
    results = tester.text_to_image(query_text, candidate_images, top_k=3)

    # 可视化
    # tester.visualize_text_to_image(query_text, candidate_images, top_k=3)

    # 3. 图像→文本检索示例
    print("\n" + "=" * 50)
    print("图像→文本检索演示")
    print("=" * 50)

    query_image = '../data/woman sitting.jpg'  # 替换为你的图像路径
    candidate_texts = [
        "a zebra on the grass"
        "a woman with her baby, she is holding a camera"
        "three man wearing military uniform sitting on the bench",
        "a cat sleeping on a couch",
        "a dog playing in the park",
        "a beautiful sunset over the ocean",
        "a woman with an umbrella",
        "a red flower",
        "a vase on the table",
        "a pizza on the table",
        "a woman sitting on a bench",
        "a man with a baseball bat",
        "a man with a skateboard",
        "a cake on the table",
        "hand with a banana",
        "a building",
        "a tall building",
        "motel",
        "walking along",
        "performing trick",
        # ... 添加更多文本
    ]

    results = tester.image_to_text(query_image, candidate_texts, top_k=3)


def interactive_demo():
    """交互式演示（适用于Jupyter或命令行）"""

    tester = CLIPTester(
        model_path='./clip_checkpoints/best_model_epoch20_acc0.8465.pth',
        embed_dim=512
    )

    while True:
        print("\n" + "=" * 50)
        print("请选择功能:")
        print("1. 文本→图像检索")
        print("2. 图像→文本检索")
        print("3. 退出")

        choice = input("输入选择 (1/2/3): ").strip()

        if choice == '1':
            text = input("输入查询文本: ")
            img_dir = input("输入图像文件夹路径: ")

            # 获取文件夹内所有图片
            import glob
            image_paths = glob.glob(os.path.join(img_dir, '*.jpg')) + \
                          glob.glob(os.path.join(img_dir, '*.png'))

            if image_paths:
                tester.text_to_image(text, image_paths, top_k=5)
            else:
                print("文件夹中没有图片")

        elif choice == '2':
            img_path = input("输入图像路径: ")
            if os.path.exists(img_path):
                texts = []
                print("输入候选文本（每行一条，输入空行结束）:")
                while True:
                    t = input()
                    if not t:
                        break
                    texts.append(t)
                tester.image_to_text(img_path, texts, top_k=5)
            else:
                print("图像文件不存在")

        elif choice == '3':
            break


if __name__ == "__main__":
    # 运行简单演示
    demo()

    # 或者运行交互式模式
    # interactive_demo()