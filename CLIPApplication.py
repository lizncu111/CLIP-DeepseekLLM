import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Tuple
import os


class CLIPApplication:
    """
    CLIP模型的应用类：零样本分类、图像检索、文本检索
    """

    def __init__(self, model, tokenizer, transform=None):
        self.model = model
        self.model.eval()
        self.tokenizer = tokenizer
        self.transform = transform or self._default_transform()

    def _default_transform(self, image_size=224):
        """默认的图像预处理"""
        from torchvision import transforms
        return transforms.Compose([
            transforms.Resize(image_size, interpolation=Image.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            )
        ])

    @torch.no_grad()
    def zero_shot_classification(self,
                                 image: Image.Image,
                                 class_names: List[str],
                                 prompt_templates: List[str] = None) -> Tuple[str, torch.Tensor]:
        """
        零样本图像分类

        参数:
            image: PIL图像
            class_names: 类别名称列表
            prompt_templates: 提示词模板列表（可选）

        返回:
            预测的类别和所有类别的概率
        """
        # 默认提示词模板（CLIP原版使用的）
        if prompt_templates is None:
            prompt_templates = [
                "a photo of a {}",
                "a picture of a {}",
                "an image of a {}",
                "{}",
            ]

        # 1. 编码图像
        image_tensor = self.transform(image).unsqueeze(0)  # [1, 3, 224, 224]
        image_features = self.model.image_encoder(image_tensor)

        # 2. 为每个类别生成多个文本描述并编码
        text_features_list = []

        for class_name in class_names:
            class_features = []
            for template in prompt_templates:
                text = template.format(class_name)
                encoding = self.tokenizer([text])
                text_feat = self.model.text_encoder(
                    encoding['input_ids'],
                    encoding['attention_mask']
                )
                class_features.append(text_feat)

            # 对多个模板的特征取平均
            class_features = torch.stack(class_features).mean(dim=0)
            text_features_list.append(class_features)

        text_features = torch.cat(text_features_list, dim=0)  # [num_classes, D]

        # 3. 计算相似度
        similarity = image_features @ text_features.T  # [1, num_classes]

        # 4. 转换为概率
        probs = F.softmax(similarity.squeeze(0) * self.model.temperature.exp(), dim=-1)

        # 5. 获取预测
        pred_idx = probs.argmax().item()
        pred_class = class_names[pred_idx]

        return pred_class, probs

    @torch.no_grad()
    def image_retrieval(self,
                        query_image: Image.Image,
                        candidate_texts: List[str]) -> List[Tuple[str, float]]:
        """
        图像检索：给定查询图像，从文本候选中找出最匹配的描述

        参数:
            query_image: 查询图像
            candidate_texts: 候选文本列表

        返回:
            排序后的(文本, 相似度)列表
        """
        # 1. 编码查询图像
        image_tensor = self.transform(query_image).unsqueeze(0)
        image_features = self.model.image_encoder(image_tensor)

        # 2. 编码所有候选文本
        text_features_list = []
        for text in candidate_texts:
            encoding = self.tokenizer([text])
            text_feat = self.model.text_encoder(
                encoding['input_ids'],
                encoding['attention_mask']
            )
            text_features_list.append(text_feat)

        text_features = torch.cat(text_features_list, dim=0)  # [num_candidates, D]

        # 3. 计算相似度
        similarities = (image_features @ text_features.T).squeeze(0)  # [num_candidates]

        # 4. 排序
        scores = similarities.cpu().numpy()
        sorted_indices = np.argsort(scores)[::-1]

        results = [(candidate_texts[i], scores[i]) for i in sorted_indices]
        return results

    @torch.no_grad()
    def text_retrieval(self,
                       query_text: str,
                       candidate_images: List[Image.Image]) -> List[Tuple[int, float]]:
        """
        文本检索：给定查询文本，从图像候选中找出最匹配的图像

        参数:
            query_text: 查询文本
            candidate_images: 候选图像列表

        返回:
            排序后的(图像索引, 相似度)列表
        """
        # 1. 编码查询文本
        encoding = self.tokenizer([query_text])
        text_features = self.model.text_encoder(
            encoding['input_ids'],
            encoding['attention_mask']
        )

        # 2. 编码所有候选图像
        image_features_list = []
        for img in candidate_images:
            img_tensor = self.transform(img).unsqueeze(0)
            img_feat = self.model.image_encoder(img_tensor)
            image_features_list.append(img_feat)

        image_features = torch.cat(image_features_list, dim=0)  # [num_candidates, D]

        # 3. 计算相似度
        similarities = (text_features @ image_features.T).squeeze(0)  # [num_candidates]

        # 4. 排序
        scores = similarities.cpu().numpy()
        sorted_indices = np.argsort(scores)[::-1]

        results = [(idx, scores[idx]) for idx in sorted_indices]
        return results

    def visualize_retrieval(self, query, candidates, results, query_type='image'):
        """
        可视化检索结果
        """
        num_results = min(5, len(results))
        fig, axes = plt.subplots(1, num_results + 1, figsize=(15, 4))

        # 显示查询
        if query_type == 'image':
            axes[0].imshow(query)
            axes[0].set_title("Query Image")
            axes[0].axis('off')
        else:
            axes[0].text(0.5, 0.5, f"Query:\n{query}",
                         ha='center', va='center', wrap=True)
            axes[0].axis('off')

        # 显示结果
        for i, (idx, score) in enumerate(results[:num_results]):
            ax = axes[i + 1]
            if query_type == 'image':  # 图像检索，显示文本
                ax.text(0.5, 0.5, f"{candidates[idx]}\nScore: {score:.3f}",
                        ha='center', va='center', wrap=True)
                ax.axis('off')
            else:  # 文本检索，显示图像
                ax.imshow(candidates[idx])
                ax.set_title(f"Score: {score:.3f}")
                ax.axis('off')

        plt.tight_layout()
        plt.show()


# ============ 创建模拟数据集用于演示 ============
def create_demo_dataset():
    """
    创建演示用的模拟数据集
    实际使用时应该替换为真实数据
    """

    # 创建一些简单的彩色图像用于演示
    def create_demo_image(color, size=(224, 224)):
        img = Image.new('RGB', size, color=color)
        return img

    # 图像数据
    images = {
        'cat': create_demo_image((255, 200, 200)),  # 浅红色（猫）
        'dog': create_demo_image((200, 200, 255)),  # 浅蓝色（狗）
        'car': create_demo_image((200, 255, 200)),  # 浅绿色（车）
        'flower': create_demo_image((255, 255, 200)),  # 浅黄色（花）
    }

    # 文本描述
    texts = {
        'cat': [
            "a cute cat sitting on a couch",
            "a fluffy feline sleeping",
            "a cat playing with a toy",
            "a ginger cat looking at the camera"
        ],
        'dog': [
            "a happy dog wagging its tail",
            "a puppy playing fetch",
            "a brown dog running in the park",
            "a dog barking at something"
        ],
        'car': [
            "a red sports car on the road",
            "a blue sedan parked outside",
            "a vintage car at a show",
            "a modern electric vehicle"
        ],
        'flower': [
            "a beautiful red rose",
            "a sunflower in the garden",
            "colorful tulips in spring",
            "a white lily blooming"
        ]
    }

    return images, texts


# ============ 演示零样本分类 ============
def demo_zero_shot_classification(model, tokenizer):
    """演示零样本图像分类"""

    print("\n" + "=" * 50)
    print("零样本图像分类演示")
    print("=" * 50)

    app = CLIPApplication(model, tokenizer)

    # 创建演示数据
    images, texts = create_demo_dataset()

    # 定义类别
    class_names = ['cat', 'dog', 'car', 'flower', 'bird', 'tree']

    # 对每张图像进行分类
    for obj_name, image in images.items():
        print(f"\n对 '{obj_name}' 图像进行分类...")

        pred_class, probs = app.zero_shot_classification(image, class_names)

        print(f"预测类别: {pred_class}")
        print("各类别概率:")
        for name, prob in zip(class_names, probs):
            print(f"  {name}: {prob:.4f}")

        # 显示图像和预测结果
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

        # 显示图像
        ax1.imshow(image)
        ax1.set_title(f"Actual: {obj_name}")
        ax1.axis('off')

        # 显示概率条形图
        colors = ['green' if name == pred_class else 'gray' for name in class_names]
        ax2.bar(class_names, probs.numpy(), color=colors)
        ax2.set_title(f"Predicted: {pred_class}")
        ax2.set_ylabel("Probability")
        ax2.tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.show()


# ============ 演示图像检索 ============
def demo_image_retrieval(model, tokenizer):
    """演示图像检索：用图像找文本"""

    print("\n" + "=" * 50)
    print("图像检索演示")
    print("=" * 50)

    app = CLIPApplication(model, tokenizer)

    # 创建演示数据
    images, texts = create_demo_dataset()

    # 选择查询图像
    query_obj = 'cat'
    query_image = images[query_obj]

    # 收集所有候选文本
    candidate_texts = []
    for obj in ['cat', 'dog', 'car', 'flower']:
        candidate_texts.extend(texts[obj])

    print(f"查询图像: {query_obj}")
    print(f"候选文本数量: {len(candidate_texts)}")

    # 执行检索
    results = app.image_retrieval(query_image, candidate_texts)

    print("\nTop 5 检索结果:")
    for i, (text, score) in enumerate(results[:5]):
        print(f"{i + 1}. Score: {score:.4f} - {text}")

    # 可视化
    app.visualize_retrieval(query_image, candidate_texts, results, query_type='image')


# ============ 演示文本检索 ============
def demo_text_retrieval(model, tokenizer):
    """演示文本检索：用文本找图像"""

    print("\n" + "=" * 50)
    print("文本检索演示")
    print("=" * 50)

    app = CLIPApplication(model, tokenizer)

    # 创建演示数据
    images, texts = create_demo_dataset()

    # 选择查询文本
    query_obj = 'dog'
    query_text = texts[query_obj][0]  # 使用第一个描述

    # 收集所有候选图像
    candidate_images = []
    image_indices = []
    for obj, img in images.items():
        candidate_images.append(img)
        image_indices.append(obj)

    print(f"查询文本: '{query_text}'")
    print(f"候选图像数量: {len(candidate_images)}")

    # 执行检索
    results = app.text_retrieval(query_text, candidate_images)

    print("\n检索结果:")
    for idx, score in results:
        print(f"图像 {image_indices[idx]}: Score = {score:.4f}")

    # 可视化
    app.visualize_retrieval(query_text, candidate_images, results, query_type='text')


# ============ 计算图像-文本匹配分数 ============
def demo_image_text_matching(model, tokenizer):
    """演示图像-文本匹配度计算"""

    print("\n" + "=" * 50)
    print("图像-文本匹配度演示")
    print("=" * 50)

    app = CLIPApplication(model, tokenizer)

    # 创建演示数据
    images, texts = create_demo_dataset()

    # 创建一个匹配矩阵
    objects = ['cat', 'dog', 'car', 'flower']
    match_matrix = np.zeros((len(objects), len(objects)))

    for i, obj_i in enumerate(objects):
        image = images[obj_i]
        for j, obj_j in enumerate(objects):
            text = texts[obj_j][0]  # 使用第一个描述

            # 编码
            img_tensor = app.transform(image).unsqueeze(0)
            img_feat = app.model.image_encoder(img_tensor)

            encoding = tokenizer([text])
            text_feat = app.model.text_encoder(
                encoding['input_ids'],
                encoding['attention_mask']
            )

            # 计算相似度
            similarity = (img_feat @ text_feat.T).item()
            match_matrix[i, j] = similarity

    # 可视化匹配矩阵
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(match_matrix, cmap='viridis', vmin=0, vmax=1)

    # 设置标签
    ax.set_xticks(np.arange(len(objects)))
    ax.set_yticks(np.arange(len(objects)))
    ax.set_xticklabels(objects)
    ax.set_yticklabels(objects)

    # 在格子中显示数值
    for i in range(len(objects)):
        for j in range(len(objects)):
            text = ax.text(j, i, f'{match_matrix[i, j]:.2f}',
                           ha="center", va="center", color="w")

    ax.set_xlabel('Text')
    ax.set_ylabel('Image')
    ax.set_title('Image-Text Matching Scores')

    plt.colorbar(im)
    plt.tight_layout()
    plt.show()


# ============ 主演示函数 ============
def run_demos():
    """运行所有演示"""

    from CompareLearning import CLIPModel, CLIPTokenizer

    print("=" * 60)
    print("CLIP模型应用演示")
    print("=" * 60)

    # 加载模型（使用之前测试的模型）
    model = CLIPModel(embed_dim=512)
    tokenizer = CLIPTokenizer(max_length=77)

    # 设置为评估模式
    model.eval()

    # 运行各个演示
    demo_zero_shot_classification(model, tokenizer)
    demo_image_retrieval(model, tokenizer)
    demo_text_retrieval(model, tokenizer)
    demo_image_text_matching(model, tokenizer)

    print("\n" + "=" * 60)
    print("所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    run_demos()