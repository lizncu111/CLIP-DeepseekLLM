import torch

from ImageDescriber import *

class COCOKeywordLibrary:
    """
    基于COCO数据特性设计的词库
    COCO描述特点：详细、包含场景、动作、物体、属性等多个维度
    """

    @staticmethod
    def get_coco_style_keywords():
        """返回适合COCO模型的词库"""

        return {
            # ============ 1. 主要物体类别（COCO的80类） ============
            "objects": {
                # 人物
                "person": "人物", "people": "人物", "man": "人物", "woman": "人物",
                "child": "人物", "crowd": "人物",

                # 交通工具
                "car": "交通工具", "truck": "交通工具", "bus": "交通工具",
                "motorcycle": "交通工具", "bicycle": "交通工具", "train": "交通工具",
                "airplane": "交通工具", "boat": "交通工具", "scooter": "交通工具",

                # 动物
                "dog": "动物", "cat": "动物", "bird": "动物", "horse": "动物",
                "elephant": "动物", "bear": "动物", "zebra": "动物", "giraffe": "动物",
                "cow": "动物", "sheep": "动物", "rabbit": "动物",

                # 日常物品
                "chair": "家具", "couch": "家具", "bed": "家具", "table": "家具",
                "tv": "电子设备", "laptop": "电子设备", "cell phone": "电子设备",
                "bottle": "容器", "cup": "容器", "bowl": "容器", "plate": "餐具",
                "fork": "餐具", "knife": "餐具", "spoon": "餐具",

                # 食物
                "pizza": "食物", "cake": "食物", "sandwich": "食物", "fruit": "食物",
                "vegetables": "食物", "meat": "食物", "bread": "食物",

                # 场景元素
                "building": "建筑", "house": "建筑", "store": "建筑", "restaurant": "建筑",
                "street": "场景", "road": "场景", "sidewalk": "场景", "park": "场景",
            },

            # ============ 2. 动作/活动（COCO描述常见） ============
            "actions": {
                # 日常动作
                "sitting": "动作", "standing": "动作", "lying": "动作", "walking": "动作",
                "running": "动作", "jumping": "动作", "riding": "动作", "driving": "动作",

                # 交互动作
                "eating": "动作", "drinking": "动作", "cooking": "动作", "playing": "动作",
                "reading": "动作", "writing": "动作", "talking": "动作", "watching": "动作",
                "holding": "动作", "carrying": "动作", "pushing": "动作", "pulling": "动作",

                # 特定活动
                "parked": "状态", "flying": "动作", "landing": "动作", "taking off": "动作",
                "waiting": "状态", "queuing": "动作", "working": "动作",
            },

            # ============ 3. 场景/地点 ============
            "scenes": {
                # 室内场景
                "indoor": "场景", "room": "场景", "kitchen": "场景", "bathroom": "场景",
                "bedroom": "场景", "living room": "场景", "office": "场景", "garage": "场景",

                # 室外场景
                "outdoor": "场景", "street": "场景", "city": "场景", "urban": "场景",
                "park": "场景", "garden": "场景", "beach": "场景", "mountain": "场景",
                "forest": "场景", "field": "场景", "desert": "场景", "lake": "场景",
                "river": "场景", "ocean": "场景", "sky": "场景",

                # 特定场所
                "restaurant": "场景", "cafe": "场景", "shop": "场景", "store": "场景",
                "airport": "场景", "station": "场景", "parking lot": "场景",
            },

            # ============ 4. 属性/状态 ============
            "attributes": {
                # 颜色
                "red": "颜色", "blue": "颜色", "green": "颜色", "yellow": "颜色",
                "black": "颜色", "white": "颜色", "brown": "颜色", "gray": "颜色",
                "orange": "颜色", "pink": "颜色", "purple": "颜色", "colorful": "颜色",

                # 大小
                "large": "大小", "small": "大小", "big": "大小", "tiny": "大小",
                "huge": "大小", "giant": "大小", "miniature": "大小",

                # 状态
                "clean": "状态", "dirty": "状态", "new": "状态", "old": "状态",
                "open": "状态", "closed": "状态", "full": "状态", "empty": "状态",

                # 光照
                "bright": "光照", "dark": "光照", "sunny": "光照", "shady": "光照",
                "lit": "光照", "illuminated": "光照",

                # 材质
                "wooden": "材质", "metal": "材质", "glass": "材质", "plastic": "材质",
                "concrete": "材质", "brick": "材质", "stone": "材质",
            },

            # ============ 5. COCO特有组合词 ============
            "coco_specific": {
                # 常见组合（从COCO描述中提取的高频短语）
                "parked car": "交通工具+状态",
                "dining table": "家具+用途",
                "traffic light": "交通设施",
                "stop sign": "交通设施",
                "fire hydrant": "公共设施",
                "parking meter": "公共设施",
                "sports ball": "运动用品",
                "baseball bat": "运动用品",
                "baseball glove": "运动用品",
                "skateboard": "运动用品",
                "surfboard": "运动用品",
                "tennis racket": "运动用品",
                "wine glass": "餐具",
                "potted plant": "植物",
                "dining table": "家具",
                "cell phone": "电子设备",
                "teddy bear": "玩具",
                "hair drier": "个人护理",
                "toothbrush": "个人护理",
            },

            # ============ 6. 情感/氛围（高级描述用） ============
            "atmosphere": {
                "peaceful": "氛围", "chaotic": "氛围", "busy": "氛围", "quiet": "氛围",
                "serene": "氛围", "vibrant": "氛围", "gloomy": "氛围", "cheerful": "氛围",
                "romantic": "氛围", "mysterious": "氛围", "dramatic": "氛围",
            }
        }


class ImprovedCLIPImageDescriber(CLIPImageDescriber):
    """
    改进版：针对COCO训练的模型优化词库设计
    """

    def build_coco_keyword_library(self):
        """构建适合COCO模型的词库"""
        print("\n📚 构建COCO优化词库...")

        # 获取COCO风格词库
        coco_lib = COCOKeywordLibrary.get_coco_style_keywords()

        # 展平词库并保留类别信息
        keywords = []
        keyword_categories = {}

        for category, items in coco_lib.items():
            for word, subcat in items.items():
                keywords.append(word)
                keyword_categories[word] = f"{category}_{subcat}"

        self.keywords = keywords
        self.keyword_categories = keyword_categories

        print(f"   加载了 {len(self.keywords)} 个COCO优化关键词")
        print(f"   覆盖 {len(coco_lib)} 个大类")

        # 批量编码关键词
        self._encode_keywords()

        # 构建类别中心（用于分层检索）
        self._build_category_centers(coco_lib)

        return self

    def _encode_keywords(self):
        """批量编码关键词"""
        keyword_features = []
        batch_size = 32

        for i in range(0, len(self.keywords), batch_size):
            batch = self.keywords[i:i + batch_size]
            batch_features = []
            for kw in batch:
                feat = self.encode_text(kw)
                batch_features.append(feat)
            keyword_features.extend(batch_features)

        self.keyword_features = torch.cat(keyword_features, dim=0)

    def _build_category_centers(self, coco_lib):
        """构建每个类别的中心向量（用于分层检索）"""
        from collections import defaultdict

        # 按大类分组（objects, actions, scenes, ...）
        category_to_indices = defaultdict(list)

        for idx, kw in enumerate(self.keywords):
            cat = self.keyword_categories[kw].split('_')[0]  # 取大类
            category_to_indices[cat].append(idx)

        self.category_centers = {}
        for cat, indices in category_to_indices.items():
            cat_features = self.keyword_features[indices]
            self.category_centers[cat] = cat_features.mean(dim=0)

        print(f"   构建了 {len(self.category_centers)} 个类别中心")

    @torch.no_grad()
    def extract_keywords_coco(self,
                              image: Union[str, Image.Image],
                              top_k: int = 15,
                              diversity: bool = True) -> Dict[str, List]:
        """
        COCO优化的关键词提取

        参数:
            diversity: 是否从不同类别中多样化选择
        """
        image_features = self.encode_image(image)

        if not diversity:
            # 简单模式：直接取top_k
            sims = (image_features @ self.keyword_features.T).squeeze(0)
            scores, indices = torch.topk(sims, min(top_k, len(self.keywords)))

            results = []
            for score, idx in zip(scores.cpu().numpy(), indices.cpu().numpy()):
                results.append({
                    'keyword': self.keywords[idx],
                    'score': float(score),
                    'category': self.keyword_categories[self.keywords[idx]]
                })
            return {'all': results}

        # 多样化模式：从每个大类中选top_k
        results = {}

        # 1. 先计算与每个类别中心的相似度
        cat_scores = {}
        for cat, center in self.category_centers.items():
            sim = (image_features @ center.unsqueeze(0).T).item()
            cat_scores[cat] = sim

        # 2. 对每个类别内部检索
        for cat in cat_scores.keys():
            # 获取该类别的所有关键词索引
            cat_indices = [i for i, kw in enumerate(self.keywords)
                           if self.keyword_categories[kw].startswith(cat)]

            if not cat_indices:
                continue

            cat_features = self.keyword_features[cat_indices]
            sims = (image_features @ cat_features.T).squeeze(0)

            # 每个类别取前3个
            k = min(3, len(cat_indices))
            scores, indices = torch.topk(sims, k)

            cat_results = []
            for score, local_idx in zip(scores.cpu().numpy(), indices.cpu().numpy()):
                global_idx = cat_indices[local_idx]
                cat_results.append({
                    'keyword': self.keywords[global_idx],
                    'score': float(score),
                    'category': self.keyword_categories[self.keywords[global_idx]]
                })

            results[cat] = cat_results

        # 3. 添加类别相似度信息
        results['category_scores'] = cat_scores

        return results

    def describe_image_coco(self,
                            image: Union[str, Image.Image],
                            style: str = "生动详细",
                            show_details: bool = True):
        """
        COCO优化版本的图像描述
        """
        print("\n" + "=" * 50)
        print("🖼️ COCO优化图像分析")
        print("=" * 50)

        # 提取多样化关键词
        kw_results = self.extract_keywords_coco(image, diversity=True)

        if show_details:
            print("\n📊 类别相关性:")
            for cat, score in sorted(kw_results['category_scores'].items(),
                                     key=lambda x: x[1], reverse=True):
                bar = "█" * int(score * 20)
                print(f"{cat:15} |{bar:<20}| {score:.3f}")

            print("\n📝 各类别关键词:")
            for cat, items in kw_results.items():
                if cat == 'category_scores':
                    continue
                print(f"\n{cat.upper()}:")
                for item in items:
                    bar = "█" * int(item['score'] * 20)
                    print(f"  {item['keyword']:15} |{bar:<20}| {item['score']:.3f}")

        # 合并所有关键词用于生成描述
        all_keywords = []
        for cat in ['objects', 'actions', 'scenes', 'attributes', 'coco_specific', 'atmosphere']:
            if cat in kw_results:
                for item in kw_results[cat]:
                    all_keywords.append((item['keyword'], item['score'], item['category']))

        # 按相似度排序
        all_keywords.sort(key=lambda x: x[1], reverse=True)

        # 生成描述
        print("\n✨ 正在生成描述...")
        description = self.generate_description(image, all_keywords[:15], style)

        print("\n📝 生成的描述:")
        print("-" * 40)
        print(description)

        return {
            'keywords': all_keywords,
            'category_scores': kw_results['category_scores'],
            'description': description
        }


# 使用示例
def demo_coco_describer():
    """演示COCO优化版本的描述器"""

    # 初始化
    describer = ImprovedCLIPImageDescriber(
        clip_model_path='./clip_checkpoints/best_model_epoch14_acc0.8619.pth',
        api_key='your-api-key',
        embed_dim=512
    )

    # 构建COCO优化词库
    describer.build_coco_keyword_library()

    # 测试图像
    image_path = "D:/AI/train2017/000000574357.jpg"

    # 使用COCO优化版本描述
    result = describer.describe_image_coco(
        image=image_path,
        style="生动详细",
        show_details=True
    )

    return result