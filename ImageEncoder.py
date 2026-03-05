import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import math


class ImageEncoder(nn.Module):
    """
    图像编码器：将图像转换为特征向量

    CLIP的核心思想是将图像和文本映射到同一个特征空间
    图像编码器的作用就是提取图像的特征，并将其投影到共享的特征空间

    架构：
    1. 使用预训练的CNN（如ResNet）作为骨干网络提取基础特征
    2. 添加投影头将特征映射到与文本相同的维度空间
    """

    def __init__(self,
                 embed_dim: int = 512,  # 最终特征向量的维度（共享空间维度）
                 image_size: int = 224,  # 输入图像大小
                 pretrained: bool = True):  # 是否使用预训练权重
        """
        参数说明：
        - embed_dim: 特征嵌入维度，决定了图像和文本在共享空间的表示维度
        - image_size: 输入图像的大小，CLIP通常使用224x224
        - pretrained: 是否使用ImageNet预训练的权重，加快收敛
        """
        super().__init__()

        # ============ 1. 选择骨干网络 ============
        # 原版CLIP使用了ResNet或ViT，这里我们使用ResNet50作为示例
        # 预训练模型已经学习了丰富的视觉特征，可以加速训练并提升性能
        if pretrained:
            self.backbone = models.resnet50(pretrained=True)
            print("使用ImageNet预训练的ResNet50作为骨干网络")
        else:
            self.backbone = models.resnet50(pretrained=False)
            print("使用随机初始化的ResNet50")

        # ============ 2. 移除分类头 ============
        # ResNet50原本最后有一个全连接层用于1000类分类
        # 我们需要移除它，只保留特征提取部分
        # 注意：ResNet50的结构是：卷积层 + 4个残差块 + 全局平均池化 + FC层
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])

        # 此时，经过backbone后输出的特征图形状为：[batch_size, 2048, 7, 7]
        # 2048是通道数，7x7是特征图大小（对于224x224输入）

        # ============ 3. 添加注意力池化 ============
        # 原版CLIP使用了注意力池化机制，而不是简单的平均池化
        # 这可以让模型关注图像中的重要区域
        self.attn_pool = AttentionPool(
            in_channels=2048,  # ResNet50输出的通道数
            embed_dim=embed_dim,  # 最终需要的维度
            num_heads=8,  # 注意力头数
            output_size=image_size // 32  # 经过5次下采样后的特征图大小(224/32=7)
        )

        # ============ 4. 可选：Layer Normalization ============
        # 对特征进行归一化，有助于训练的稳定性
        self.ln_pre = nn.LayerNorm(embed_dim)

        # 打印模型信息
        print(f"图像编码器初始化完成:")
        print(f"  - 骨干网络: ResNet50")
        print(f"  - 输入尺寸: {image_size}x{image_size}")
        print(f"  - 输出维度: {embed_dim}")
        print(f"  - 参数量: {sum(p.numel() for p in self.parameters()):,}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播过程

        参数:
            x: 输入图像张量 [batch_size, 3, image_size, image_size]
               3表示RGB三个通道，值范围通常为[0,1]或经过归一化

        返回:
            图像特征向量 [batch_size, embed_dim]
        """
        with torch.set_grad_enabled(self.training):
            features = self.backbone(x)
            pooled = self.attn_pool(features)
            normalized = self.ln_pre(pooled)
            normalized = F.normalize(normalized, dim=-1)

        return normalized



class AttentionPool(nn.Module):
    """
    注意力池化模块

    为什么需要注意力池化？
    - 传统的全局平均池化对所有位置一视同仁
    - 注意力池化可以让模型关注图像中的重要区域
    - 例如：在"狗"的图像中，模型应该更多地关注狗本身而不是背景
    """

    def __init__(self,
                 in_channels: int,  # 输入通道数（如2048）
                 embed_dim: int,  # 输出维度
                 num_heads: int,  # 注意力头数
                 output_size: int):  # 特征图大小
        super().__init__()

        # ============ 1. 位置嵌入 ============
        # 由于Transformer本身没有位置信息，需要添加位置编码
        # 特征图大小为 output_size x output_size
        num_patches = output_size * output_size
        self.positional_embedding = nn.Parameter(
            torch.randn(num_patches + 1, in_channels) / math.sqrt(in_channels)
        )

        # ============ 2. 可学习的查询向量 ============
        # 这是注意力池化的关键：用一个可学习的向量来查询重要的特征
        # 相当于问："哪些区域对理解图像最重要？"
        self.query = nn.Parameter(torch.randn(in_channels))

        # ============ 3. 多头注意力层 ============
        self.attn = nn.MultiheadAttention(
            embed_dim=in_channels,
            num_heads=num_heads,
            batch_first=True
        )

        # ============ 4. 投影层 ============
        # 将注意力输出投影到目标维度
        self.proj = nn.Linear(in_channels, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        参数:
            x: 特征图 [batch_size, channels, height, width]

        返回:
            池化后的特征 [batch_size, embed_dim]
        """
        batch_size, channels, height, width = x.shape

        # ============ 步骤1：重塑特征图 ============
        # 将特征图从 [B, C, H, W] 重塑为 [B, H*W, C]
        # 这样每个位置就变成了一个"patch token"
        x = x.reshape(batch_size, channels, height * width)
        x = x.permute(0, 2, 1)  # [B, H*W, C]

        # ============ 步骤2：添加位置编码 ============
        # 去掉最后一个位置编码（留给query用）
        x = x + self.positional_embedding[:-1].unsqueeze(0)

        # ============ 步骤3：准备query ============
        # 将可学习的query扩展到batch维度
        query = self.query.reshape(1, 1, -1).repeat(batch_size, 1, 1)

        # ============ 步骤4：应用注意力 ============
        # 使用query来"查询"所有patch tokens的重要性
        # 输出: [B, 1, C] - 聚合了所有patch的信息
        attn_output, _ = self.attn(query, x, x)

        # ============ 步骤5：投影到目标维度 ============
        # 将聚合的特征投影到embed_dim维度
        output = self.proj(attn_output.squeeze(1))  # [B, embed_dim]

        return output


# ============ 测试代码 ============
def test_image_encoder():
    """测试图像编码器的基本功能"""

    print("=" * 50)
    print("测试图像编码器")
    print("=" * 50)

    # 创建模型
    model = ImageEncoder(embed_dim=512, image_size=224)
    # 将模型移动到GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"使用设备: {device}")

    # 创建模拟输入数据
    # 通常CLIP使用标准化的ImageNet统计量
    batch_size = 4
    dummy_images = torch.randn(batch_size, 3, 224, 224)

    print(f"\n模拟输入数据:")
    print(f"  - 批次大小: {batch_size}")
    print(f"  - 图像尺寸: 224x224")
    print(f"  - 数据类型: {dummy_images.dtype}")

    # 前向传播
    print(f"\n执行前向传播...")
    with torch.no_grad():  # 测试时不计算梯度
        features = model(dummy_images)

    print(f"\n输出特征:")
    print(f"  - 形状: {features.shape}")
    print(f"  - 预期形状: [{batch_size}, 512]")
    print(f"  - 特征统计: 均值={features.mean().item():.4f}, 标准差={features.std().item():.4f}")

    # 验证L2归一化
    norms = torch.norm(features, dim=1)
    print(f"  - L2范数: {norms}")
    print(f"  - 是否单位向量: {torch.allclose(norms, torch.ones_like(norms), atol=1e-6)}")

    print("\n✓ 图像编码器测试通过！")
    return model


# 运行测试
if __name__ == "__main__":
    model = test_image_encoder()