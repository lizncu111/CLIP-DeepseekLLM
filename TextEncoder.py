import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from transformers import AutoTokenizer, AutoModel
from typing import Optional, List, Tuple


class TextEncoder(nn.Module):
    """
    文本编码器：将文本转换为特征向量

    CLIP的核心思想是将文本也映射到与图像相同的特征空间
    文本编码器负责理解文本语义，并提取有意义的特征
    """

    def __init__(self,
                 embed_dim: int = 512,  # 最终特征向量的维度
                 max_length: int = 77,  # 最大文本长度
                 vocab_size: int = 30522,  # BERT的词表大小
                 num_layers: int = 12,  # Transformer层数
                 num_heads: int = 12,  # 注意力头数
                 transformer_width: int = 768,  # Transformer内部维度（BERT-base是768）
                 pretrained: bool = True):  # 是否使用预训练权重
        """
        参数说明：
        - transformer_width: 必须与BERT的hidden_size一致（768）
        """
        super().__init__()

        self.max_length = max_length
        self.embed_dim = embed_dim
        self.transformer_width = transformer_width

        # ============ 1. Token嵌入层 ============
        # 将离散的token ID转换为连续向量
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)

        # ============ 2. 位置嵌入 ============
        self.positional_embedding = nn.Parameter(
            torch.randn(max_length, transformer_width) / math.sqrt(transformer_width)
        )

        # ============ 3. Transformer主干网络 ============
        if pretrained:
            # 使用预训练的BERT作为基础
            print("使用预训练的BERT作为文本编码器骨干")
            self.use_pretrained = True
            self.pretrained_model = AutoModel.from_pretrained('bert-base-uncased')

            # 重要：冻结BERT的嵌入层，因为我们有自己的token_embedding
            for param in self.pretrained_model.embeddings.parameters():
                param.requires_grad = False

            # 冻结BERT的部分层
            self._freeze_pretrained_layers(freeze_layers=8)

            # 获取BERT的隐藏维度
            bert_hidden_size = self.pretrained_model.config.hidden_size
            print(f"BERT隐藏维度: {bert_hidden_size}")

            # 如果transformer_width与BERT不一致，需要添加适配层
            if transformer_width != bert_hidden_size:
                self.bert_adapter = nn.Linear(bert_hidden_size, transformer_width)
            else:
                self.bert_adapter = nn.Identity()
        else:
            print("使用自定义Transformer作为文本编码器")
            self.use_pretrained = False
            # 自定义Transformer编码器
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=transformer_width,
                nhead=num_heads,
                dim_feedforward=transformer_width * 4,
                dropout=0.1,
                activation='gelu',
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer,
                num_layers=num_layers
            )

        # ============ 4. Layer Normalization ============
        self.ln_final = nn.LayerNorm(transformer_width)

        # ============ 5. 投影层 ============
        self.projection = nn.Sequential(
            nn.Linear(transformer_width, embed_dim),
            nn.LayerNorm(embed_dim)
        )

        # ============ 6. 初始化权重 ============
        self._init_weights()

        print(f"文本编码器初始化完成:")
        print(f"  - 骨干网络: {'BERT' if pretrained else 'Custom Transformer'}")
        print(f"  - Transformer维度: {transformer_width}")
        print(f"  - 输出维度: {embed_dim}")
        print(f"  - 参数量: {sum(p.numel() for p in self.parameters()):,}")

    def _init_weights(self):
        """初始化权重"""
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)

    def _freeze_pretrained_layers(self, freeze_layers: int):
        """冻结预训练BERT的特定层"""
        if not hasattr(self, 'pretrained_model'):
            return

        # 获取BERT的所有层
        layers = self.pretrained_model.encoder.layer

        # 冻结指定数量的层
        for i, layer in enumerate(layers):
            if i < freeze_layers:
                for param in layer.parameters():
                    param.requires_grad = False
                print(f"  冻结BERT第{i}层")

        print(f"  剩余{len(layers) - freeze_layers}层参与训练")

    def forward(self,
                text_tokens: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                return_all_tokens: bool = False) -> torch.Tensor:
        """
        前向传播
        """
        batch_size, seq_len = text_tokens.shape

        # ============ 步骤1：Token嵌入 + 位置嵌入 ============
        x = self.token_embedding(text_tokens)  # [B, L, transformer_width]
        x = x + self.positional_embedding[:seq_len, :].unsqueeze(0)

        # ============ 步骤2：通过Transformer主干 ============
        if self.use_pretrained:
            # 使用预训练BERT
            # 重要：我们需要告诉BERT使用我们提供的嵌入，而不是它自己的
            outputs = self.pretrained_model(
                inputs_embeds=x,  # 使用我们自己的嵌入
                attention_mask=attention_mask,
                output_hidden_states=True
            )

            # BERT返回last_hidden_state [B, L, bert_hidden_size]
            x = outputs.last_hidden_state

            # 如果维度不匹配，通过适配层
            x = self.bert_adapter(x)  # [B, L, transformer_width]
        else:
            # 使用自定义Transformer
            if attention_mask is not None:
                # 转换为Transformer需要的mask格式
                # attention_mask: [B, L] 中的1表示真实token
                src_key_padding_mask = (attention_mask == 0)  # True表示需要mask的位置
                x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
            else:
                x = self.transformer(x)

        # ============ 步骤3：Layer Normalization ============
        x = self.ln_final(x)

        # ============ 步骤4：获取句子级表示 ============
        # 使用[EOS]标记（最后一个有效token）的表示
        if attention_mask is not None:
            # 找到每个序列最后一个有效token的位置
            last_token_indices = attention_mask.sum(dim=1) - 1  # [B]
            # 确保索引有效
            last_token_indices = torch.clamp(last_token_indices, min=0)

            batch_indices = torch.arange(batch_size, device=x.device)
            sentence_features = x[batch_indices, last_token_indices, :]
        else:
            sentence_features = x[:, -1, :]

        # ============ 步骤5：投影到共享空间 ============
        projected = self.projection(sentence_features)
        normalized = F.normalize(projected, dim=-1)

        if return_all_tokens:
            all_tokens_projected = self.projection(x)
            all_tokens_normalized = F.normalize(all_tokens_projected, dim=-1)
            return normalized, all_tokens_normalized

        return normalized


class CLIPTokenizer:
    """
    CLIP分词器包装器

    处理文本的分词、填充和截断
    """

    def __init__(self, max_length: int = 77):
        self.max_length = max_length
        # 使用BERT的分词器作为基础
        self.tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')

        # 添加特殊标记
        self.special_tokens = {
            'bos_token': '[CLS]',
            'eos_token': '[SEP]',
            'pad_token': '[PAD]',
            'unk_token': '[UNK]'
        }

        print(f"分词器初始化完成:")
        print(f"  - 词表大小: {len(self.tokenizer)}")
        print(f"  - 最大长度: {max_length}")

    def __call__(self,
                 texts: List[str],
                 padding: bool = True,
                 truncation: bool = True,
                 return_tensors: str = 'pt') -> dict:
        """
        将文本转换为token IDs

        参数:
            texts: 文本列表
            padding: 是否填充到最大长度
            truncation: 是否截断过长的文本
            return_tensors: 返回的张量类型

        返回:
            包含input_ids和attention_mask的字典
        """
        # 使用HuggingFace的分词器
        encoding = self.tokenizer(
            texts,
            padding='max_length' if padding else False,
            truncation=truncation,
            max_length=self.max_length,
            return_tensors=return_tensors,
            return_attention_mask=True
        )

        return {
            'input_ids': encoding['input_ids'],
            'attention_mask': encoding['attention_mask']
        }


# ============ 测试代码 ============
def test_text_encoder():
    """测试文本编码器的基本功能"""

    print("=" * 50)
    print("测试文本编码器")
    print("=" * 50)

    # 创建模型 - 使用正确的transformer_width=768
    model = TextEncoder(
        embed_dim=512,
        transformer_width=768,  # BERT-base的隐藏维度
        pretrained=True
    )

    tokenizer = CLIPTokenizer(max_length=77)

    # 测试文本
    texts = [
        "a photo of a cat",
        "a dog playing in the park",
        "a beautiful sunset over the ocean",
        "a delicious pizza with toppings"
    ]

    print(f"\n测试文本:")
    for i, text in enumerate(texts):
        print(f"  {i + 1}. '{text}'")

    # 分词
    print(f"\n分词处理...")
    encoding = tokenizer(texts)

    print(f"输入IDs形状: {encoding['input_ids'].shape}")
    print(f"注意力掩码形状: {encoding['attention_mask'].shape}")

    # 前向传播
    print(f"\n执行前向传播...")
    with torch.no_grad():
        features = model(
            encoding['input_ids'],
            attention_mask=encoding['attention_mask']
        )

    print(f"\n输出特征:")
    print(f"  - 形状: {features.shape}")
    print(f"  - 预期形状: [{len(texts)}, 512]")
    print(f"  - 特征统计: 均值={features.mean().item():.4f}, 标准差={features.std().item():.4f}")

    # 验证L2归一化
    norms = torch.norm(features, dim=1)
    print(f"  - L2范数: {norms}")
    print(f"  - 是否单位向量: {torch.allclose(norms, torch.ones_like(norms), atol=1e-6)}")

    # 测试梯度流动
    print(f"\n测试梯度流动...")
    model.train()
    features = model(encoding['input_ids'], encoding['attention_mask'])
    loss = features.sum()
    loss.backward()

    # 检查哪些层有梯度
    print("可训练参数梯度状态:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is not None:
                print(f"  ✓ {name}: 梯度存在")
            else:
                print(f"  ✗ {name}: 梯度为None")

    print("\n✓ 文本编码器测试通过！")
    return model, tokenizer


# ============ 可视化辅助函数 ============
def visualize_text_features(model, tokenizer, texts):
    """
    可视化文本特征的相似度矩阵

    这展示了不同文本在特征空间中的关系
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 编码文本
    encoding = tokenizer(texts)
    with torch.no_grad():
        features = model(encoding['input_ids'], encoding['attention_mask'])

    # 计算相似度矩阵
    similarity = features @ features.T

    # 可视化
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        similarity.numpy(),
        xticklabels=texts,
        yticklabels=texts,
        annot=True,
        fmt='.2f',
        cmap='viridis'
    )
    plt.title('文本特征相似度矩阵')
    plt.tight_layout()
    plt.show()


# 运行测试
if __name__ == "__main__":
    model, tokenizer = test_text_encoder()

    # 测试相似度可视化
    texts = [
        "a cat sitting on a couch",
        "a dog playing fetch",
        "a cat sleeping in a basket",
        "a car driving on the road"
    ]

    print("\n" + "=" * 50)
    print("测试文本相似度计算")
    print("=" * 50)

    encoding = tokenizer(texts)
    with torch.no_grad():
        features = model(encoding['input_ids'], encoding['attention_mask'])

    # 计算相似度
    similarity = features @ features.T

    print("\n文本相似度矩阵:")
    for i in range(len(texts)):
        for j in range(len(texts)):
            if i <= j:  # 只显示上三角
                sim = similarity[i, j].item()
                print(f"  '{texts[i]}' <-> '{texts[j]}': {sim:.3f}")