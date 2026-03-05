import gc
import random
import time
# 在导入pynvml之前添加
import os
import ctypes

from py3nvml import py3nvml
try:
    py3nvml.nvmlInit()
    device_count = py3nvml.nvmlDeviceGetCount()
    handle = py3nvml.nvmlDeviceGetHandleByIndex(0)
    print(f"GPU监控初始化成功")
except Exception as e:
    print(f"GPU监控初始化失败: {e}")
    handle = None
from mpmath import mp
from torch.cuda.amp import GradScaler, autocast
from torchvision.io import read_image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from pycocotools.coco import COCO
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Optional, Tuple, List
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms

from CLIP.ImageEncoder import ImageEncoder
from CLIP.TextEncoder import TextEncoder, CLIPTokenizer


class CLIPModel(nn.Module):
    """
    完整的CLIP多模态模型

    CLIP的核心思想：通过对比学习，让配对的图像-文本在特征空间靠近，
    不配对的图像-文本相互远离。
    """

    def __init__(self,
                 embed_dim: int = 512,
                 image_encoder: Optional[nn.Module] = None,
                 text_encoder: Optional[nn.Module] = None,
                 temperature: float = 0.5):  # 温度参数，控制softmax的平滑程度
        """
        参数:
            embed_dim: 特征嵌入维度
            image_encoder: 图像编码器实例
            text_encoder: 文本编码器实例
            temperature: 温度参数，值越小分布越尖锐
        """
        super().__init__()

        # 使用传入的编码器，或创建默认的
        self.image_encoder = image_encoder or ImageEncoder(embed_dim=embed_dim)
        self.text_encoder = text_encoder or TextEncoder(embed_dim=embed_dim)

        # 温度参数（可学习）
        self.temperature = nn.Parameter(torch.ones([]) * np.log(1 / 0.001))
        self.logit_scale = nn.Parameter(torch.ones([]) * 10.0)  # 固定为50

        print(f"CLIP模型初始化完成:")
        print(f"  - 嵌入维度: {embed_dim}")
        print(f"  - 初始logit_scale: {self.temperature.exp().item():.2f}")

    def forward(self, images, text_tokens, attention_mask=None):
        image_features = self.image_encoder(images)
        text_features = self.text_encoder(text_tokens, attention_mask)

        # ===== 直接使用logit_scale =====
        logit_scale = self.logit_scale
        # 限制范围，防止过大
        logit_scale = torch.clamp(logit_scale, min=1.0, max=50.0)

        return image_features, text_features, logit_scale


class ContrastiveLoss(nn.Module):
    def forward(self, image_features, text_features, logit_scale):
        batch_size = image_features.shape[0]

        # print(image_features.shape)
        # print(text_features.shape)

        # ===== 简化：直接计算相似度，不要人工放大 =====
        similarity = image_features @ text_features.T
        logits = logit_scale * similarity

        labels = torch.arange(batch_size, device=image_features.device)

        # 使用标签平滑但不要太强
        loss_i = F.cross_entropy(logits, labels, label_smoothing=0.05)
        loss_t = F.cross_entropy(logits.T, labels, label_smoothing=0.05)
        loss = (loss_i + loss_t) / 2

        with torch.no_grad():
            i2t_acc = (logits.argmax(dim=1) == labels).float().mean()
            t2i_acc = (logits.argmax(dim=0) == labels).float().mean()

            # 监控logits范围
            if torch.rand(1) < 0.01:
                print(f"logits范围: {logits.min():.2f}~{logits.max():.2f}, 均值: {logits.mean():.2f}")

        return loss, loss_i, loss_t, i2t_acc, t2i_acc


class CLIPDataset(Dataset):
    """
    简单的CLIP数据集包装器
    假设我们有配对的图像路径和文本描述
    """

    def __init__(self,
                 image_paths: List[str],
                 texts: List[str],
                 tokenizer,
                 transform=None,
                 image_size: int = 224,
                 shuffle_captions: bool = True):  # 新增参数，是否打乱caption
        """
        参数:
            image_paths: 图像文件路径列表
            texts: 对应的文本描述列表
            tokenizer: CLIP分词器
            transform: 图像变换
            shuffle_captions: 是否在训练时随机选择不同caption
        """
        self.image_paths = image_paths
        self.texts = texts
        self.tokenizer = tokenizer
        self.transform = transform or self._default_transform(image_size)
        self.shuffle_captions = shuffle_captions

        # ===== 构建图像到caption的映射 =====
        # 用于随机选择不同caption
        self.image_to_indices = {}
        for idx, img_path in enumerate(image_paths):
            if img_path not in self.image_to_indices:
                self.image_to_indices[img_path] = []
            self.image_to_indices[img_path].append(idx)

        assert len(image_paths) == len(texts), "图像和文本数量必须匹配"

        print(f"数据集初始化完成:")
        print(f"  - 总样本数: {len(self)}")
        print(f"  - 唯一图像数: {len(self.image_to_indices)}")
        print(f"  - 打乱caption: {shuffle_captions}")

    def _default_transform(self, image_size):
        """默认的图像预处理"""
        return transforms.Compose([
            transforms.Resize(image_size, interpolation=Image.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            )
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        all_indices = self.image_to_indices[image_path]

        # ===== 增加随机性 =====
        if len(all_indices) > 1 and self.shuffle_captions:
            # 70%的概率选择不同的caption（增加难度）
            if torch.rand(1).item() < 0.7:
                other_indices = [i for i in all_indices if i != idx]
                idx = random.choice(other_indices)

        # 加载图像
        image = Image.open(image_path).convert('RGB')
        # image = read_image(image_path).float() / 255.0
        image = self.transform(image)

        # 获取文本
        text = self.texts[idx]

        # 分词
        encoding = self.tokenizer([text])

        return {
            'images': image,
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
        }


class CLIPTrainer:
    """
    CLIP模型训练器（带实时绘图）
    """

    def __init__(self,
                 model: CLIPModel,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 lr: float = 5e-4,
                 weight_decay: float = 0.2,
                 warmup_steps: int = 100):

        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

        optimizer_grouped_parameters = [
            {
                "params": model.image_encoder.parameters(),
                "lr": lr * 0.1,  # 图像编码器用较小的学习率（因为已预训练）
            },
            {
                "params": model.text_encoder.parameters(),
                "lr": lr * 0.05,  # 文本编码器用更小的学习率（BERT已预训练）
            },
            {
                "params": [model.logit_scale],
                "lr": lr,  # 温度参数用较大的学习率
            },
        ]

        self.optimizer = optim.AdamW(
            optimizer_grouped_parameters,
            lr=lr,  # 默认学习率
            weight_decay=weight_decay,
            betas=(0.9, 0.98)
        )

        # 学习率调度器
        self.warmup_steps = warmup_steps
        self.scheduler = self._create_scheduler()

        # 损失函数
        self.criterion = ContrastiveLoss()

        # 训练历史
        self.history = {
            'train_loss': [],
            'train_i2t_acc': [],
            'train_t2i_acc': [],
            'val_loss': [],
            'val_i2t_acc': [],
            'val_t2i_acc': [],
            'epoch': []
        }

        self.current_step = 0

        # ============ 新增：实时绘图相关 ============
        self.fig = None
        self.axes = None
        self.lines = None
        # ===== 添加一个标志来控制是否启用绘图 =====
        self.enable_plotting = False  # 设为False关闭绘图

        # 只在启用时设置绘图
        if self.enable_plotting:
            self.setup_plot()

    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点继续训练"""
        if not os.path.exists(checkpoint_path):
            print(f"检查点文件不存在: {checkpoint_path}")
            return 0

        try:
            # 加载检查点
            checkpoint = torch.load(checkpoint_path, map_location='cuda')

            # 加载模型权重
            self.model.load_state_dict(checkpoint['model_state_dict'])

            # 加载优化器状态
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            # 恢复训练历史
            self.history = checkpoint['history']

            # 获取上次训练到的epoch
            start_epoch = checkpoint['epoch']

            print(f"成功从检查点恢复:")
            print(f"   - 上次训练到 epoch {start_epoch}")
            print(f"   - 上次训练 Loss: {checkpoint['train_loss']:.4f}")
            if checkpoint.get('val_loss'):
                print(f"   - 上次验证 Loss: {checkpoint['val_loss']:.4f}")
            if checkpoint.get('val_i2t_acc'):
                print(f"   - 上次验证 I2T Acc: {checkpoint['val_i2t_acc']:.4f}")

            return start_epoch

        except Exception as e:
            print(f"❌ 加载检查点失败: {e}")
            return 0

    def _cleanup_old_checkpoints(self, save_dir: str, keep_last: int = 2):
        """清理旧检查点，只保留最近keep_last个"""
        import glob
        import re

        # 获取所有检查点文件
        checkpoint_files = glob.glob(os.path.join(save_dir, 'checkpoint_epoch*.pth'))

        # 提取epoch编号并排序
        checkpoints = []
        for f in checkpoint_files:
            match = re.search(r'checkpoint_epoch(\d+)\.pth', os.path.basename(f))
            if match:
                epoch = int(match.group(1))
                checkpoints.append((epoch, f))

        # 按epoch排序（从大到小）
        checkpoints.sort(reverse=True)

        # 删除多余的检查点（跳过前keep_last个）
        deleted = 0
        for epoch, file_path in checkpoints[keep_last:]:
            try:
                os.remove(file_path)
                deleted += 1
                print(f"清理旧检查点: epoch {epoch}")
            except Exception as e:
                print(f"清理失败 {file_path}: {e}")

        if deleted > 0:
            print(f"已清理 {deleted} 个旧检查点，保留最近 {keep_last} 个")

    def get_latest_checkpoint(self, save_dir: str):
        """获取目录中最新的检查点文件路径"""
        import glob
        import re

        checkpoint_files = glob.glob(os.path.join(save_dir, 'checkpoint_epoch*.pth'))
        if not checkpoint_files:
            return None

        # 提取epoch编号
        epochs = []
        for f in checkpoint_files:
            match = re.search(r'checkpoint_epoch(\d+)\.pth', os.path.basename(f))
            if match:
                epochs.append((int(match.group(1)), f))

        if not epochs:
            return None

        # 返回epoch最大的文件
        latest = max(epochs, key=lambda x: x[0])
        return latest[1]

    def setup_plot(self):
        """设置实时绘图"""
        plt.ion()  # 开启交互模式
        self.fig, self.axes = plt.subplots(1, 2, figsize=(15, 5))

        # 损失曲线
        self.axes[0].set_xlabel('Batch')
        self.axes[0].set_ylabel('Loss')
        self.axes[0].set_title('Training Loss (Real-time)')
        self.axes[0].grid(True, alpha=0.3)
        self.lines = {}
        self.lines['train_loss'], = self.axes[0].plot([], [], 'b-', label='Train Loss', linewidth=1)
        self.axes[0].legend()

        # 准确率曲线
        self.axes[1].set_xlabel('Batch')
        self.axes[1].set_ylabel('Accuracy')
        self.axes[1].set_title('Training Accuracy (Real-time)')
        self.axes[1].grid(True, alpha=0.3)
        self.axes[1].set_ylim([0, 1])
        self.lines['i2t_acc'], = self.axes[1].plot([], [], 'r-', label='I2T Acc', linewidth=1)
        self.lines['t2i_acc'], = self.axes[1].plot([], [], 'g-', label='T2I Acc', linewidth=1)
        self.axes[1].legend()

        # 存储实时数据
        self.real_time_data = {
            'batches': [],
            'loss': [],
            'i2t_acc': [],
            't2i_acc': []
        }

        plt.tight_layout()
        plt.show()

    def update_plot(self, batch_idx, loss, i2t_acc, t2i_acc):
        if not self.enable_plotting:
            return
        """更新实时绘图"""
        self.real_time_data['batches'].append(batch_idx)
        self.real_time_data['loss'].append(loss)
        self.real_time_data['i2t_acc'].append(i2t_acc)
        self.real_time_data['t2i_acc'].append(t2i_acc)

        # 更新损失曲线
        self.lines['train_loss'].set_data(self.real_time_data['batches'],
                                          self.real_time_data['loss'])

        # 更新准确率曲线
        self.lines['i2t_acc'].set_data(self.real_time_data['batches'],
                                       self.real_time_data['i2t_acc'])
        self.lines['t2i_acc'].set_data(self.real_time_data['batches'],
                                       self.real_time_data['t2i_acc'])

        # 调整坐标轴范围
        for ax in self.axes:
            ax.relim()
            ax.autoscale_view()

        # 重绘
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def _create_scheduler(self):
        """创建带有warmup的学习率调度器"""

        def lr_lambda(step):
            if step < self.warmup_steps:
                return float(step) / float(max(1, self.warmup_steps))
            return 1.0

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def train_epoch(self, epoch: int) -> dict:
        """训练一个epoch（带实时绘图）"""
        self.model.train()
        # 初始化梯度缩放器
        scaler = GradScaler()
        total_loss = 0
        total_i2t_acc = 0
        total_t2i_acc = 0
        num_batches = 0

        # 添加计时器
        data_time = 0
        forward_time = 0
        loss_time = 0
        backward_time = 0

        # 梯度累积步数（如果batch_size小）
        accumulation_steps = 4

        # 清零梯度
        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(self.train_loader):
            t1 = time.time()
            # 打印学习率
            if batch_idx == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch {epoch} 当前学习率: {current_lr:.8f}")

            device = next(self.model.parameters()).device
            images = batch['images'].to(device, non_blocking=True)
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(device, non_blocking=True)
            t2 = time.time()
            data_time += t2 - t1
            t1 = time.time()

            # ===== 混合精度前向传播 =====
            with autocast():
                image_features, text_features, logit_scale = self.model(
                    images, input_ids, attention_mask
                )

                # 打印logit_scale看看温度参数
                if batch_idx == 0:
                    print(f"当前logit_scale: {logit_scale.item():.4f} (温度: {1 / logit_scale.item():.4f})")

                loss, loss_i, loss_t, i2t_acc, t2i_acc = self.criterion(
                    image_features, text_features, logit_scale
                )

                # ===== 关键修复：将loss除以累积步数 =====
                loss = loss / accumulation_steps

            t2 = time.time()
            forward_time += t2 - t1
            t1 = time.time()

            # ===== 混合精度反向传播（只调用一次） =====
            scaler.scale(loss).backward()

            t2 = time.time()
            backward_time += t2 - t1

            # 每10个batch打印时间分析
            if batch_idx % 10 == 0 and batch_idx > 0:
                total = data_time + forward_time + loss_time + backward_time
                print(f"\n时间分析(最近10个batch):")
                print(f"  数据加载: {data_time:.2f}s ({data_time / total * 100:.1f}%)")
                print(f"  前向传播: {forward_time:.2f}s ({forward_time / total * 100:.1f}%)")
                print(f"  损失计算: {loss_time:.2f}s ({loss_time / total * 100:.1f}%)")
                print(f"  反向传播: {backward_time:.2f}s ({backward_time / total * 100:.1f}%)")
                print(f"  总计: {total:.2f}s")

                # 重置计时器
                data_time = forward_time = loss_time = backward_time = 0

            # ===== 每accumulation_steps步才更新参数 =====
            if (batch_idx + 1) % accumulation_steps == 0:
                # 梯度裁剪前检查
                total_norm = 0
                for p in self.model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5

                # ===== 如果梯度太小，放大学习率 =====
                if total_norm < 0.01 and epoch > 1:
                    print(f"\n 梯度太小 ({total_norm:.4f})，临时提高学习率")
                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] *= 1.5

                # 梯度裁剪
                scaler.unscale_(self.optimizer)
                # ===== 优化：每两次更新才做一次梯度裁剪 =====
                if (batch_idx + 1) % (accumulation_steps * 2) == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

                # 更新参数
                scaler.step(self.optimizer)
                scaler.update()
                self.scheduler.step()

                # 清零梯度
                self.optimizer.zero_grad()

            # 统计（使用 .item() 减少GPU->CPU传输）
            total_loss += loss.item() * accumulation_steps  # 恢复原始loss值用于统计
            total_i2t_acc += i2t_acc.item()
            total_t2i_acc += t2i_acc.item()
            num_batches += 1

            current_loss = loss.item() * accumulation_steps
            current_i2t_acc = i2t_acc.item()
            current_t2i_acc = t2i_acc.item()

            # 释放内存
            del image_features, text_features, logit_scale
            del loss_i, loss_t
            del images, input_ids, attention_mask

            # # 定期清空缓存
            # if batch_idx % 10 == 0 and torch.cuda.is_available():
            #     torch.cuda.empty_cache()

            # ===== 实时更新绘图 =====
            global_batch = (epoch - 1) * len(self.train_loader) + batch_idx
            if self.enable_plotting:  # 只在启用时调用
                self.update_plot(global_batch, current_loss, current_i2t_acc, current_t2i_acc)

            # 打印进度
            if batch_idx % 10 == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                avg_loss = total_loss / num_batches
                avg_i2t = total_i2t_acc / num_batches
                avg_t2i = total_t2i_acc / num_batches

                print(f"Epoch {epoch}, Batch {batch_idx}/{len(self.train_loader)}: "
                      f"Loss={avg_loss:.4f}, "
                      f"I2T Acc={avg_i2t:.4f}, "
                      f"T2I Acc={avg_t2i:.4f}, "
                      f"LR={current_lr:.6f}")

                # GPU状态监控
                if torch.cuda.is_available():
                    util = get_gpu_util()  # 方法一
                    print(f"  GPU: 计算{util['gpu_util']}% | 显存带宽{util['memory_util']}%")

                    # 也可以显示PyTorch内部显存
                    allocated = torch.cuda.memory_allocated(0) / 1024 ** 3
                    reserved = torch.cuda.memory_reserved(0) / 1024 ** 3
                    print(f"  PyTorch: 实际分配{allocated:.2f}GB | 缓存池{reserved:.2f}GB")

        return {
            'loss': total_loss / num_batches,
            'i2t_acc': total_i2t_acc / num_batches,
            't2i_acc': total_t2i_acc / num_batches
        }

    def validate(self) -> dict:
        """验证模型"""
        if not self.val_loader:
            return {}

        self.model.eval()
        total_loss = 0
        total_i2t_acc = 0
        total_t2i_acc = 0
        num_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                device = next(self.model.parameters()).device
                images = batch['images'].to(device)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)

                image_features, text_features, logit_scale = self.model(
                    images, input_ids, attention_mask
                )

                loss, _, _, i2t_acc, t2i_acc = self.criterion(
                    image_features, text_features, logit_scale
                )

                total_loss += loss.item()
                total_i2t_acc += i2t_acc.item()
                total_t2i_acc += t2i_acc.item()
                num_batches += 1

        return {
            'loss': total_loss / num_batches,
            'i2t_acc': total_i2t_acc / num_batches,
            't2i_acc': total_t2i_acc / num_batches
        }

    def train(self, num_epochs: int, save_dir: str = 'checkpoints', keep_last: int = 2, resume_from: str = None):
        """
        完整训练流程（带自动清理和断点续训）

        参数:
            num_epochs: 训练轮数
            save_dir: 模型保存目录
            keep_last: 保留最近几个检查点（默认2个）
            resume_from: 从指定检查点恢复，如果为'auto'则自动加载最新的
        """
        print("开始训练...")

        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)

        # 记录最佳验证准确率
        best_val_acc = 0.0

        # ===== 断点续训逻辑 =====
        start_epoch = 1
        if resume_from:
            if resume_from == 'auto':
                # 自动加载最新的检查点
                latest = self.get_latest_checkpoint(save_dir)
                if latest:
                    resume_from = latest
                    print(f"自动发现最新检查点: {resume_from}")
                else:
                    print("未找到检查点，从epoch 1开始训练")
                    resume_from = None

            if resume_from:
                start_epoch = self.load_checkpoint(resume_from) + 1
                if start_epoch > num_epochs:
                    print(f"检查点epoch {start_epoch - 1} 已达到目标epoch {num_epochs}，无需继续训练")
                    return
                print(f"从 epoch {start_epoch} 继续训练...")

        for epoch in range(start_epoch, num_epochs + 1):
            # ===== 更温和的温度策略 =====
            if epoch <= 2:
                self.model.logit_scale.requires_grad = False
                with torch.no_grad():
                    self.model.logit_scale.fill_(10.0)
            else:
                self.model.logit_scale.requires_grad = True

            print(f"\n{'=' * 50}")
            print(f"Epoch {epoch}/{num_epochs}")
            print(f"{'=' * 50}")

            # 训练
            train_metrics = self.train_epoch(epoch)
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_i2t_acc'].append(train_metrics['i2t_acc'])
            self.history['train_t2i_acc'].append(train_metrics['t2i_acc'])
            self.history['epoch'].append(epoch)

            print(f"\nEpoch {epoch} 训练完成:")
            print(f"  Loss: {train_metrics['loss']:.4f}")
            print(f"  I2T Accuracy: {train_metrics['i2t_acc']:.4f}")
            print(f"  T2I Accuracy: {train_metrics['t2i_acc']:.4f}")

            # 验证
            val_metrics = {}
            if self.val_loader:
                val_metrics = self.validate()
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_i2t_acc'].append(val_metrics['i2t_acc'])
                self.history['val_t2i_acc'].append(val_metrics['t2i_acc'])

                print(f"\nEpoch {epoch} 验证完成:")
                print(f"  Loss: {val_metrics['loss']:.4f}")
                print(f"  I2T Accuracy: {val_metrics['i2t_acc']:.4f}")
                print(f"  T2I Accuracy: {val_metrics['t2i_acc']:.4f}")

                # 更新最佳准确率
                current_val_acc = (val_metrics['i2t_acc'] + val_metrics['t2i_acc']) / 2
                if current_val_acc > best_val_acc:
                    best_val_acc = current_val_acc
                    # 保存最佳模型
                    best_path = os.path.join(save_dir, f'best_model_epoch{epoch}_acc{best_val_acc:.4f}.pth')
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'train_loss': train_metrics['loss'],
                        'val_loss': val_metrics['loss'],
                        'val_acc': best_val_acc,
                        'history': self.history,
                    }, best_path, _use_new_zipfile_serialization=False)
                    print(f"保存最佳模型: {best_path}")

            # ===== 每个epoch都保存一次检查点 =====
            checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'train_loss': train_metrics['loss'],
                'val_loss': val_metrics.get('loss', None),
                'val_i2t_acc': val_metrics.get('i2t_acc', None),
                'val_t2i_acc': val_metrics.get('t2i_acc', None),
                'history': self.history,
                'logit_scale': self.model.logit_scale.item(),
            }, checkpoint_path, _use_new_zipfile_serialization=False)
            print(f"保存检查点: {checkpoint_path}")

            # ===== 清理旧检查点，只保留最近keep_last个 =====
            self._cleanup_old_checkpoints(save_dir, keep_last)

            # 每5个epoch保存一个简化版本（省空间）
            if epoch % 5 == 0:
                simple_path = os.path.join(save_dir, f'model_epoch{epoch}.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'train_loss': train_metrics['loss'],
                    'val_i2t_acc': val_metrics.get('i2t_acc', None),
                }, simple_path, _use_new_zipfile_serialization=False)
                print(f"保存简化模型: {simple_path}")

        # 训练结束后保持图形显示
        plt.ioff()
        plt.show()

        # 保存最终模型
        final_path = os.path.join(save_dir, 'final_model.pth')
        torch.save({
            'epoch': num_epochs,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
        }, final_path, _use_new_zipfile_serialization=False)
        print(f"\n训练完成！最终模型保存到: {final_path}")

    def plot_training_history(self):
        """绘制完整的训练历史"""
        if not self.history['epoch']:
            print("没有可用的训练历史数据")
            return

        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # 损失曲线
        axes[0].plot(self.history['epoch'], self.history['train_loss'], 'b-o', label='Train Loss')
        if self.history['val_loss']:
            axes[0].plot(self.history['epoch'], self.history['val_loss'], 'r-o', label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 准确率曲线
        axes[1].plot(self.history['epoch'], self.history['train_i2t_acc'], 'r-o', label='Train I2T Acc')
        axes[1].plot(self.history['epoch'], self.history['train_t2i_acc'], 'g-o', label='Train T2I Acc')
        if self.history['val_i2t_acc']:
            axes[1].plot(self.history['epoch'], self.history['val_i2t_acc'], 'r--s', label='Val I2T Acc')
            axes[1].plot(self.history['epoch'], self.history['val_t2i_acc'], 'g--s', label='Val T2I Acc')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim([0, 1])

        plt.tight_layout()
        plt.show()


# ============ 测试完整的训练流程 ============
def prepare_real_data(data_root: str):
    """
    准备真实数据集
    假设数据格式为：
    data_root/
        images/
            image1.jpg
            image2.jpg
            ...
        captions.txt  # 每行格式: image_filename, caption
    """
    import os
    import pandas as pd

    # 读取标注文件
    captions_file = os.path.join(data_root, 'captions.txt')
    df = pd.read_csv(captions_file, header=None, names=['image_file', 'caption'])

    # 构建完整的图像路径
    image_paths = [os.path.join(data_root, 'images', fname) for fname in df['image_file']]
    texts = df['caption'].tolist()

    return image_paths, texts


def train_real_clip():
    """真实的CLIP训练流程（使用COCO数据集）"""

    print("=" * 50)
    print("开始真实CLIP模型训练")
    print("=" * 50)

    # ============ 1. 设置参数 ============
    embed_dim = 512
    batch_size = 64  # 如果GPU内存不足，可以减小到16或8
    num_epochs = 30
    learning_rate = 5e-4
    # 修改为您的COCO数据集路径
    coco_root = "D:/AI/"  # 请修改为您的实际路径

    # 清空GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"初始GPU内存: {torch.cuda.memory_allocated(0) / 1024 ** 3:.2f} GB")

    # ============ 2. 准备COCO数据 ============
    print("\n准备COCO数据...")

    # 加载COCO标注
    annotation_file = os.path.join(coco_root, 'annotations', 'captions_train2017.json')
    coco = COCO(annotation_file)

    # 获取所有图像ID
    image_ids = list(coco.imgs.keys())

    # 为了快速测试，可以先用少量数据
    image_ids = image_ids[:1000]  # 取消注释以使用5000张图像测试

    image_paths = []
    texts = []

    print(f"加载COCO数据，共{len(image_ids)}张图像...")
    for img_id in image_ids:
        # 获取图像信息
        img_info = coco.imgs[img_id]
        # COCO 2017的文件名格式是 000000000001.jpg
        img_file = f"{img_id:012d}.jpg"
        img_path = os.path.join(coco_root, 'train2017', img_file)

        # 获取对应的caption（每个图像有5个caption）
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)

        for ann in anns:
            image_paths.append(img_path)
            texts.append(ann['caption'])

    print(f"总共有{len(image_paths)}个图像-文本对")

    # ============ 3. 划分训练集和验证集 ============
    from sklearn.model_selection import train_test_split

    # 使用索引进行划分，避免重复数据
    indices = list(range(len(image_paths)))
    train_indices, val_indices = train_test_split(
        indices, test_size=0.1, random_state=42
    )

    train_image_paths = [image_paths[i] for i in train_indices]
    train_texts = [texts[i] for i in train_indices]
    val_image_paths = [image_paths[i] for i in val_indices]
    val_texts = [texts[i] for i in val_indices]

    # 创建分词器
    tokenizer = CLIPTokenizer(max_length=77)

    # 创建数据集
    train_dataset = CLIPDataset(train_image_paths, train_texts, tokenizer)
    val_dataset = CLIPDataset(val_image_paths, val_texts, tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # 可以使用多进程
        pin_memory=False,  # 启用pin_memory加速GPU传输
        # prefetch_factor=2,
        # persistent_workers=True  # 保持workers存活
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")

    # ============ 4. 创建模型 ============
    print("\n创建模型...")
    model = CLIPModel(embed_dim=embed_dim)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    # if hasattr(torch, 'compile'):
    #     model = torch.compile(model)  # 加速20-30%
    #     print("使用 torch.compile 加速")
    print(f"使用设备: {device}")

    # ============ 5. 创建训练器并开始训练 ============
    trainer = CLIPTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=learning_rate,
        weight_decay=0.2,
        warmup_steps=20
    )

    trainer.grad_clip_norm = 2.0  # 放宽梯度裁剪

    # 开始训练（指定保存目录）
    trainer.train(
        num_epochs=num_epochs,
        save_dir='./clip_checkpoints',
        keep_last=2,
        resume_from='auto'  # 自动加载最新的检查点
    )
    trainer.plot_training_history()

    # ============ 6. 保存模型 ============
    save_path = 'clip_model_coco.pth'
    torch.save({
        'model_state_dict': model.state_dict(),
        'embed_dim': embed_dim,
        'temperature': model.temperature.item(),
    }, save_path)
    print(f"\n模型已保存到: {save_path}")

    return model, trainer


def prepare_coco_dataset(coco_root: str):
    """
    准备COCO数据集
    需要先下载COCO数据集：http://cocodataset.org/
    """
    from pycocotools.coco import COCO

    # 加载COCO标注
    annotation_file = os.path.join(coco_root, 'annotations', 'captions_train2017.json')
    coco = COCO(annotation_file)

    # 获取所有图像ID
    image_ids = list(coco.imgs.keys())

    image_paths = []
    texts = []

    for img_id in image_ids:
        # 获取图像文件名
        img_info = coco.imgs[img_id]
        img_file = f"{img_info['file_name']:012d}.jpg"  # COCO文件名格式
        img_path = os.path.join(coco_root, 'images', 'train2017', img_file)

        # 获取对应的caption（每个图像有5个caption）
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)

        for ann in anns:
            image_paths.append(img_path)
            texts.append(ann['caption'])

    return image_paths, texts

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def get_gpu_util():
    if handle is None:
        return {'gpu_util': 'N/A', 'memory_util': 'N/A'}

    try:
        util = py3nvml.nvmlDeviceGetUtilizationRates(handle)
        return {
            'gpu_util': util.gpu,
            'memory_util': util.memory
        }
    except:
        return {'gpu_util': 'N/A', 'memory_util': 'N/A'}

if __name__ == "__main__":

    # mp.set_start_method('spawn', force=True)
    gc.collect()

    # 选择训练模式
    mode = "real"  # "test" 或 "real"

    if mode == "real":
        # 真实训练模式
        try:
            model, trainer = train_real_clip()

            print("\n" + "=" * 50)
            print("CLIP模型训练完成！")
            print("=" * 50)

        except Exception as e:
            print(f"训练出错: {e}")
