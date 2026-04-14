import os
import time
import pandas as pd
import numpy as np
import ast
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

def plot_training_curve(train_losses, val_losses, train_accuracies, val_accuracies,
                        filename_loss='loss_curve.svg', filename_acc='accuracy_curve.png'):
    plt.rcParams['font.family'] = 'Times New Roman'

    # 第一张图：Loss 曲线
    plt.figure(figsize=(6, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch', fontsize=18)
    plt.ylabel('Loss', fontsize=18)
    plt.xticks(fontsize=14)  # x轴刻度字体
    plt.yticks(fontsize=14)  # y轴刻度字体
    plt.legend(fontsize=14)
    plt.grid(True)
    plt.title('Loss Curve', fontsize=20)
    plt.tight_layout()
    plt.savefig(filename_loss)
    plt.show()

    # 第二张图：Accuracy 曲线
    plt.figure(figsize=(6, 5))
    plt.plot(np.array(train_accuracies) * 100, label='Train Acc')
    plt.plot(np.array(val_accuracies) * 100, label='Val Acc')
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Accuracy (%)', fontsize=14)
    plt.legend()
    plt.grid(True)
    plt.title('Accuracy Curve', fontsize=16)
    plt.tight_layout()
    plt.savefig(filename_acc)
    plt.show() 

def train(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, count = 0.0, 0, 0

    for batch in loader:
        x, y = batch
        x, y = x.to(device), y.to(device)

        # 清空梯度, PyTorch 默认 梯度会累加，必须手动清零
        optimizer.zero_grad()
        out = model(x)

        # 计算损失
        loss = criterion(out, y)  

        # 反向传播，就是计算梯度
        loss.backward()

        # 更新参数
        optimizer.step()

        total_loss += loss.item()
        pred = out.argmax(dim=1)
        correct += (pred == y).sum().item()
        count += y.size(0)

    avg_loss = total_loss / len(loader)
    accuracy = correct / count
    return avg_loss, accuracy

class TransformerClassifier(nn.Module):
    def __init__(self, input_dim=3, model_dim=64, num_heads=4, num_layers=2, num_classes=5, seq_len=30, dropout=0.1):
        super().__init__()

        # 用 Conv1d 替代 Linear，去掉 bias
        self.embedding = nn.Sequential(
            nn.Conv1d(input_dim, model_dim, kernel_size=3, padding=1, bias=False),  # 接受3通道输入
            nn.ReLU(),
            nn.Conv1d(model_dim, model_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU()
        )
        self.pos_encoding = nn.Parameter(torch.randn(1, seq_len, model_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            batch_first=True,
            dropout=dropout
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(model_dim, num_classes)

    def forward(self, x, return_feature=False):  # 加入 return_feature 参数
        x = x.view(x.size(0), 3, 30)  # (batch_size, 3, seq_len)
        x = self.embedding(x)        # (batch_size, model_dim, seq_len)
        x = x.permute(0, 2, 1)       # (batch_size, seq_len, model_dim)

        x = x + self.pos_encoding[:, :x.size(1), :]
        x = self.encoder(x)
        x = x.mean(dim=1)
        x = self.dropout(x)
        
        if return_feature:
            return self.classifier(x), x  # 返回分类结果 和 特征
        else:
            return self.classifier(x)

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, count = 0.0, 0, 0

    with torch.no_grad():
        for batch in loader:
            x, y = batch
            x, y = x.to(device), y.to(device)

            out = model(x)
            loss = criterion(out, y)

            total_loss += loss.item()
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            count += y.size(0)

    avg_loss = total_loss / len(loader)
    accuracy = correct / count
    return avg_loss, accuracy

def safe_convert(value):
    """解析字符串列表并转换为浮点数"""
    if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
        try:
            return float(ast.literal_eval(value)[0])  # 提取列表中第一个元素
        except Exception:
            pass
    try:
        return float(value)
    except:
        return np.nan  # 如果转换失败，返回 NaN
def read_data(data_root="/home/junjun/ai-insar/from_peiyang/train_data"):
    def compute_derivatives(data):
        # 一阶差分
        diff1 = np.diff(data, n=1, axis=1)
        diff1 = np.concatenate([diff1[:, :1], diff1], axis=1)  # 保持维度一致，前面补一个值

        # 二阶差分
        diff2 = np.diff(diff1, n=1, axis=1)
        diff2 = np.concatenate([diff2[:, :1], diff2], axis=1)  # 同理补一个值

        return diff1, diff2

    all_features, all_labels = [], []

    if not os.path.exists(data_root):
        print(f"路径不存在: {data_root}")
        return [], []

    file_list = [f for f in os.listdir(data_root) if f.endswith(".csv")]
    if len(file_list) == 0:
        print(f"文件夹为空或没有 CSV 文件: {data_root}")
        return [], []

    for file_name in file_list:
        file_path = os.path.join(data_root, file_name)
        try:
            df = pd.read_csv(file_path, header=None, skiprows=1)
            with open(file_path, 'r') as f:
                header = f.readline().strip().split(',')
            try:
                phase_start_idx = header.index("phase_0")
                phase_end_idx = phase_start_idx + 30
            except ValueError:
                print(f"{file_name} 中找不到 'phase_0'，已跳过该文件")
                continue

            feature_raw = df.iloc[:, phase_start_idx:phase_end_idx]
            feature_data = feature_raw.applymap(safe_convert).values

            label_data = df.iloc[:, -1].apply(safe_convert).astype(np.int64).values

            if np.isnan(feature_data).any() or np.isnan(label_data).any():
                print(f"{file_name} 中存在无效值，已跳过")
                continue

            # 添加导数特征
            diff1, diff2 = compute_derivatives(feature_data)

            # 合并为三通道：[N, 3, 30]
            feature_3channel = np.stack([feature_data, diff1, diff2], axis=1)
            all_features.append(feature_3channel)
            all_labels.append(label_data)

        except Exception as e:
            print(f"读取文件 {file_name} 时出错: {e}")

    if len(all_features) == 0 or len(all_labels) == 0:
        raise ValueError("没有读取到任何数据，请检查文件路径和内容。")

    # 拼接所有样本
    all_features = np.concatenate(all_features, axis=0).astype(np.float32)  # shape: (总样本数, 3, 30)
    all_labels = np.concatenate(all_labels, axis=0).astype(np.int64)

    train_features, test_features, train_labels, test_labels = train_test_split(
        all_features, all_labels, test_size=0.1, random_state=42, stratify=all_labels
    )
    train_features, val_features, train_labels, val_labels = train_test_split(
        train_features, train_labels, test_size=0.1, random_state=42, stratify=train_labels)

    # 特征标准化（分别对每个通道进行标准化）
    scalers = []
    for c in range(3):  # 3个通道
        scaler = StandardScaler()
        scaler.fit(train_features[:, c, :])
        train_features[:, c, :] = scaler.transform(train_features[:, c, :])
        val_features[:, c, :] = scaler.transform(val_features[:, c, :])
        test_features[:, c, :] = scaler.transform(test_features[:, c, :])
        scalers.append(scaler)
    return train_features, train_labels, val_features, val_labels, test_features, test_labels

def main():
    # ========== 参数设置 ==========
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EPOCHS = 200
    early_stop = 10
    best_val_acc = 0
    patience = 0
    start_time = time.time()

    # 数据加载（你需自行替换这部分）
    label_names = ['right', 'piecewise_linear', 'linear_quadratic', 'power_law', 'step']

    # 读取数据
    train_features, train_labels, val_features, val_labels, test_features, test_labels = read_data()

    # 转换为 TensorDataset
    train_set = TensorDataset(torch.tensor(train_features, dtype=torch.float32),
                            torch.tensor(train_labels, dtype=torch.long))  # 适用于 CrossEntropyLoss

    val_set = TensorDataset(torch.tensor(val_features, dtype=torch.float32),
                            torch.tensor(val_labels, dtype=torch.long))

    test_set = TensorDataset(torch.tensor(test_features, dtype=torch.float32),
                            torch.tensor(test_labels, dtype=torch.long))

    # 设置 batch_size
    batch_size = 64
    train_iter = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_iter = DataLoader(val_set, batch_size=batch_size)
    test_iter = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    # 检查一个批次的数据形状
    for batch in train_iter:
        features, labels = batch
        break
    print(f"一个批次的特征形状: {features.shape}")  
    print(f"一个批次的标签形状: {labels.shape}")

    # # ========== 模型、损失、优化器 ==========
    model = TransformerClassifier(
        input_dim=3,
        model_dim=64,          # 提升维度
        num_heads=8,
        num_layers=4,           # 加深模型
        num_classes=5,
        seq_len=30,
        dropout=0.1
    ).to(device)

    # 设置损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4) # 学习率调整
    # 动态调整学习率
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # ========== 训练 ==========
    all_losses, all_val_losses = [], []
    all_accuracies, all_val_accuracies = [], []

    model_path = '/home/junjun/ai-insar/from_peiyang/transformer/model_pth/best_model_dropout.pth'

    for epoch in range(EPOCHS):
        train_loss, train_acc = train(model, train_iter, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_iter, criterion, device)
        scheduler.step()

        all_losses.append(train_loss)
        all_accuracies.append(train_acc)
        all_val_losses.append(val_loss)
        all_val_accuracies.append(val_acc)

        print(f"Epoch [{epoch + 1}/{EPOCHS}], "
              f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_acc * 100:.2f}%, "
              f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc * 100:.2f}%")

        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience = 0
            torch.save(model.state_dict(), model_path)
        else:
            patience += 1
            if patience >= early_stop:
                print("Early stopping triggered.")
                break

    total_time = time.time() - start_time
    plot_training_curve(all_losses, all_val_losses, all_accuracies, all_val_accuracies) 

    # ========== 加载最优模型并评估 ==========
    model.load_state_dict(torch.load(model_path))
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in test_iter:
            x, y = x.to(device), y.to(device)
            out = model(x)
            preds = torch.argmax(out, dim=1)
            y_true.extend(y.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())


if __name__ == "__main__":
    main()

    