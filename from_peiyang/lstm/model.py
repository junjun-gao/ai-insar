import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

import os
import numpy as np
import pandas as pd
import time
import ast
import matplotlib.pyplot as plt

# 画图相关
def plot_training_curve(train_losses, val_losses, train_accuracies, val_accuracies,
                        filename_loss='loss_curve.png', filename_acc='accuracy_curve.png'):
    # plt.rcParams['font.family'] = 'Times New Roman'

    # 第一张图：Loss 曲线
    plt.figure(figsize=(6, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch', fontsize=18)
    plt.ylabel('Loss', fontsize=18)
    plt.legend()
    plt.grid(True)
    plt.title('Loss Curve', fontsize=20)
    plt.tight_layout()
    plt.savefig(filename_loss)
    plt.show()

    # 第二张图：Accuracy 曲线
    plt.figure(figsize=(6, 5))
    plt.plot(np.array(train_accuracies) * 100, label='Train Acc')
    plt.plot(np.array(val_accuracies) * 100, label='Val Acc')
    plt.xlabel('Epoch', fontsize=18)
    plt.ylabel('Accuracy (%)', fontsize=18)
    plt.legend()
    plt.grid(True)
    plt.title('Accuracy Curve', fontsize=20)
    plt.tight_layout()
    plt.savefig(filename_acc)
    plt.show()

# 数据导入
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

# 模型
class RNN(nn.Module):
    def __init__(self, data_dim=3, rnn_dim=256, h_dim=128, n_output=5, num_layers=2, dropout = 0.01, rnn_cell='LSTM'):
        super().__init__()
        print(f"模型参数: data_dim={data_dim}, h_dim={h_dim}, rnn_dim={rnn_dim}, num_layers={num_layers}")
        
        # RNN层
        self.rnn = nn.LSTM(input_size=data_dim, hidden_size=rnn_dim, num_layers=num_layers, dropout=dropout, batch_first=False)

        # 解码器网络
        self.dec_fc = nn.Sequential(
            nn.Linear(rnn_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, n_output)  # 输出层，n_output为类别数量
        )
    
    def forward(self, input, return_feature=False):
        hiddens, _ = self.rnn(input)  # hiddens shape: [seq_len, batch, rnn_dim]
        last_hidden = hiddens[-1]     # shape: [batch, rnn_dim]

        logits = self.dec_fc(last_hidden)

        if return_feature:
            return logits, last_hidden
        else:
            return logits

# 训练和验证
def adjust_input_dims(inputs, fixed_seq_len=30, fixed_input_dim=3):
    """
    自动将输入调整为 [seq_len, batch, input_dim] 格式，并裁剪/填充到固定长度和维度
    """
    if inputs.dim() == 2:
        inputs = inputs.unsqueeze(0)  # [1, batch, feature]
    elif inputs.dim() == 3:
        if inputs.size(1) == 3 and inputs.size(2) == 30:
            inputs = inputs.permute(2, 0, 1)
        elif inputs.size(1) == 30:
            inputs = inputs.permute(1, 0, 2)
        else:
            inputs = inputs.permute(1, 0, 2)
    elif inputs.dim() == 4:
        inputs = inputs.squeeze(1) if inputs.size(1) == 1 else inputs[:, 0, :, :]
        inputs = inputs.permute(1, 0, 2)

    # 当前维度
    seq_len, batch, input_dim = inputs.shape

    # 固定输入维度：input_dim
    if input_dim < fixed_input_dim:
        pad_feat = torch.zeros((seq_len, batch, fixed_input_dim - input_dim), device=inputs.device)
        inputs = torch.cat([inputs, pad_feat], dim=2)
    elif input_dim > fixed_input_dim:
        inputs = inputs[:, :, :fixed_input_dim]

    # 固定时间长度：seq_len
    if seq_len < fixed_seq_len:
        pad_len = fixed_seq_len - seq_len
        pad = torch.zeros((pad_len, batch, fixed_input_dim), device=inputs.device)
        inputs = torch.cat([inputs, pad], dim=0)
    elif seq_len > fixed_seq_len:
        inputs = inputs[:fixed_seq_len, :, :]

    return inputs

def train(model, data_iter, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for x, y in data_iter:
        x = adjust_input_dims(x).to(device)    # 三通道
        # x = x.unsqueeze(2).permute(1, 0, 2)  # 调整输入维度为 [seq_len, batch_size, input_size]
        # x = x.unsqueeze(2).permute(2, 0, 1)
        y = y.to(device)
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        pred = outputs.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total

def evaluate(model, data_iter, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in data_iter:
            x = adjust_input_dims(x).to(device)   # 三通道
            # x = x.unsqueeze(2).permute(1, 0, 2)  # 调整输入维度为 [seq_len, batch_size, input_size]
            # x = x.unsqueeze(2).permute(2, 0, 1)
            y = y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            total_loss += loss.item() * y.size(0)
            pred = outputs.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return total_loss / total, correct / total


def main():
    # ========== 参数设置 ==========
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EPOCHS = 100
    early_stop = 10
    best_val_acc = 0
    patience = 0
    start_time = time.time()
    batch_size = 64

    # 数据加载（你需自行替换这部分）
    label_names = ['right', 'piecewise linear', 'linear+quadratic', 'power law', 'step']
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

    # # ========== 模型、损失、优化器 ==========
    # 参数定义
    data_dim = 3
    h_dim = 128
    rnn_dim = 256
    num_layers = 2
    rnn_cell = 'LSTM'
    n_output = 5
    lr = 0.01
    dropout = 0.2

    # 创建模型
    model = RNN(
                data_dim=data_dim,
                rnn_dim=rnn_dim,
                h_dim=h_dim,
                n_output=n_output,
                num_layers=num_layers,
                dropout=dropout,
                rnn_cell=rnn_cell
                ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # ========== 训练 ==========
    all_losses, all_val_losses = [], []
    all_accuracies, all_val_accuracies = [], []

    model_path = '/home/junjun/ai-insar/from_peiyang/lstm/best_model_pic.pth'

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

    # ========== 加载最优模型并评估 ==========
    model.load_state_dict(torch.load(model_path))
    model.eval()
    all_preds, all_labels = [], []
    features, labels = [], []

    # 三通道
    with torch.no_grad():
        for x, y in val_iter:
            x = adjust_input_dims(x).to(device)
            y = y.to(device)
            logits, last_feat = model(x, return_feature=True)
            
            _, preds = torch.max(logits, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            
            features.append(last_feat.cpu().numpy())
            labels.append(y.cpu().numpy())

    features = np.vstack(features)  # 更健壮拼接
    labels = np.concatenate(labels, axis=0)

# ========== 输出结果 ==========
    plot_training_curve(all_losses, all_val_losses, all_accuracies, all_val_accuracies, 
                    filename_loss='train_val_loss.png',
                    filename_acc='train_val_accuracy.png')
if __name__ == "__main__":
    main()
    