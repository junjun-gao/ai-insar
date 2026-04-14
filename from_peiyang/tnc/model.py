import os
import ast

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import pandas as pd
import numpy as np
import itertools
import time
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def plot_training_curve(train_losses, val_losses, train_accuracies, val_accuracies,
                        filename_loss='loss_curve.png', filename_acc='accuracy_curve.png'):
    # plt.rcParams['font.family'] = 'Times New Roman'
    # 第一张图：Loss 曲线
    plt.rcParams['font.family'] = 'Times New Roman'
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
def truncate(number, digits):
    stepper = 10.0 ** digits
    return int(number * stepper) / stepper
def plot_confusion_matrix(cm, classes, cmap=plt.cm.PuRd,
                          filename="confusion_matrix_pic.png"):
    # 设置全局字体为 Times New Roman

    # plt.rcParams['font.family'] = 'Times New Roman'
    
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, fontsize=12)
    plt.yticks(tick_marks, classes, fontsize=12)

    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        val = truncate(cm[i, j], 2)  # 仅截断，不四舍五入
        plt.text(j, i, f"{val:.2f}",  # 小数形式
                 horizontalalignment="center",
                 fontsize=14,
                 fontweight='bold',
                 color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True label', fontsize=18)
    plt.xlabel('Predicted label', fontsize=18)
    plt.title('Confusion Matrix', fontsize=20)
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()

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

# 模型定义
class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation, padding, dropout):
        super().__init__()
        self.conv1 = nn.utils.weight_norm(nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation=dilation))
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = nn.utils.weight_norm(nn.Conv1d(out_channels, out_channels, kernel_size, stride, padding, dilation=dilation))
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.init_weights()

    def init_weights(self):
        nn.init.kaiming_normal_(self.conv1.weight)
        nn.init.kaiming_normal_(self.conv2.weight)
        if self.downsample is not None:
            nn.init.kaiming_normal_(self.downsample.weight)

    def forward(self, x, return_feature=False):
        out = self.dropout1(self.relu1(self.conv1(x)))
        out = self.dropout2(self.relu2(self.conv2(out)))
        out = out[:, :, :x.size(2)]  # 修剪输出长度以匹配输入
        res = x if self.downsample is None else self.downsample(x)
        return torch.relu(out + res)
# ---------- Temporal ConvNet ----------
class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.2):
        super().__init__()
        layers = []
        for i in range(len(num_channels)):
            dilation_size = 2 ** i
            in_ch = num_inputs if i == 0 else num_channels[i - 1]
            out_ch = num_channels[i]
            layers += [TemporalBlock(in_ch, out_ch, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size - 1) * dilation_size, dropout=dropout)]
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
# ---------- TCN Classifier ----------
class TCNClassifier(nn.Module):
    def __init__(self, input_size=3, num_classes=5, num_channels=[32, 64], kernel_size=3, dropout=0.01):
        super().__init__()
        self.tcn = TemporalConvNet(input_size, num_channels, kernel_size, dropout)
        self.fc = nn.Linear(num_channels[-1], num_classes)

    def forward(self, x, return_feature=False):
        y = self.tcn(x)  # shape: (batch, channels, seq_len)
        features = y[:, :, -1]  # 最后一个时间步作为特征向量
        out = self.fc(features)
        if return_feature:
            return out, features
        return out

def train(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)

def main():
    # ========== 参数设置 ==========
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EPOCHS = 200
    early_stop = 10
    best_val_acc = 0
    patience = 0
    start_time = time.time()

    # 数据加载（你需自行替换这部分）
    label_names = ['right', 'piecewise linear', 'linear+quadratic', 'power law', 'step']

    train_features, train_labels, val_features, val_labels, test_features, test_labels = read_data()
    train_set = TensorDataset(torch.tensor(train_features, dtype=torch.float32),
                          torch.tensor(train_labels, dtype=torch.long))  # 适用于 CrossEntropyLoss

    val_set = TensorDataset(torch.tensor(val_features, dtype=torch.float32),
                            torch.tensor(val_labels, dtype=torch.long))

    test_set = TensorDataset(torch.tensor(test_features, dtype=torch.float32),
                            torch.tensor(test_labels, dtype=torch.long))
    
    # 设置 batch_size
    batch_size = 32
    train_iter = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_iter = DataLoader(val_set, batch_size=batch_size)
    test_iter = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    
    # # ========== 模型、损失、优化器 ==========
    model = TCNClassifier(input_size=3, 
                          num_classes=5, 
                          num_channels=[32, 64, 128, 256], 
                          kernel_size=4, 
                          dropout=0.5).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # ========== 训练 ==========
    all_losses, all_val_losses = [], []
    all_accuracies, all_val_accuracies = [], []

    model_path = '/home/junjun/ai-insar/from_peiyang/TNC/model_pth/best_model_pic.pth'  # 4个通道 block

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
    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in test_iter:
            x, y = x.to(device), y.to(device)
            out = model(x)
            preds = torch.argmax(out, dim=1)
            y_true.extend(y.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

# ========== 输出结果 ==========
    # report_dict = classification_report(y_true, y_pred, output_dict=True)
    # report_df = pd.DataFrame(report_dict).T  # 转置后每行是一个类别
    # report_df.to_csv("/home/peiyang/pu_error_detection/TCN_model/optimization/classification_report_4block_3kernel_d0.5.csv")
    # evaluation_metrics(y_true, y_pred, total_time, filename='/home/peiyang/pu_error_detection/TCN_model/optimization/evaluation_metrics_4block_3kernel_d0.5.csv')
    plot_training_curve(all_losses, all_val_losses, all_accuracies, all_val_accuracies)

if __name__ == "__main__":
    main()