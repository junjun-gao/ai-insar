#%%
import numpy as np
import csv
import ambiguity_function as af
import multiprocessing
import matplotlib.pyplot as plt
from collections import Counter
import random

import importlib
importlib.reload(af)

# 基本参数
Nifg = 30

k = np.arange(1, Nifg + 1, dtype=float).reshape(Nifg, 1)
BT = k * 12 / 365  # 时间基线（单位：年）
vi_range = np.arange(-0.500, 0, 0.01)  # m/yr
b_range = np.arange(-0.900, 0, 0.1)    # 幂指数

right_target = 800
error_target = 1000

right_file = "right_power_law.csv"
error_file = "error_power_law.csv"

# 写入CSV文件头
header = ["vi", "b", "noise_level"] + [f"phase_{i}" for i in range(Nifg)] + ["label"]
for file in [right_file, error_file]:
    with open(file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

# 采样函数
def generate_sample(_):
    try:
        noise_level = random.randint(0, 60)
        vi = float(np.random.choice(vi_range))
        b = float(np.random.choice(b_range))

        velocity = vi * (BT ** b)  # 幂律速率序列  # -1 < b < 0

        # 直接在内存中创建 param_file 字典
        param_file = {
            "Nifg": Nifg,
            "noise_level": noise_level,
            "param_simulation": {
                "height": 0,
                "velocity": velocity.tolist()
            },
            "break_point": 0,
            "step_orig": {
                "height": 0.1,
                "velocity": 0.0001
            },
            "std_param": 1,
            "param_orig": {
                "height": 0,
                "velocity": 0
            },
            "param_name": [
                "height",
                "velocity"
            ],
            "Num_search_min": {
                "height": 200,
                "velocity": 1460
            },
            "Num_search_max": {
                "height": 200,
                "velocity": 1460
            },
            "revisit_cycle": 12,
            "Bn": 100
            }

        est = af.Periodogram_estimation(param_file)
        est.simulate_arc_phase_step()
        obs_phase = est.arc_phase
        obs_phase = obs_phase - obs_phase[0]  # 去除初始相位
        true_phase = est.phase_true
        true_phase = true_phase - true_phase[0]  # 去除初始相位
        est._periodogram_estimation()

        est_v_h_ph = est._param["height"] * est.h2ph + est._param["velocity"] * est.v2ph
        a = np.round((obs_phase - est_v_h_ph) / (2 * np.pi))
        unwrapped_phase = obs_phase - (2 * np.pi * a)
        unwrapped_phase = unwrapped_phase - unwrapped_phase[0]  # 去除初始相位

        if np.allclose(true_phase, unwrapped_phase, atol=1e-2):
            sample = [a, b, noise_level] + unwrapped_phase.tolist() + [0]
            return ('right', sample, vi, b, noise_level)
        else:
            sample = [a, b, noise_level] + unwrapped_phase.tolist() + [3]
            return ('error', sample, vi, b, noise_level)

    except Exception as e:
        print(f"发生错误：{e}")
        return None

# 统计采样信息
right_samples = []
error_samples = []
vi_counter = Counter()
b_counter = Counter()
noise_counter = Counter()

# 多进程控制
pool = multiprocessing.Pool(processes=8)  # 你可以调整并行数，比如8

print("开始并行生成样本...")

while len(right_samples) < right_target or len(error_samples) < error_target:
    batch_size = 50  # 每次跑50个
    results = pool.map(generate_sample, range(batch_size))

    for res in results:
        if res is None:
            continue
        sample_type, sample, a, b, noise_level = res

        if sample_type == 'right' and len(right_samples) < right_target:
            right_samples.append(sample)
            vi_counter[a] += 1
            b_counter[b] += 1
            noise_counter[noise_level] += 1
        elif sample_type == 'error' and len(error_samples) < error_target:
            error_samples.append(sample)
            vi_counter[a] += 1
            b_counter[b] += 1
            noise_counter[noise_level] += 1

    print(f"当前：{len(right_samples)} 正确样本, {len(error_samples)} 错误样本")

pool.close()
pool.join()

# 保存最终数据
with open(right_file, "a", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(right_samples)

with open(error_file, "a", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(error_samples)

print("样本生成完毕！800正确 + 1000错误 已保存。")

# 可视化分布
plt.figure(figsize=(18, 5))

plt.subplot(1, 3, 1)
plt.bar(vi_counter.keys(), vi_counter.values(), width=0.7)
plt.xlabel('Initial velocity')
plt.ylabel('Sample count')
plt.title('Initial velocity Distribution')

plt.subplot(1, 3, 2)
plt.bar(b_counter.keys(), b_counter.values(), width=0.7)
plt.xlabel('Attenuation coefficient')
plt.ylabel('Sample count')
plt.title('Attenuation coefficient Distribution')

plt.subplot(1, 3, 3)
plt.bar(noise_counter.keys(), noise_counter.values(), width=0.7)
plt.xlabel('Noise Level')
plt.ylabel('Sample count')
plt.title('Noise Level Distribution')

plt.tight_layout()
plt.savefig("power_law_sample_distribution.png")
plt.show()

# %%
