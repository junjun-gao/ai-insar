#%%
import numpy as np
import csv
import json
import random
import ambiguity_function as af
import multiprocessing
import matplotlib.pyplot as plt
from collections import Counter

import importlib
importlib.reload(af)

# 基本参数
Nifg = 30
v_range = np.arange(-0.003, 0, 0.001)
a_range = np.arange(-0.800, 0, 0.01)  
Nifg = 30  # 时序长度

right_target = 800
error_target = 2000

right_file = "right_linear+quadratic.csv"
error_file = "error_linear+quadratic.csv"

# 写入CSV文件头
header = ["break_point", "noise_level"] + [f"phase_{i}" for i in range(Nifg)] + ["label"]
for file in [right_file, error_file]:
    with open(file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

# 采样函数
def generate_sample(_):
    try:
        break_point = random.randint(3, Nifg - 3)
        noise_level = random.randint(0, 60)

        a = np.random.choice(a_range)  # 随机选择一个 a
        v1 = round(np.random.choice(v_range), 3)
        x = np.arange(1, Nifg - break_point + 1 ).reshape(Nifg - break_point,1)
        v2 = (a * x * 12) / 365
        velocity = np.zeros((Nifg, 1))
        velocity[:break_point] = v1
        velocity[break_point:] = v2

        # 直接在内存中创建 param_file 字典
        param_file = {
            "Nifg": Nifg,
            "noise_level": noise_level,
            "param_simulation": {
                "height": 0,
                "velocity": velocity.tolist()
            },
            "break_point": break_point,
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
        est.simulate_arc_phase()
        obs_phase = est.arc_phase
        true_phase = est.phase_true
        est._periodogram_estimation()

        est_v_h_ph = est._param["height"] * est.h2ph + est._param["velocity"] * est.v2ph
        a = np.round((obs_phase - est_v_h_ph) / (2 * np.pi))
        unwrapped_phase = obs_phase - (2 * np.pi * a)

        if np.allclose(true_phase, unwrapped_phase, atol=1e-2):
            sample = [break_point, noise_level] + unwrapped_phase.tolist() + [0]
            return ('right', sample, break_point, noise_level)
        else:
            sample = [break_point, noise_level] + unwrapped_phase.tolist() + [2]
            return ('error', sample, break_point, noise_level)

    except Exception as e:
        print(f"发生错误：{e}")
        return None

# 统计采样信息
right_samples = []
error_samples = []
breakpoint_counter = Counter()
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
        sample_type, sample, break_point, noise_level = res

        if sample_type == 'right' and len(right_samples) < right_target:
            right_samples.append(sample)
            breakpoint_counter[break_point] += 1
            noise_counter[noise_level] += 1
        elif sample_type == 'error' and len(error_samples) < error_target:
            error_samples.append(sample)
            breakpoint_counter[break_point] += 1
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

print("样本生成完毕！800正确 + 2000错误 已保存。")

# 可视化分布
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.bar(breakpoint_counter.keys(), breakpoint_counter.values(), width=0.7)
plt.xlabel('Breakpoint')
plt.ylabel('Sample count')
plt.title('Breakpoint Distribution')

plt.subplot(1, 2, 2)
plt.bar(noise_counter.keys(), noise_counter.values(), width=0.7)
plt.xlabel('Noise Level')
plt.ylabel('Sample count')
plt.title('Noise Level Distribution')

plt.tight_layout()
plt.savefig("linear+quadratic_sample_distribution.png")
plt.show()
