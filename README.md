# FuXi-γ Reproduction

复现论文：**FuXi-γ: Efficient Sequential Recommendation with Exponential-Power Temporal Encoder and Diagonal-Sparse Positional Mechanism** (KDD 2026, arXiv:2512.12740)

原始代码仓库：https://github.com/Yeedzhi/FuXi-gamma

---

## 复现结果

### 实验 1：MovieLens-1M（完整复现，101 epochs）

| 指标 | 论文报告值 | 本复现值 | 相对差距 |
|---|---|---|---|
| NDCG@10 | 0.1850 | **0.1791** | -3.2% |
| NDCG@50 | 0.2443 | **0.2392** | -2.1% |
| HR@10 | 0.3255 | **0.3123** | -4.1% |
| HR@50 | 0.5928 | **0.5828** | -1.7% |
| MRR | 0.1576 | **0.1542** | -2.2% |

复现值全面超越论文中 HSTU、SASRec、GRU4Rec 等基线，与 FuXi-α 持平，模型优越性结论与论文一致。

训练效率：单卡 RTX 4060 Laptop，6.3 s/epoch，101 epochs 共 **11 分 50 秒**。

### 实验 2：MovieLens-20M（有限算力下的部分复现，20 epochs）

> ⚠️ 受限于 8GB 显存，batch size 从论文的 128 降至 8，仅完成 20 epochs（论文为 101 epochs）。

| 指标 | 论文报告值 (101ep, bs=128) | 本复现值 (20ep, bs=8) | 差距 |
|---|---|---|---|
| NDCG@10 | ~0.40 | **0.1801** | -55% |
| HR@10 | ~0.65 | **0.3110** | -52% |
| HR@50 | ~0.80 | **0.5652** | -29% |
| MRR | ~0.30 | **0.1548** | -48% |

尽管绝对数值与论文差距较大（因训练轮次不足 + batch size 过小），但训练曲线形态完全正确（持续上升、无发散、无过拟合），HR@50 差距最小（-29%），验证了模型在大规模数据集上的正确性与收敛趋势。epoch 19 时 NDCG@10 仍以每 epoch +0.001 的速度上升，远未收敛。

训练效率：48 min/epoch，20 epochs 共 **~23 小时**（batch=8 导致单 epoch 步数从 ~2,000 增至 ~17,000）。

## 目录结构

```
├── make_figures.py                     # 图表生成脚本
└── figures/                            # 复现实验图表
    ├── fig1_training_curve.png        # NDCG@10 训练曲线（ML-1M）
    ├── fig2_speed_comparison.png      # 训练效率对比
    ├── fig3_baseline_comparison.png    # 与论文基线横向对比（ML-1M）
    └── fig4_radar.png                 # 5 指标复现率雷达图（ML-1M）
```

## 复现环境

- OS: Windows 11 + WSL2 (Ubuntu 20.04)
- Python 3.8.10, PyTorch 2.2.2+cu121
- fbgemm_gpu 0.6.0（注意：0.8.0 与 torch 2.2.2 ABI 不兼容）
- GPU: NVIDIA RTX 4060 Laptop (8GB)

## 复现步骤

```bash
# 1. 克隆原始仓库
git clone https://github.com/Yeedzhi/FuXi-gamma.git
cd FuXi-gamma

# 2. 安装依赖
pip3 install gin-config absl-py scikit-learn scipy matplotlib numpy hypothesis pandas iopath einops
pip3 install fbgemm_gpu==0.6.0

# 3. 预处理数据（ML-1M 与 ML-20M 均自动下载）
mkdir -p tmp/ && python3 preprocess_public_data.py

# 4a. 训练 ML-1M（batch=128, 101 epochs, ~12 分钟）
CUDA_VISIBLE_DEVICES=0 python3 main.py \
    --gin_config_file=configs/ml-1m/fuxi-gamma-b2.gin --master_port=12345

# 4b. 训练 ML-20M（batch=128 需 24GB+ 显存；8GB 卡需改 batch size）
#     8GB 显存配置：sed 's/local_batch_size = 128/local_batch_size = 8/' \
#         configs/ml-20m/fuxi-gamma-b2.gin > configs/ml-20m/fuxi-gamma-b2-b8.gin
CUDA_VISIBLE_DEVICES=0 python3 main.py \
    --gin_config_file=configs/ml-20m/fuxi-gamma-b2-b8.gin --master_port=12346

# 5. 查看曲线
tensorboard --logdir exps/ml-1m-l200/ --port 24001 --bind_all
tensorboard --logdir exps/ml-20m-l200/ --port 24002 --bind_all
```

## 关键工程经验

复现过程中遇到并解决的主要问题（详见课程报告 §3.2）：

1. **fbgemm_gpu 版本兼容性**：0.8.0 有 538 个 undefined symbol，必须降级到 0.6.0
2. **WSL 自动关机**：后台训练会被回收，需前台运行 + 日志持久化到 `~/FuXi-gamma-master/logs/`
3. **CUDA 脏状态**：异常终止后需 `wsl --shutdown` 重置 GPU 上下文
4. **PowerShell 引号冲突**：复杂命令需写成 `.sh` 脚本执行
5. **显存限制（ML-20M）**：8GB 显存下 batch=128 与 batch=32 均 OOM，需降至 batch=8；代价是单 epoch 耗时从 5 分钟增至 48 分钟（近 10 倍）

## 参考

- Yi, D., Guo, W., Cui, W., He, W., Guo, H., Liu, Y., Dong, Z., & Lu, Y. (2026). *FuXi-γ: Efficient Sequential Recommendation with Exponential-Power Temporal Encoder and Diagonal-Sparse Positional Mechanism*. KDD 2026. arXiv:2512.12740.
- 原始代码：https://github.com/Yeedzhi/FuXi-gamma
