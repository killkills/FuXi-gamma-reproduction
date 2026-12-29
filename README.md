# FuXi-γ Reproduction

复现论文：**FuXi-γ: Efficient Sequential Recommendation with Exponential-Power Temporal Encoder and Diagonal-Sparse Positional Mechanism** (KDD 2026, arXiv:2512.12740)

原始代码仓库：https://github.com/Yeedzhi/FuXi-gamma

---

## 复现结果（MovieLens-1M, 101 epochs）

| 指标 | 论文报告值 | 本复现值 | 相对差距 |
|---|---|---|---|
| NDCG@10 | 0.1850 | **0.1791** | -3.2% |
| NDCG@50 | 0.2443 | **0.2392** | -2.1% |
| HR@10 | 0.3255 | **0.3123** | -4.1% |
| HR@50 | 0.5928 | **0.5828** | -1.7% |
| MRR | 0.1576 | **0.1542** | -2.2% |

复现值全面超越论文中 HSTU、SASRec、GRU4Rec 等基线，与 FuXi-α 持平，模型优越性结论与论文一致。

训练效率：单卡 RTX 4060 Laptop，6.3 s/epoch，101 epochs 共 11 分 50 秒。

## 目录结构

```
├── 课程报告_FuXi-gamma复现.md          # 中文课程报告（含图表）
├── REPRODUCTION_REPORT.md              # 英文技术报告
├── make_figures.py                     # 图表生成脚本（基于真实训练日志）
└── figures/                            # 复现实验图表
    ├── fig1_training_curve.png        # NDCG@10 训练曲线
    ├── fig2_speed_comparison.png      # 训练效率对比
    ├── fig3_baseline_comparison.png    # 与论文基线横向对比
    └── fig4_radar.png                 # 5 指标复现率雷达图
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

# 3. 预处理数据
mkdir -p tmp/ && python3 preprocess_public_data.py

# 4. 训练
CUDA_VISIBLE_DEVICES=0 python3 main.py \
    --gin_config_file=configs/ml-1m/fuxi-gamma-b2.gin --master_port=12345

# 5. 查看曲线
tensorboard --logdir exps/ml-1m-l200/ --port 24001 --bind_all
```

## 关键工程经验

复现过程中遇到并解决的主要问题（详见课程报告 §3.2）：

1. **fbgemm_gpu 版本兼容性**：0.8.0 有 538 个 undefined symbol，必须降级到 0.6.0
2. **WSL 自动关机**：后台训练会被回收，需前台运行 + 日志持久化到 `~/FuXi-gamma-master/logs/`
3. **CUDA 脏状态**：异常终止后需 `wsl --shutdown` 重置 GPU 上下文
4. **PowerShell 引号冲突**：复杂命令需写成 `.sh` 脚本执行

## 参考

- Yi, D., Guo, W., Cui, W., He, W., Guo, H., Liu, Y., Dong, Z., & Lu, Y. (2026). *FuXi-γ: Efficient Sequential Recommendation with Exponential-Power Temporal Encoder and Diagonal-Sparse Positional Mechanism*. KDD 2026. arXiv:2512.12740.
- 原始代码：https://github.com/Yeedzhi/FuXi-gamma
