# StrataMOT 论文实验执行手册（可跨 GPU 服务器直接复现）

> 本手册给出 **P0（短周期门控）→ P1（结构精简与机制消融）→ P2（三库满轮主表与统一口径 LOO 消融）** 的完整实验清单、配置文件、精确运行命令与决策标准。  
> 所有路径均为仓库相对路径（`./datasets/`、`./pretrains/`、`./outputs/`），把本仓库拷贝/克隆到任意多卡 GPU 机器后均可直接执行。

---

## 0. 新 GPU 机器启动前准备（必查 4 项）

### 0.1 环境变量红线（每次运行前必设）
```bash
unset PYTORCH_CUDA_ALLOC_CONF        # 严禁 expandable_segments:True（8卡 NCCL 死锁风险）
export MKL_THREADING_LAYER=GNU
export OMP_NUM_THREADS=1
export ACCELERATE_MIXED_PRECISION=no
export NVIDIA_TF32_OVERRIDE=0
export PYTHONPATH=.
```
> 建议所有长训练都在具名 `tmux` 中运行，并用 `tee` 记录日志到 `./outputs/stratamot/<exp>/train.log`。

### 0.2 编译 Deformable Attention 算子与自检
```bash
cd models/ops && sh make.sh && cd ../..
python tools/lint_repo_invariants.py
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. pytest -q tests/stratamot/
```

### 0.3 数据集与纯检测预训练权重（软链或放置到 `./datasets/` 和 `./pretrains/`）

| 路径 | 要求与校验 |
|---|---|
| `./datasets/DanceTrack/` | 官方 `train (40) / val (25) / test (35)` |
| `./datasets/BFT/` | 官方 `train (45) / val (25) / test (36)` |
| `./datasets/SportsMOT/` | 官方 `train (45) / val (45) / test (150)` |
| `./pretrains/r50_deformable_detr_coco_bft.pth` | 官方纯检测 DETR 预训练权重（MOTIP Model Zoo v0.1） |
| `./pretrains/r50_deformable_detr_coco_dancetrack.pth` | **务必确认是真纯检测权重（~487.7 MB，`sha16=e64bbc47e889f33b`）**，切勿混入旧版 163.5 MB 跟踪权重 |
| `./pretrains/r50_deformable_detr_coco_sportsmot.pth` | 官方纯检测 DETR 预训练权重（MOTIP Model Zoo v0.1） |

### 0.4 不同卡数如何保持严格等价的全局 `Batch Size = 8`

| 可用 GPU 数 | `--num_processes` | 启动命令追加覆盖 |
|---:|---:|---|
| 8 卡（推荐） | `8` | 无需修改（默认 `BATCH_SIZE=1, ACCUMULATE_STEPS=1`） |
| 4 卡 | `4` | 在对应实验 YAML 临时加 `ACCUMULATE_STEPS: 2`（保持全局有效 BS = 8） |
| 2 卡 | `2` | `ACCUMULATE_STEPS: 4` |

---

## 1. 已有实测基线锚点（可直接对照，无需重复跑）

| 组别 | 数据集 / Split | 协议 | HOTA ↑ | DetA ↑ | AssA ↑ | IDF1 ↑ | IDSW ↓ | 备注 |
|---|---|---|---:|---:|---:|---:|---:|---|
| 官方 MOTIP（满轮本地参考） | BFT Val (25) | 官方协议 | `60.815` | `59.487` | `62.536` | `72.554` | `486` | `22ep` |
| 官方 MOTIP（满轮本地参考） | DanceTrack Val (25) | 官方协议 | `64.164` | `75.440` | `54.831` | `68.832` | `2827` | `10ep` |
| 官方 MOTIP（满轮本地参考） | SportsMOT Val (45) | 官方协议 | `76.513` | `85.505` | `68.508` | `82.086` | `1065` | `13ep` |
| **StrataMOT `E1` (`3ep`, Stage A)** | BFT Val (25) | 新协议 Hungarian + P0 | **`62.991`** | `59.993` | **`66.485`** | **`76.151`** | **`115`** | 已超官方满轮 `+2.176` |
| StrataMOT `E1` (`3ep`, no-L3) | BFT Val (25) | 新协议 Hungarian no-L3 | `62.431` | `59.996` | `65.320` | `74.573` | `123` | P0 净增 `+0.560` |
| StrataMOT `E1` (`3ep`, ObjMax+P0) | BFT Val (25) | 新协议 Object-Max + P0 | `62.899` | `59.969` | `66.312` | `75.840` | `116` | Hungarian 胜 `+0.092` |

> 若将已有 `E1` 的 `epoch_1_checkpoint.pth` 与 `epoch_2_checkpoint.pth` 一同拷到新机器，**P0-1** 可立即补完、**P0-3 (`E8`)** 可直接从 `epoch_1_checkpoint.pth` 仅补训 1 轮（省 2/3 时间）！

---

## 2. P0 实验清单（最高优先级：建基线 · 验闭环 · 验 DanceTrack 跨库）

| 编号 | 实验名 | 配置文件 | 训练轮数 | 预计 8×4090 耗时 | 核心验证问题 |
|---|---|---|---:|---:|---|
| **P0-1** | `BFT Object-Max no-L3` | `configs/stratamot/bft_object_max.yaml` | 仅评测 | `~2 min` | 闭合 `E1 ep2` 同权重 `Hungarian/ObjMax × P0/no-L3` 2×2 表 |
| **P0-2** | `BFT E0 (官方 MOTIP 3ep)` | `configs/stratamot/experiments/p0_bft_e0_official_motip_3ep.yaml` | 3ep | `~1.8 h` | 建立严格同 3ep 预算的官方基线锚点 |
| **P0-3** | `BFT E8 (严格 2+1 Hybrid)` | `configs/stratamot/experiments/p0_bft_e8_hybrid_2plus1.yaml` | 续训 1ep（或从头 3ep） | `~0.8 h` (续训) / `~2.2 h` | 零混杂验证 Stage B 闭环微调 + 自保护写回门的净收益 |
| **P0-4** | `DanceTrack E1 (3ep)` | `configs/stratamot/experiments/p0_dt_e1_3ep.yaml` | 3ep | `~4.0 h` | 验证跨库泛化（对比旧 G1B 8ep `62.967` 与官方 MOTIP `64.164`）并监控 `DetA` |
| **P0-5** | `DanceTrack 梯度贡献探针` | `tools/stratamot/grad_probe.py` | 8 batches | `~3 min` | 实测同批 `||∇L_det||`、`||∇0.2L_QSC||`、`||∇0.2L_ReID||` 与梯度余弦，决定是否调权 |
| *(可选)* | `DanceTrack E0 (官方 MOTIP 3ep)` | `configs/stratamot/experiments/p0_dt_e0_official_motip_3ep.yaml` | 3ep | `~3.5 h` | 同 3ep 预算 DanceTrack 官方基线对照 |

### P0 精确执行命令

#### P0-1：补跑 `BFT Object-Max no-L3`（仅评测，用已有 `E1 epoch_2_checkpoint.pth`）
```bash
python tools/stratamot/eval.py \
  --config-path configs/stratamot/bft_object_max.yaml \
  --checkpoint /path/to/e1/epoch_2_checkpoint.pth \
  --output-dir ./outputs/stratamot/p0_bft_e1_objmax_noL3 \
  --split val --gpus 0,1,2,3,4,5,6,7 --no-dormant
```

#### P0-2：`BFT E0`（未修改官方 `train.py`，3ep）
```bash
accelerate launch --multi_gpu --num_processes 8 --num_machines 1 \
  --mixed_precision no --dynamo_backend no --main_process_port 29701 \
  train.py --config-path configs/stratamot/experiments/p0_bft_e0_official_motip_3ep.yaml
```
> 评测 `E0` 末轮 Val：
> ```bash
> accelerate launch --multi_gpu --num_processes 8 --num_machines 1 --mixed_precision no \
>   submit_and_evaluate.py \
>   --config-path configs/stratamot/experiments/p0_bft_e0_official_motip_3ep.yaml \
>   --inference-model ./outputs/stratamot/p0_bft_e0_official_motip_3ep/checkpoint_2.pth \
>   --inference-split val --inference-mode evaluate --inference-group val_ep2
> ```

#### P0-3：严格公平 `BFT E8 (2+1 Hybrid)`
- **方式 A（推荐，最公平且最快 — 从共享的 `E1/epoch_1_checkpoint.pth` 保留优化器/调度器/LR=`1e-4`/RNG 仅续训第 3 轮 Stage B）**：
```bash
accelerate launch --multi_gpu --num_processes 8 --num_machines 1 \
  --mixed_precision no --dynamo_backend no --main_process_port 29702 \
  tools/stratamot/train.py \
  --config-path configs/stratamot/experiments/p0_bft_e8_hybrid_2plus1.yaml \
  --resume /path/to/e1/epoch_1_checkpoint.pth \
  --allow-stage-switch
```
- **方式 B（若新机器没有拷贝 `E1` 权重，先跑 `E1` 再跑方式 A，或直接从头跑 3ep `E8`）**：
```bash
# 从头跑 E1 (3+0)
accelerate launch --multi_gpu --num_processes 8 --num_machines 1 \
  --mixed_precision no --dynamo_backend no --main_process_port 29702 \
  tools/stratamot/train.py --config-path configs/stratamot/experiments/p0_bft_e1_stageA_3ep.yaml
```
- **评测 `E8` 末轮 `ep2`（同时测 P0 与 no-L3）**：
```bash
python tools/stratamot/eval.py \
  --config-path configs/stratamot/experiments/p0_bft_e8_hybrid_2plus1.yaml \
  --checkpoint ./outputs/stratamot/p0_bft_e8_hybrid_2plus1/epoch_2_checkpoint.pth \
  --output-dir ./outputs/stratamot/p0_bft_e8_hybrid_2plus1/val_ep2_p0 \
  --split val --gpus 0,1,2,3,4,5,6,7 --dormant

python tools/stratamot/eval.py \
  --config-path configs/stratamot/experiments/p0_bft_e8_hybrid_2plus1.yaml \
  --checkpoint ./outputs/stratamot/p0_bft_e8_hybrid_2plus1/epoch_2_checkpoint.pth \
  --output-dir ./outputs/stratamot/p0_bft_e8_hybrid_2plus1/val_ep2_noL3 \
  --split val --gpus 0,1,2,3,4,5,6,7 --no-dormant
```

#### P0-4：`DanceTrack E1`（统一 3ep）+ P0-5：梯度贡献探针
```bash
accelerate launch --multi_gpu --num_processes 8 --num_machines 1 \
  --mixed_precision no --dynamo_backend no --main_process_port 29703 \
  tools/stratamot/train.py --config-path configs/stratamot/experiments/p0_dt_e1_3ep.yaml

# 评测 ep2 Val（P0 & no-L3）
python tools/stratamot/eval.py \
  --config-path configs/stratamot/experiments/p0_dt_e1_3ep.yaml \
  --checkpoint ./outputs/stratamot/p0_dt_e1_3ep/epoch_2_checkpoint.pth \
  --output-dir ./outputs/stratamot/p0_dt_e1_3ep/val_ep2_p0 \
  --split val --gpus 0,1,2,3,4,5,6,7 --dormant

python tools/stratamot/eval.py \
  --config-path configs/stratamot/experiments/p0_dt_e1_3ep.yaml \
  --checkpoint ./outputs/stratamot/p0_dt_e1_3ep/epoch_2_checkpoint.pth \
  --output-dir ./outputs/stratamot/p0_dt_e1_3ep/val_ep2_noL3 \
  --split val --gpus 0,1,2,3,4,5,6,7 --no-dormant

# P0-5：同批梯度范数与余弦相似度探针（不改权重，实证是否压制 DETR）
python tools/stratamot/grad_probe.py \
  --config-path configs/stratamot/experiments/p0_dt_e1_3ep.yaml \
  --checkpoint ./outputs/stratamot/p0_dt_e1_3ep/epoch_2_checkpoint.pth \
  --num-batches 8 --device cuda:0 \
  --output-json ./outputs/stratamot/p0_dt_e1_3ep/grad_probe_ep2.json
```

### P0 决策门（通过后再进 P1/P2）
1. **`E1` vs `E0` (BFT 3ep)**：验证同 3ep 预算下 StrataMOT 显著优于官方 MOTIP。
2. **`E8 (2+1)` vs `E1 (3+0)`**：验证 Stage B 闭环微调在同轮数/同学习率下对 HOTA/AssA/IDSW 带来正增益（决定创新三的权重）。
3. **`DT-E1 (3ep)` + `grad_probe`**：若 `DetA` 明显低于官方 MOTIP（`75.44`）且 `||∇0.2L_QSC|| / ||∇L_det||` 或 `||∇0.2L_ReID|| / ||∇L_det||` 严重失衡且 `cos < 0`，则单变量验证降低 `QSC/ReID` 权重；若 `DetA` 稳健则保持原权重不变。

---

## 3. P1 实验清单（结构瘦身 + 核心机制消融，全部 3ep）

目的：**验证每一项新增参数与扰动机制的独立净收益，剪掉无增益模块，冻结最小充分架构。**

### 3.1 结构精简与自保护写回门（5–6 组，每组仅改 1 个布尔开关）

| 编号 | 变体 | 配置文件 | 对比基准 | 目的 |
|---|---|---|---|---|
| **P1-1a** | `-Pair-History Cross-Attn` (BFT) | `configs/stratamot/experiments/p1_bft_no_pair_hist.yaml` | `E1` | 验证检测条件化历史重读参数价值 |
| **P1-1b** | `-Pair-History Cross-Attn` (DT) | `configs/stratamot/experiments/p1_dt_no_pair_hist.yaml` | `DT-E1` | 验证跨库价值 |
| **P1-2a** | `-Node Self-Attn` (BFT) | `configs/stratamot/experiments/p1_bft_no_node_self_attn.yaml` | `E1` | 验证同帧 Det-Det/Track-Track 自注意价值 |
| **P1-2b** | `-Node Self-Attn` (DT) | `configs/stratamot/experiments/p1_dt_no_node_self_attn.yaml` | `DT-E1` | 验证拥挤场景竞争消歧价值 |
| **P1-3a** | `-Clean Residual Write Gate` (BFT 2+1) | `configs/stratamot/experiments/p1_bft_no_clean_gate.yaml` | `E8` | 验证有梯度自保护写回门 |
| **P1-3b** | `-Clean Residual Write Gate` (DT 2+1) | `configs/stratamot/experiments/p1_dt_no_clean_gate.yaml` | `DT 2+1` | 验证拥挤错换防护 |

> **精简准则**：若某新增模块在 BFT 和 DanceTrack 两库均无明确正增益（如 ΔHOTA ≤ 0 且无 AssA/IDSW 改善），**果断从最终冻结配置中关闭**，以更小参数量进入 P2 满轮训练！

### 3.2 四臂受控轨迹扰动对照（分离遮挡、随机交换与物理重叠交换）

四臂严格保持 `birth_drop=0.15`、`obs_dropout=0.10`、历史构造与监督过滤完全一致，仅变化 `(occ, rand_sw, ov_sw)`：

| 臂 | 遮挡 `occ` | 随机交换 `rand_sw` | 重叠交换 `ov_sw` | DanceTrack 配置 | BFT 配置 |
|---|---:|---:|---:|---|---|
| **A** | `0.0` | `0.0` | `0.0` | `p1_dt_pert_A_none.yaml` | `p1_bft_pert_A_none.yaml` |
| **B** | `0.5` | `0.0` | `0.0` | `p1_dt_pert_B_occ.yaml` | `p1_bft_pert_B_occ.yaml` |
| **C** | `0.5` | `0.5` | `0.0` | `p1_dt_pert_C_occ_randsw.yaml` | `p1_bft_pert_C_occ_randsw.yaml` |
| **D** | `0.5` | `0.0` | `0.25` | `p1_dt_pert_D_occ_ovsw.yaml` *(即 `DT-E1`)* | `p1_bft_pert_D_occ_ovsw.yaml` *(即 `E1`)* |

> **省算力提示**：Arm D 与 `DT-E1` / `E1` 完全一致，**直接复用，无需重复跑**！因此每库只需多跑 A/B/C 共 3 组。

### P1 通用运行命令模板
```bash
CFG=configs/stratamot/experiments/<exp_name>.yaml
OUT=./outputs/stratamot/<exp_name>

accelerate launch --multi_gpu --num_processes 8 --num_machines 1 \
  --mixed_precision no --dynamo_backend no --main_process_port 29710 \
  tools/stratamot/train.py --config-path "$CFG"

python tools/stratamot/eval.py \
  --config-path "$CFG" --checkpoint "$OUT/epoch_2_checkpoint.pth" \
  --output-dir "$OUT/val_ep2_p0" --split val --gpus 0,1,2,3,4,5,6,7 --dormant
```

---

## 4. P2 实验清单（结构冻结后：三库满轮主表 + 统一口径论文消融）

> **铁律**：完成 P0 + P1 后，先将唯一最小充分架构写回 `configs/stratamot/{bft,dancetrack,sportsmot}.yaml` 并冻结；**全部 P2 主表与消融表必须共享同一冻结版本，绝不跨变体拼表；每个数据集仅在 Val 锁定固定末轮后评测 Test 一次。**

### 4.1 Table 1（三库满轮主表）+ Table 5（同权重复用分析，零额外训练）

| 数据集 | 配置文件 | 满轮调度 | 固定末轮 | 预计 8×4090 耗时 | Test 评测方式 |
|---|---|---|---:|---:|---|
| **BFT** | `configs/stratamot/bft.yaml` | `22ep [16,20]` (`18+4 Hybrid`) | `ep21` | `~15 h` | 本地官方 `TrackEval` (`--split test`) |
| **DanceTrack** | `configs/stratamot/dancetrack.yaml` | `10ep [6,9]` (`8+2 Hybrid`) | `ep9` | `~12–14 h` | `--split test --skip-trackeval --zip-name StrataMOT_DT_test.zip` 提交官方服务器 |
| **SportsMOT** | `configs/stratamot/sportsmot.yaml` | `13ep [8,12]` (`11+2 Hybrid`) | `ep12` | `~14–16 h` | `--split test --skip-trackeval --zip-name StrataMOT_SM_test.zip` 提交官方服务器 |

```bash
# 例：DanceTrack 满轮训练 + Val 冻结复核 + Test 提交打包
accelerate launch --multi_gpu --num_processes 8 --num_machines 1 \
  --mixed_precision no --dynamo_backend no --main_process_port 29720 \
  tools/stratamot/train.py --config-path configs/stratamot/dancetrack.yaml

# 1) 同权重 Val 评测：P0 vs no-L3 vs Object-Max（零重训直接出表）
python tools/stratamot/eval.py --config-path configs/stratamot/dancetrack.yaml \
  --checkpoint ./outputs/stratamot/dancetrack_hybrid_10ep/epoch_9_checkpoint.pth \
  --output-dir ./outputs/stratamot/dancetrack_hybrid_10ep/val_ep9_p0 \
  --split val --gpus 0,1,2,3,4,5,6,7 --dormant

python tools/stratamot/eval.py --config-path configs/stratamot/dancetrack.yaml \
  --checkpoint ./outputs/stratamot/dancetrack_hybrid_10ep/epoch_9_checkpoint.pth \
  --output-dir ./outputs/stratamot/dancetrack_hybrid_10ep/val_ep9_noL3 \
  --split val --gpus 0,1,2,3,4,5,6,7 --no-dormant

python tools/stratamot/eval.py --config-path configs/stratamot/dancetrack_object_max.yaml \
  --checkpoint ./outputs/stratamot/dancetrack_hybrid_10ep/epoch_9_checkpoint.pth \
  --output-dir ./outputs/stratamot/dancetrack_hybrid_10ep/val_ep9_objmax_p0 \
  --split val --gpus 0,1,2,3,4,5,6,7 --dormant

# 2) Val 冻结确认后，生成 Test 提交压缩包（仅此一次）
python tools/stratamot/eval.py --config-path configs/stratamot/dancetrack.yaml \
  --checkpoint ./outputs/stratamot/dancetrack_hybrid_10ep/epoch_9_checkpoint.pth \
  --output-dir ./outputs/stratamot/dancetrack_hybrid_10ep/test_ep9_p0 \
  --split test --gpus 0,1,2,3,4,5,6,7 --dormant --skip-trackeval \
  --zip-name StrataMOT_DanceTrack_test.zip
```

### 4.2 Table 2 / 3 / 4（冻结架构上的统一口径核心 LOO 消融）

在最终冻结版本上，以统一预算（推荐 BFT 完整消融 + DanceTrack 关键 3 项验证跨库一致性）逐项关闭单一开关：

| 消融项 | 单变量开关覆写 | 对应论文表格 |
|---|---|---|
| `w/o L1 Recurrent Memory` | `RIDE_RECURSIVE_QUERY: false` | Table 2 |
| `w/o L2 Temporal Reader` | `RIDE_USE_HISTORY: false` | Table 2 |
| `w/o L3 Dormant Recovery` | 同权重 `--no-dormant`（**零重训**） | Table 2 & 5 |
| `w/o Clean Anchor` | `RIDE_MEMORY_CLEAN_ANCHOR: false` | Table 3 |
| `w/o Geom Keys Only` | `RIDE_MEMORY_GEOM_KEYS_ONLY: false` | Table 3 |
| `w/o Grace Anchor Refresh` | `RIDE_ANCHOR_GRACE_FRAMES: 0.0, RIDE_ANCHOR_HALFLIFE: 0.0` | Table 3 (DT) |
| `w/o Adaptive Motion` | `RIDE_USE_MOTION: false`（及对照 `RIDE_MOTION_DAMPING: none`） | Table 2 |
| `w/o Competition Head` | `RIDE_URAD_COMP_HEAD: false` | Table 2 |
| `w/o Hungarian (Object-Max)` | 同权重 `*_object_max.yaml`（**零重训**） | Table 2 |
| `w/o Stage B Closed-Loop` | `RIDE_TRAIN_MODE: parallel`（全周期纯并行） | Table 2 & 4 |
| `w/o Orth-QSC` | `RIDE_QUERY_SUPCON_WEIGHT: 0.0` | Table 4 |
| `Online Appearance Fusion` | `RIDE_USE_PAIR_REID: true`（证明外观必须与在线关联物理隔离） | Table 3 |

---

## 5. 论文实验结果记录纪律

1. **外部方法 Table 1 严禁混比**：明确分块为 *(a) Tracking-by-Detection (YOLOX / Ext. ReID)*、*(b) End-to-End w/ Extra Data (CrowdHuman)*、*(c) End-to-End w/o Extra Data (Fair Comparison)*；所有引用的外部论文具体数字写作前必须逐一核对原始 Camera-Ready PDF 表格。
2. **完整指标汇报**：主表必须同时报告官方 `TrackEval` 的 `HOTA / DetA / AssA / MOTA / IDF1`，机制与消融表补充 `IDSW / AssRe / AssPr / Reactivations / Tracker Params / FPS`。
3. **透明披露**：所有历史预实验（旧 4.92M G1B 诊断与 BFT 3ep 探索期 Test 查看）须在论文或补充材料如实界定，绝不与最终冻结版本混表。
