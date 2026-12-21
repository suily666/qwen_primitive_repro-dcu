# Qwen3-VL primitive 策略（+ 商品名 / SKU 图）最小训练包（DCU / A100）

零次方 H1 取放的**原语策略**：Qwen3-VL-4B（冻结 + LoRA r64，语言模型与视觉塔）+ 0.2B flow 航点头，输出动词（MOVE /
GRASP / PLACE …）+ 底盘系 TCP 航点（arc 8+2）；latent CoT（16 个 latent）；3 帧历史头视角；腰只作输入。配方 = 已部署的
primitive 模型（run 5871 → anneal 5880），**新增**商品名 + SKU 正视图输入（与 flux3 CoT / LingBot 同一套规则）。

训练数据**不随包**：直接读 `flux3_cot_repro` 包里的数据切片；标签读 `zerith_repro_labels`。三个目录并排放即可：

```
<任意目录>/
├── flux3_cot_repro/          ← 已有：数据 data/zerith_flux15p_repro（600 条、15 fps、三路 640×360）
├── zerith_repro_labels/      ← 标签（原语 / CoT / 末端位姿 / 统计），见其 README
└── qwen_primitive_repro/     ← 本包
```

生成日期 2026-11-26；A800 单机 2 卡冒烟已跑通（§6）。

## TL;DR

```bash
cd qwen_primitive_repro
pip install -r requirements.txt                    # torch / torchvision 由平台提供
huggingface-cli download Qwen/Qwen3-VL-4B-Instruct --local-dir models/Qwen3-VL-4B-Instruct
bash -c '. scripts/_env.sh && python3 scripts/prepare_data.py --recompute && python3 scripts/check_data.py'
bash scripts/run_smoke.sh 8                        # 30 步冒烟（第 20 步验证一次）
```

---

## 0. 目录

```
qwen_primitive_repro/
├── README.md  requirements.txt
├── code/imagewam/                         3.3 MB  训练代码（imagewam 原仓库的 src 全量 + 训练入口）
│   ├── src/imagewam/                      ← 模型 / 数据 / 训练（160 个 .py）
│   │   └── datasets/lerobot/product_store.py   ← 新增：商品名 + SKU 图（§4.3）
│   ├── scripts/action_space/12_train_primitive_ddp.py   ← 训练入口（新增 --product-* 参数）
│   ├── scripts/ego2robot/{urdf_kin,chain_ik,chain_ik_rs,robot_reach}.py   ← 运动学（训练器构建执行器时导入）
│   ├── scripts/accelerate_configs/  scripts/ds_configs/   ← accelerate + DeepSpeed ZeRO-1（bf16 autocast）配置
│   └── configs/embodiments/zerith_h1_waistin_15fps.json   ← 本体配置（15 fps 版）
└── scripts/
    ├── _env.sh          ← 公共环境（路径 / PYTHONPATH / DCU 开关）+ 配方参数 recipe_args
    ├── prepare_data.py  ← 生成训练器要读的树（§4.1，CPU 约 6 秒）
    ├── check_data.py    ← 数据自检（CPU，秒级）
    ├── run_smoke.sh     ← 30 步冒烟
    └── run_train.sh     ← 正式训练（单机 / 多机，自动续训）
```

## 1. 能做 / 不在包里

**能做**：在 flux3 切片上跑通 primitive 训练（含 CoT 与 SKU）、测吞吐、短训看 loss / 验证指标、得到 `ckpt_*.pt`。

**不在包里**：数据（在 flux3 包）、Qwen3-VL 权重（公开下载）、已训好的 primitive 权重、部署服务端。注意部署：本包加了
SKU 输入，**服务端也要发同样的东西**（task 后接 `. product: <名>`，3 路当前视角之后、历史帧之前插一张 256×256 SKU 图，
无图时白图），现有 `serve_zerith_primitive.py` 还没有这一步。

## 2. 环境

Python 3.11–3.12。`pip install -r requirements.txt`（版本见文件；torch / torchvision 不在里面）。

| | A100 / A800 | 海光 DCU（BW151 / BW1000） |
|---|---|---|
| torch | CUDA 轮子（实测 2.11.0+cu128） | 厂商 dtk 轮子（同一训练器在 2.9.0+das dtk2604 上训过） |
| deepspeed | 0.18.5 | 厂商 das 轮子（0.18.2 可用，训练器自带 0.18.5 的 autocast 校验回移） |
| 视频解码 | torchcodec 0.11（可选，需 `FFMPEG_HOME`）或 PyAV | **只用 PyAV**（torchcodec 与 DTK torch ABI 不兼容，别装） |

启动方式：`accelerate launch`（`python -m accelerate.commands.launch`，单机 / 多机同一脚本），配置
`code/imagewam/scripts/accelerate_configs/accelerate_zero1_ds_autocast.yaml` = DeepSpeed ZeRO-1 + 引擎内 bf16 autocast。

`scripts/_env.sh` 默认打开的开关：

- `IW_VERB_VOCAB=v10`：**必须**。v10 标签不设它时 MOVE / HOLD 编号会悄悄对调，训出来成功率 0。
- `IW_SDPA_CONTIG=1`：DCU 的 flash attention 在 v 的序列步长与 q/k 不同时（Qwen3-VL 视觉塔从打包的 qkv 里切出 v）
  反向 dq 是错的；设 1 = 每次 SDPA 前把 q/k/v 变连续（仍走 flash）。A100 上无害，可设 0 省一点点。

## 3. 权重

| 用途 | 仓库 | 体积 |
|---|---|---|
| 主干（冻结 + LoRA） | [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | 8.3 GB |

放到 `models/Qwen3-VL-4B-Instruct`（或 `QWEN=/path`）。国内可 `HF_ENDPOINT=https://hf-mirror.com`。

## 4. 数据与标签

### 4.1 prepare_data.py：训练器要读的树

primitive 的本体就是末端位姿（`kinematics.mode = pose_state`），flux3 切片里只有关节角，所以先生成一棵 LeRobot v2.1 树
（默认 `work/zerith_iw_repro`）：

| 列 | 维度 | 来源 |
|---|---|---|
| `observation.state` | 14 | 每臂 [TCP xyz \| 旋转向量 \| g]，`zerith_repro_labels/ee` 里的 `observation.state_iw[:14]` |
| `observation.state_iw` | 17 | 上面 + 腰 3（导轨 m、body_pitch、body_yaw）；训练器的 state_column |
| `action` | 14 | `observation.state[t+1]`（航点头不用它） |
| 视频 / sku | — | **软链接**到 flux3 包，不复制 |

`--recompute` 会用 `zerith_repro_labels/tools/zerith_fk.py` 由 flux3 parquet 的 action 列重算一遍再比对（实测最大差 0）。

### 4.2 标签

- 原语：`zerith_repro_labels/primitive_labels_v10_arc8p2`（v10 动词、arc 8+2 航点、底盘系，已从源 30 fps 换算到 15 fps；
  换算规则见标签包 README §2）。600 条 / 1852 个原语：MOVE 1212、GRASP 395、PLACE 239、EFFECTOR 3、HOME 3。
- latent CoT：`zerith_repro_labels/latent_cot_v1/cot-zerith-v10.jsonl`（progress / target / dest / delta / 左右动词，八键）。
- 归一化：`dataset_stats.json` = 全量 10,472 条的统计（与 flux3 包同一做法）；只想用这 600 条自己的统计时
  `STATS_FILE=dataset_stats_subset.json`。
- 验证集：配方原样 `--val-mode holdout --val-holdout 0.01`，按 12 个任务分层，本切片上 = 13 条。

### 4.3 商品名 + SKU 图（新增）

与 flux3 8288 配方、LingBot `product.py` 同规则（`code/imagewam/src/imagewam/datasets/lerobot/product_store.py`）：

- 来源：数据树的 `meta/products.jsonl`（600 条：528 条有中文商品名，487 条有 SKU 正视图）。
- 训练：以 `--product-mask`（0.2）的概率**遮掉商品**（通用任务文案 + 白图）；无商品名的一律遮；否则任务文案变成
  `<任务>. product: <商品名>`，并以 `--product-img-drop`（0.1）的独立概率把图换成白图。验证 / 部署：不遮不丢。
- 位置：SKU 图（256×256，`--sku-size`）插在 **3 路当前视角之后、3 帧历史之前**：头视角仍是第 0 张、历史帧仍取图像
  列表末尾，原有逻辑不变；每个样本固定 7 张图。数据加载器每个 worker 打印一次，例如
  `[product] ep 564: 7 images (3 views + SKU shown + 3 recent), task '... . product: 三得利乌龙茶无糖500ml'`。
- 关掉：`--product-sidecar ""`（`_env.sh` 的 recipe_args 里删掉这几个参数）即回到原配方。

## 5. 跑起来

所有脚本 source `scripts/_env.sh`；可覆盖：`DATA`、`LABELS`、`MODELS` / `QWEN`、`WORK`、`IW_TREE`、`RUNS`、`FFMPEG_HOME`、
`PYTHON`，以及配方里的 `LR`、`LORA`、`STRIDE`、`WORKERS`、`PRODUCT_MASK`、`PRODUCT_IMG_DROP`、`VAL_HOLDOUT`、`STATS_FILE`。

```bash
# 自检（CPU）
bash -c '. scripts/_env.sh && python3 scripts/prepare_data.py --recompute && python3 scripts/check_data.py'
# 30 步冒烟：8 卡 batch 8；64 GB 卡可 BATCH=4，或 GRAD_CKPT=1
bash scripts/run_smoke.sh 8
# 正式训练：配方 = 4 节点 × 8 卡 × batch 8 = 全局 256，5 个 epoch
bash scripts/run_train.sh                                         # 单机 8 卡（全局 64）
NNODES=4 NODE_RANK=<0..3> MASTER_ADDR=<rank0 IP> bash scripts/run_train.sh   # 配方原样
BATCH=4 GA=2 bash scripts/run_train.sh                            # 64 GB 卡：每卡 4，梯度累积 2
EXTRA="--max-steps 2000" TAG=t2k bash scripts/run_train.sh
```

- 同一个 `TAG` 重跑自动从 `runs/<TAG>/ckpt_*.pt` 续训（DeepSpeed 不存优化器状态，续训后有一小段重新 warmup）。
- 配方的 5 个 epoch 是按全量 10,472 条定的；本切片训练样本 49,700 个（stride 1），全局 256 时约 194 步/epoch、5 个 epoch
  约 970 步。跑吞吐和短训够用，不代表收敛结论。

## 6. 实测（2026-11-26，A800，本包原样）

| 配置 | 结果 |
|---|---|
| 2 × A800 80 GB，batch 8，30 步 | rc=0；loss 8.09 → 7.13，CoT 4.96 → 4.42；第 20 步与最后各验证一次；**1.96 s/步**；峰值 68 GB |
| 1 × A800，batch 2，4 步 | SKU 检查：每样本 7 张图，商品名进任务文案，遮挡生效（日志见 §4.3） |
| 生产配方（参考） | 4 节点 × 8 × A100，全局 256：2.81 s/步（run 5871，全量数据） |

## 7. 已知坑

1. **`IW_VERB_VOCAB=v10` 必须设**（`_env.sh` 已设）。
2. **训练结束必写 `ckpt_final.pt`**（约 19 GB），冒烟也会写；`--save-every` 只管中间存档。
3. 训练器在**当前目录**写 `./runs/dataset_stats.json`：脚本 `cd code/imagewam`，`_env.sh` 已建好 `code/imagewam/runs`。
4. DCU：`IW_SDPA_CONTIG=1`（§2）；torchcodec 不装；DeepSpeed 0.18.2 的 autocast 断言由训练器自动放宽。
5. 64 GB 卡 batch 8 显存紧（A800 实测峰值 68 GB）：用 `BATCH=4 GA=2` 或 `GRAD_CKPT=1`。
6. **注意力实现**：带 latent CoT 时语言模型必须用 SDPA（`IW_ATTN=sdpa`，默认）——CoT 的 4D 掩码 flash-attention-2
   不认，训练器会直接拒绝；SDPA 在有掩码时走 memory-efficient 内核。另有 `--lm-attn iw_flex`（FlexAttention + block
   mask，同一掩码规则）可选，未在本包上测过速度。
7. 不要传 `--drop-idle`：空闲 / 底盘行驶帧已由标签的 `exclude_frames` 排除。

## 8. 与生产配方（5871）的差别

| 项 | 5871 | 本包 |
|---|---|---|
| 数据 | 全量 `zerith_pnp_iw`（10,472 条，30 fps，720p） | flux3 切片 600 条（15 fps，640×360） |
| 标签 | v10 arc8p2（30 fps） | 同一份标签换算到 15 fps（`zerith_repro_labels`） |
| 历史帧间隔 | 0.2 / 0.133 / 0.067 s | 同（15 fps 下 = 3 / 2 / 1 帧） |
| 商品名 + SKU 图 | 无 | **有**（§4.3） |
| 其余（LoRA 64、flow 头、CoT 16、c2r_light、holdout 1%、lr 1e-4、bf16 ZeRO-1） | — | 同 |
