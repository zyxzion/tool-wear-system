# CNC 车间刀具寿命预测与管理系统

毕业设计配套程序：FastAPI 后端 + Vue3/ECharts 前端 + CLIP / ResNet18 / VLM 三层自动降级识别管道 + 机理定额寿命核算。

## 工程架构与实测指标速览

| 维度 | 实测指标 / 工程能力 | 口径与说明 |
|---|---|---|
| 10 折留一刀 CV（E3 双种子集成） | 折均 **`0.7562`** / 合并 **`0.7637`** | 较早期单模型 `0.7168` 提升 +3.94pp（未达开题 90% 目标，正文已如实说明） |
| 未见刀具 T10 泛化 | **`48/56 = 85.71%`** | 早期单模型为 `44/56 = 78.6%` |
| 选择性自动判定（`τ=0.95`） | 精度 **`96.77%`**（30/31，覆盖 55.4%） | 低置信样本自动转第 3 层 VLM 或人工复核 |
| 真实 TCP/HTTP + MySQL 8.0.28 | 推理 P95 **`66.69ms`** / 看板 P95 **`13.74ms`** / 纯识别 **`36.14 RPS`** / 混合 **`117.32 RPS`** | `tests/real_http_result.json`（c=5，0 错误） |
| 进程内 ASGI + SQLite WAL | 纯识别 **`38.79 RPS`**（c=10） / 混合 **`146.07 RPS`**（c=5） | `tests/concurrency_result.json`（独立口径，0 错误） |
| 可观测性与弹性重试 | `trace_id` + 逐层 `timings_ms` + `GET /api/pipeline-metrics`（需鉴权） | 最近 200 次滚动窗口路由/降级/复核/P50/P95；VLM 对 `{429,500,502,503,504}` 与网络超时有界退避重试 |
| 容器化与离线 CI | `Dockerfile`（CPU PyTorch + 非 root `appuser`）+ `docker-compose.yml` + GitHub Actions | `pytest -v tests/test_pipeline_harness.py`（零 GPU/外网） |

### Docker 一键启动

```bash
# 1. MySQL 8.0 + FastAPI 完整编排（建议先配置 .env 覆盖默认口令与 SECRET_KEY）
docker compose up --build

# 2. 零数据库容器 SQLite 快速体验
docker build -t tool-wear-system . && docker run --rm -p 8000:8000 tool-wear-system
```

### 离线 Harness 回归测试

```bash
pytest -v tests/test_pipeline_harness.py   # 6 路由 / trace_id / VLM 503 重试 / 指标接口鉴权
python tests/test_phase2_pipeline.py       # 含本地 CLIP 与 T10 显微图的完整 Phase 2 回归
```

- **在线交互演示（GitHub Pages 纯前端模拟数据）**：https://zyxzion.github.io/tool-wear-system/
  > 说明：Pages 站点为纯静态前端演示（内置模拟数据与 6 个一键三层路由场景）；完整 FastAPI + MySQL/SQLite + 本地 CLIP + E3 ResNet18 双种子集成 + 云端 VLM 推理请在本地按下方「快速启动」运行。

## 快速启动

```bash
pip install -r requirements.txt          # torch 建议走 CPU 源：pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
cd backend
python seed.py                            # 初始化数据库并写入演示数据
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

浏览器访问 http://127.0.0.1:8000 。演示账户由 `backend/seed.py` 初始化，口令可通过
`SEED_ADMIN_PASSWORD` / `SEED_OPERATOR_PASSWORD` 覆盖。**交付文档不再明文列出任何凭据，
首次部署必须修改默认口令。**

## 安全配置（凭据不入库）

仓库内不含真实口令。复制 `backend/deploy.local.bat.example` 为
`backend/deploy.local.bat`（已被 `.gitignore` 排除），填写数据库连接串、`SECRET_KEY`
与演示账户口令；也可直接设置同名环境变量。`启动系统.bat` 会自动读取该本地配置，
未配置时回退默认 SQLite 库并给出提示。

## 数据库（MySQL 已配置）

本机 MySQL 8.0.28 免安装版位于 `C:\Users\z1887\mysql-8.0.28`，数据库 `tool_wear` 已建好。
连接串格式为 `mysql+pymysql://<应用账户>:<口令>@127.0.0.1:3306/tool_wear`，真实值只放在
本地 `deploy.local.bat` 或环境变量中，不要写回 README、启动脚本或代码。

- 一键启动：双击项目根目录 `启动系统.bat`（先起 MySQL，再起后端，自动读取本地配置）
- 如需注册为 Windows 自启服务：以管理员身份运行 `C:\Users\z1887\mysql-8.0.28\bin\mysqld.exe --install MySQL80 --defaults-file=C:\Users\z1887\mysql-8.0.28\my.ini`，然后 `net start MySQL80`

默认（不设置 DATABASE_URL）回退到 SQLite：`data/tool_wear.db`，零安装可用。

数据库共七张表：users、roles、tools、machining_records、wear_images、predictions、alerts。
旧库若缺 roles 与 wear_images，用 `python scripts/migrate_add_tables.py` 补表并回填已有数据（幂等，MySQL 下先设 DATABASE_URL）。

## 测试与交付文档

```bash
python scripts/migrate_add_tables.py      # 补齐角色表与磨损图片表
python tests/measure_api_perf.py          # 14 条功能回归 + 串行接口耗时 -> tests/performance_result.json
python tests/measure_concurrency.py       # 1/5/10/20 并发压测 -> tests/concurrency_result.json
python scripts/patrol_alerts.py --dry-run # 离线定时巡检（额度 + 人工 VB 双通道），可交计划任务调用
python scripts/verify_fixes.py            # 离线验证 PUT 局部更新 / 预警判据 / 额定寿命默认值
python tests/compatibility_check.py       # 真实浏览器兼容性用例与截图 -> tests/compatibility_result.json
python tests/measure_real_http.py         # 真实 HTTP 栈 + MySQL 下的耗时与并发 -> tests/real_http_result.json
python scripts/evaluate_alerts.py         # 预警吻合率/提前量/误报率/漏报率 -> weights/alert_evaluation.json
python scripts/generate_deliverables.py   # 生成独立测试报告、系统操作手册（基线版）
python scripts/update_thesis_v2.py        # 由定稿版生成答辩版论文（基线版）
python scripts/make_figures.py            # 生成论文版插图（图内含编号）-> assets/figures/
FIG_NO_TITLE=1 python scripts/make_figures.py  # 生成报告/手册版插图（无编号）-> assets/figures_notitle/
python scripts/insert_figures.py          # 【定稿必跑】插图 + 回填并发实测结论
```

> **文档流水线顺序不可颠倒**：`generate_deliverables.py` / `update_thesis_v2.py`
> 产出的是不含插图、性能章节仍按串行测量表述的**基线版**；
> 必须再跑 `make_figures.py`（两次）与 `insert_figures.py` 才是交付版。
> 单独重跑前两个脚本会把三份文档还原成基线状态。
> `insert_figures.py` 自带 `.bak_figures` 备份与防重入检查，重复执行不会重复插图。
> 文档生成与绘图依赖 `python-docx`、`matplotlib`，并发压测依赖 `httpx`，均已列入 requirements.txt。

项目已用 Git 管理。`data/`、`uploads/` 由 .gitignore 排除；**部署权重
`model/weights/resnet18_wear.pt` 与 `model/weights/resnet18_wear_s2.pt`（E3 双种子集成）例外放行并随仓库提交**，保证克隆后
`cnn_infer.py` 能加载真实 ResNet18 集成权重，不会静默降级为启发式通道；其余
`*.pt` / `*.pth` / `*.onnx` 仍排除，实验指标 JSON、图表素材、测试脚本与源码均入库。

## 磨损识别模型训练

训练数据采用 Nonastreda 公开刀具磨损图像数据集（Truchan & Ahmadi, Data in Brief 2025，CC BY 4.0，Mendeley Data DOI: 10.17632/m892d2wtzh.1），共 512 张刀具显微图、10 把刀，标注为 sharp / used / dulled 三类，分别对应轻微、中等、严重。

获取与整理：

```bash
# 1. 从 Hugging Face 镜像拉取 tool/ 显微图与 metadata.csv 到 data/nonastreda_raw/
#    （国内网络建议设 HF_ENDPOINT=https://hf-mirror.com）
# 2. 按刀具编号重组为训练目录
python scripts/prepare_nonastreda.py
```

整理后目录为 `data/wear_images/<刀具编号>/<轻微|中等|严重>/*.jpg`，评估采用留一刀交叉验证（10 折）：

```bash
python model/train.py --data data/wear_images --epochs 8
```

产出：`model/weights/resnet18_wear.pt`（系统自动加载）、`model/weights/model_config.json`（训练时的输入尺寸与 ROI 约定，推理端照此执行）、`model/weights/cv_metrics.json`（ResNet18 / 轻量 CNN / SVM+HOG 三模型对照的平均准确率、macro 精确率/召回率/F1 与混淆矩阵）。
无真实数据时可先冒烟：`python model/synth_data.py && python model/train.py --data data/wear_synth --epochs 3 --no-svm`

### 预处理缓存（可选，训练提速用）

原图是 3100×1000 的显微照片，每张解码加 ROI 定位要几十毫秒，一轮训练光在 CPU 上就耗掉二十多秒。先把 ROI 裁剪和缩放做一遍缓存到磁盘，训练时只读小图：

```bash
python scripts/make_cache.py --data data/wear_images --out data/cache_band --roi band
python scripts/make_cache.py --data data/wear_images --out data/cache_full --roi none
python model/train.py --data data/wear_images --cache data/cache_band --roi band --epochs 12
```

### 消融实验

`model/train.py` 提供 `--roi`（是否裁掉刃口外背景）、`--size`（输入尺寸，宽幅可用 224 672）、`--aug`（强/弱增强）、`--cw`（类别加权）、`--tta`（测试时翻转增强）五个开关，配合 `--tag` 把结果累加进 `weights/ablation.json`，不影响正式训练产出的 `cv_metrics.json`。

```bash
python scripts/run_ablation.py stage1   # 方图快速筛因素
python scripts/run_ablation.py stage2   # 宽幅输入验证
```

有 CUDA 显卡时建议用带 GPU 的 Python 环境跑训练（本机为 conda 环境 `bishe`，torch 2.11+cu128），后端服务仍可用 CPU 环境启动。

### 当前模型与消融结论

早期单模型部署权重为 `--cw`（类别加权）、224×224 输入、12 轮微调的 ResNet18，10 折留一刀**折均**准确率 0.7168、macro F1 0.7057（等权基线为 0.6708 / 0.6593）；在训练中未见过的 T10 上实测 44/56 = 78.6%。

**当前已升级部署权重为 E3 双种子多任务 ResNet18 集成（`resnet18_wear.pt` + `resnet18_wear_s2.pt`，并接入 Phase 2 三层自动降级管道：本地 CLIP 域路由 → E3 集成 → OpenAI 兼容 VLM）**：10 折留一刀折均 **0.7562**（合并 0.7637），未见 T10 实测 **48/56 = 85.71%**，选择性阈值 `τ=0.95` 下自动判定精度 **96.77%**（30/31，覆盖 55.4%）。

> 口径说明：`cv_metrics.json` 的 `mean_acc=0.7168` 是 10 个折各自准确率的算术平均（正文与论文采用）；
> 图 6-1 与 `assets/figures/manifest.json` 的 `0.7188` 是把 10 折预测合并成 512 样本混淆矩阵后的
> 命中率（368/512）。两者均为真实结果、统计口径不同，不可互相替代或直接比较。

开题设定的 90% 识别准确率目标**未达到**（差约 18 个百分点），论文 6.3、6.4、7.2 与
独立测试报告 D-01 已如实说明差距及成因（留一刀跨刀具泛化、512 张样本规模、
类别边界与 VB 阈值不等价、71 条标注不同步），未作达标宣称。

单因素消融（5 折、10 轮，详见 `weights/ablation.json`）：类别加权 +3.9 个百分点；刃口 ROI 裁剪 −1.9；强增强 −1.8；在类别加权之上再加翻转平均 −3.0。也就是说本数据集上只有类别加权是正收益，改输入方式与加大扰动都不划算，改进空间主要在引入力信号第二模态。

## 模块说明

| 模块 | 说明 |
|---|---|
| 刀具信息管理 | 编号/类型/规格/入库时间/额定寿命的增删改查（管理员） |
| 加工记录管理 | 切削速度、进给量、切削深度、时长、磨损量 VB 录入 |
| 图像识别 | ResNet18 迁移学习三分类（按数据集磨损形貌阶段划分的轻微/中等/严重）；未训练权重时降级为启发式通道 |
| 寿命管理与到期提醒 | 泰勒寿命方程 v·T^n=C 机理定额核算；剩余额度低于 20%、人工测量 VB≥0.30 mm 或图像识别为「严重」三通道触发换刀预警，另可用 `scripts/patrol_alerts.py` 定时巡检 |
| 数据可视化 | ECharts 展示剩余寿命、状态分布、损耗趋势 |
| 用户与权限 | 注册登录、PBKDF2 密码哈希、管理员/操作员权限区分 |
| ML 对照通道 | scikit-learn 线性回归 / SVR / 逻辑回归，与机理模型互为对照 |

## 寿命核算常数（可在 config.py 或环境变量调整）

- TAYLOR_N=0.25（硬质合金切削速度指数）
- BASE_SPEED_V0=150（基准切削速度 m/min）
- LIFE_ALERT_RATIO=0.2（剩余寿命预警阈值）
