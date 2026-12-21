# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

本科毕业设计答辩评委老师（现场大屏展示与在线浏览器交互评估）、智能制造专业师生及 CNC 车间刀具工艺员（上传刀具显微图像并跟踪刀具全生命周期状态）。

## Product Purpose

提供一套可现场演示、可实机运行的「CNC 车间刀具寿命预测与管理系统」。把依赖人工经验或黑盒分类器的刀具磨损判断，转化为透明可追溯的三层视觉识别诊断流程，并与 Taylor 刀具寿命预测、加工记录、到期预警和 10 折 LOTO 模型对照打通。核心目标：答辩现场与 GitHub Pages 在线演示第一眼具备现代工业软件质感，三层智能磨损识别成为绝对主角，且本地实机版与静态演示版保持功能与视觉一致。

## Positioning

以「三层自动降级视觉识别管线（Layer 1 CLIP 域路由门控 → Layer 2 本地 ResNet18 E3 双种子多任务集成，置信度阈值 τ=95% → Layer 3 VLM 语义复核 / 离线安全转人工）」作为核心差异化机制，完整展示置信度、域路由得分、本地三类概率与降级说明，坚持诚实数据口径（不虚报全三类 90%，不把低置信样本静默误判为待更换）。

## Operating Context

两种实际运行场景：
1. 毕业答辩现场投影与在线评估：通过 GitHub Pages 静态交互版（`docs/index.html`）在桌面浏览器直接打开，默认免密管理员进入，内置 6 组典型工况场景与完整内存状态机，无需后台即可体验全流程。
2. 本地实机闭环运行：通过 FastAPI + MySQL + PyTorch 后端服务（`frontend/static/index.html`），支持真实显微图像拖拽上传与 `/api/*` 数据持久化。

## Capabilities and Constraints

- 6 大功能视图：数据看板（4 项核心 KPI + 3 张 ECharts 图表：剩余寿命对比、刀具状态分布、按刀号切换的 VB 磨损趋势及 ISO 3685 0.15/0.30 mm 警戒线）、刀具管理（关键词搜索、状态筛选、新增、删除守卫、管理员行内状态切换）、加工记录（切削参数录入自动计算 Taylor 寿命 `T=T0*(v0/v)^(1/n)`、VB≥0.30 mm 自动触发磨钝预警、刀号筛选）、图像识别（核心主角：三层架构流程状态条、拖拽上传或预置场景一键测试、τ=95% 置信度标尺、CLIP 三域得分、本地三类概率与本地/最终结论对照、诊断依据与降级说明、6 条会话历史）、到期预警（状态筛选与一键标记已处理）、模型对照（多轮 10 折按刀留一 LOTO 基准对照表）。
- 架构与红线约束：保持单文件零构建架构（Vue 3 Global CDN + ECharts 5 CDN，不引入 npm 打包）；零后端 API 变更；不改动模型权重、冻结实验 JSON 与任何 `.docx` 文档；`docs/index.html` 顶栏不出现“静态演示模式”标签与“源码仓库”外链；不重启本机 `mysqld`/`uvicorn`。

## Brand Commitments

- 产品名称：CNC 刀具寿命预测与管理系统（ToolWear）
- 专业术语准确：VB 磨损量（mm）、Taylor 刀具寿命、ISO 3685 磨钝标准（0.15 / 0.30 mm）、LOTO 按刀留一交叉验证、CLIP 域门控、ResNet18 E3 集成。
- 诚实工程克制：所有指标与降级逻辑均来自真实实验数据，不编造商业宣传语或虚构客户案例。

## Evidence on Hand

- `model/weights/cv_metrics*.json`：真实 10 折 LOTO 与 QIT-CEMC 对照基准数据。
- `docs/index.html` 内置 6 组代表性工况场景（轻度/正常/严重高置信本地秒判、边界样本 DeepSeek VLM 复核、域外零件图 CLIP 拦截、离线安全降级转人工）。
- `tests/test_optimizations.py`（6 项）与 `tests/test_phase2_pipeline.py`（5 项）自动化测试基线。

## Product Principles

1. 三层视觉识别为核心主角：诊断过程、置信度门槛与降级原因清晰可核验。
2. 诚实呈现不确定性：高置信毫秒级判定，域外或低置信明确转复核并给出理由。
3. 答辩与日常兼顾：第一屏视觉克制现代、层次分明，标准控件直观好用。
4. 双端同源零回归：本地版与 GitHub Pages 演示版共用同一套视觉语言与交互合约。

## Accessibility & Inclusion

正文与所有语义状态标签满足 WCAG AA 对比度（≥4.5:1），功能性 UI 文字不低于 12px，支持清晰键盘焦点态、等宽数字对齐（`tabular-nums`）以及桌面/平板/窄屏响应式适配。
