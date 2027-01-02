"""全局配置。

数据库默认走 SQLite，装好 MySQL 后把环境变量 DATABASE_URL 设为
mysql+pymysql://user:pwd@localhost:3306/tool_wear 即可切换，代码不用改。
"""
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "sqlite:///" + os.path.join(BASE_DIR, "data", "tool_wear.db"),
)

# 令牌签名密钥，部署时建议换成随机串
SECRET_KEY = os.environ.get("SECRET_KEY", "tool-wear-dev-secret")
TOKEN_TTL_HOURS = 72

# 寿命核算常数：n 与额定寿命先按 ISO 3685 及文献推荐值取，
# 预留环境变量配置口，部署后可按现场试验数据重新标定
TAYLOR_N = float(os.environ.get("TAYLOR_N", "0.25"))  # 硬质合金常用 0.2~0.3，此处取 0.25
BASE_SPEED_V0 = float(os.environ.get("BASE_SPEED_V0", "150"))   # 基准切削速度，m/min
DEFAULT_T0_MIN = float(os.environ.get("DEFAULT_T0_MIN", "60"))  # 基准额定寿命，分钟；Tool 默认值与 evaluate_alerts.py 均取此常量
LIFE_ALERT_RATIO = float(os.environ.get("LIFE_ALERT_RATIO", "0.2"))  # 剩余低于两成触发预警
# 选择性预测置信度阈值（对应论文 R1/R2 单视图工作点 τ≈0.95）：低于此值标记建议人工复核
REVIEW_CONFIDENCE_THRESHOLD = float(os.environ.get("REVIEW_CONFIDENCE_THRESHOLD", "0.95"))
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))

# 三层自动降级识别管道配置：第 1 层本地 CLIP 域外三路路由 + 第 3 层云端 OpenAI 兼容 VLM
OOD_GATE_ENABLED = os.environ.get("OOD_GATE_ENABLED", "1").lower() not in ("0", "false", "no")
OOD_CLIP_MODEL = os.environ.get("OOD_CLIP_MODEL", "openai/clip-vit-base-patch32")
OOD_NON_TOOL_THRESHOLD = float(os.environ.get("OOD_NON_TOOL_THRESHOLD", "0.45"))
OOD_MACRO_THRESHOLD = float(os.environ.get("OOD_MACRO_THRESHOLD", "0.50"))

VLM_API_BASE = os.environ.get("VLM_API_BASE", "").strip()
VLM_API_KEY = os.environ.get("VLM_API_KEY", "").strip()
VLM_MODEL = os.environ.get("VLM_MODEL", "").strip()
VLM_TIMEOUT_SEC = float(os.environ.get("VLM_TIMEOUT_SEC", "15"))
VLM_MAX_RETRIES = int(os.environ.get("VLM_MAX_RETRIES", "2"))
VLM_RETRY_BACKOFF_S = float(os.environ.get("VLM_RETRY_BACKOFF_S", "0.4"))

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
MODEL_WEIGHTS = os.path.join(BASE_DIR, "model", "weights", "resnet18_wear.pt")
# 训练时记录的输入约定（尺寸、是否 ROI 裁剪、是否 TTA），推理必须与之一致
MODEL_CONFIG = os.path.join(BASE_DIR, "model", "weights", "model_config.json")

# 识别类别取自 Nonastreda 的形貌阶段标注（sharp/used/dulled → 轻微/中等/严重）。
# ISO 3685 的 VB 阈值（<0.15 / 0.15~0.3 / ≥0.3 mm）只用于换刀预警判据，
# 不与图像识别的三分类标签等价，详见 scripts/prepare_nonastreda.py 与 evaluate_alerts.py。
WEAR_CLASSES = ["轻微", "中等", "严重"]
