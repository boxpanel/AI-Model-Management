# VisionLab · AI Model Management

YOLO 训练管理平台（AI Model Management）：基于 Web 的可视化 YOLO 训练、数据集与模型管理系统，开箱即用，支持多 GPU 训练、模型格式转换（含瑞芯微 RKNN）、训练不中断与多用户实时监控。

## ✨ 功能特性

- **训练管理**
  - 可视化配置 YOLOv11 / YOLOv8 / YOLOv5 训练参数（轮次、batch、imgsz、学习率、优化器等）
  - 多 GPU 勾选训练（自动检测全部显卡，生成 `device="0,1"`）
  - 实时监控：loss / mAP50 曲线、进度、ETA、日志（WebSocket 推送）
  - 训练不中断：独立子进程 + 状态持久化，Web 服务重启 / 页面关闭训练继续运行，重开页面自动恢复监控
- **数据集**
  - 内置 coco8 / coco128 预设，支持新建 / 双击编辑 / 删除
  - 上传 `.zip` 数据集压缩包自动解压
  - 完整的 YAML 字段管理（path / train / val / test / nc / names / download）
- **模型仓库**
  - 权重上传（.pt / .onnx）、下载、删除
  - 训练产出（best.pt / last.pt）自动入库，显示最后训练时间
  - **模型格式转换**：ONNX、TensorRT、TorchScript、OpenVINO、NCNN、**RKNN（瑞芯微 NPU）**，后台子进程执行，可取消
- **任务与草稿**
  - 训练任务历史持久化（SQLite），支持详情查看与删除
  - 草稿保存 / 一键恢复
- **环境与硬件**
  - 一键检测 Python / Ultralytics / CUDA / GPU 环境
  - 实时硬件监控（CPU / 内存 / 多 GPU 使用率）

## 🔐 设备 HTTPS 证书（PKI）

- 安装脚本（或首次启动）会在 `label_data/pki/` 生成并保存本地 Root CA（`root_ca.crt` / `root_ca.key`；`label_data/` 已在 `.gitignore`，私钥不会进仓库，可用环境变量 `PKI_DIR` 修改目录）；安装完成后即具备证书签发能力
- 边缘设备（aibox-cctv-rader 客户端）启动时自动生成私钥 + CSR，调用 `POST /api/pki/sign` 换取由 Root CA 签发的服务器证书；SAN 仅允许 IP、`localhost`、单标签主机名及 `PKI_ALLOWED_DOMAINS`（逗号分隔）白名单内的域名
- 服务器自身也由本地 Root CA 签发 HTTPS 证书（`label_data/pki/server.crt` / `server.key`，SAN 含本机 IP、主机名，可用 `PKI_SERVER_IPS` / `PKI_SERVER_HOSTS` 追加公网 IP/域名），启动时自动监听 HTTPS 443（`PKI_HTTPS_PORT` 可改端口，`0` 关闭）；HTTP 80 保持可用
- 手机/电脑访问服务器 `https://<服务器IP>/` 或设备 HTTPS 前安装一次根证书：`GET /cert`（安装说明页）、`GET /api/pki/root.crt`（下载证书）、`GET /api/pki/info`（指纹等信息）；服务器证书信息见 `GET /api/pki/server/info`、`GET /api/pki/server.crt`
- 根证书有效期 10 年；设备/服务器证书默认 365 天（环境变量 `PKI_LEAF_DAYS`）。换 IP 会自动重签，使用方无需重新安装根证书
- 设备接口鉴权沿用 `CLOUD_TOKEN`（若服务端设置 `CLOUD_TOKEN`，设备端需配置一致的 `CLOUD_TOKEN`）

## 📁 目录结构

```
.
├── index.html          # 单页前端（无框架，离线降级模式）
├── install.sh          # 一键安装脚本（Miniconda + 训练 Conda 环境 + Web 服务依赖）
├── start.sh            # 启动脚本（./start.sh 生产 / ./start.sh --dev 开发）
├── requirements.txt    # 训练依赖（安装在 Conda 训练环境中）
├── requirements-server.txt  # Web 服务依赖（安装在 venv 中）
└── server/             # FastAPI 后端
    ├── main.py         # API 与 WebSocket
    ├── training.py     # 训练管理器（子进程 + 状态轮询）
    ├── train_worker.py # 训练子进程（独立运行，不中断）
    ├── convert_worker.py  # 模型转换子进程
    ├── models_convert.py  # 转换任务管理器（可取消）
    ├── models_repo.py  # 模型仓库扫描
    ├── datasets.py     # 数据集服务
    ├── database.py     # SQLite 持久化
    ├── hardware.py     # CPU / 内存 / GPU 监控
    └── environment.py  # 环境检测
```

## 🚀 一键安装

要求：**Linux（Ubuntu/Debian 或 CentOS/RHEL）**，Python 3.10-3.12，root/sudo 权限。

在服务器上执行**一条命令**即可完成下载源码 + 安装全部依赖 + 启动服务（`install.sh` 结束时会自动启动服务，无需再额外执行 `./start.sh`）：

```bash
curl -fsSL https://raw.githubusercontent.com/boxpanel/AI-Model-Management/main/install.sh | bash
```

该命令自动处理：首次安装会克隆仓库到 `~/AI-Model-Management`；若目录已存在则自动 `git pull` 更新（**不会因目录已存在而报错**；若本地有已跟踪文件修改阻塞 pull，会自动 `git stash` 暂存后重试）。安装内容：
- **Miniconda**（系统无 conda 时自动安装）
- **训练 Conda 环境** YOLOv11 / YOLOv8 / YOLOv5 / YOLO26（各 Python 3.11，自动安装全部训练依赖与 rknn-toolkit2）—— 训练/转换子进程按模型版本使用对应 Conda 环境；「云端管理」的标注训练固定使用 YOLO26 环境
- **Web 服务依赖**安装到项目内 `venv/`（兼容 Ubuntu 24.04 的 PEP 668 限制）

只想安装不启动，或已启动过需要重装：

```bash
curl -fsSL https://raw.githubusercontent.com/boxpanel/AI-Model-Management/main/install.sh | bash
```

手动方式（已在服务器上克隆过仓库）：

```bash
cd ~/AI-Model-Management && git pull --ff-only && bash install.sh
```

如只想在仓库目录手动启动/重启服务：

```bash
cd ~/AI-Model-Management && ./start.sh
```

`install.sh` 会自动完成：

1. 检测 Python 版本
2. 安装系统依赖（apt/dnf：python3-dev、libxslt1-dev、libgl1、protobuf、gcc 等）
3. 安装 Python 依赖（fastapi / uvicorn / ultralytics / torch 等）
4. 安装 rknn-toolkit2（RKNN 转换需要，失败不影响其他功能）
5. 检测 NVIDIA 驱动 / CUDA（GPU 训练可用性）

参数：`--skip-rknn` 跳过 RKNN 工具链；`--no-sudo` 跳过系统依赖安装。

## ▶️ 启动服务

```bash
bash install.sh                        # 安装并自动启动（生产模式）
./start.sh --dev                       # 仓库目录内手动开发模式（热重载）
visionlab                              # 任意目录启动（install 创建的全局命令）
```

安装过程会询问服务端口（默认 `80`）、管理员账号与密码；安装完成后自动启动服务，浏览器访问 `http://<服务器IP>:80` 即可使用（端口 `80` 需以 root 运行）。生产模式下训练不受热重载影响。

## 🧠 模型转换支持格式

| 格式 | 说明 | 产物 |
|---|---|---|
| ONNX | 跨框架通用 | `.onnx` |
| TensorRT | NVIDIA GPU 加速（需 GPU） | `.engine` |
| TorchScript | PyTorch 原生 | `.torchscript` |
| OpenVINO | Intel CPU 加速 | 目录 |
| NCNN | 移动端推理 | 目录 |
| RKNN | 瑞芯微 Rockchip NPU（需 rknn-toolkit2） | `.rknn` |

转换在后台子进程执行，支持取消，产物自动进入模型仓库。

## 🧭 客户端模型按平台路由

云端按客户端上报的平台（`platform`）路由下发模型：

- 模型的 `metrics.platforms` 声明适用平台（如 `["rk3568", "rk3566"]`）；未声明即通用模型；
- 客户端请求 `/api/label/models/latest?kind=det&platform=rk3568&format=rknn&...` 时：
  **平台专用激活模型（含同代兼容平台 rk3566/rk3568、rk3588/rk3588s）优先，其次通用激活模型**；
- 同一类型可同时保留「通用 + 各平台专用」多个激活模型：激活平台专用模型只顶掉同一平台族上已有的专用模型，通用模型保留给其它平台兜底；激活通用模型则独占该类型激活位（清空平台专用激活）。

示例：把 yolo26n 只路由给 RK3568/RK3566（桌面继续用通用 yolo26s），并转换 rk3568 fp16 产物：

```bash
cd ~/AI-Model-Management
# 源权重需先放到 models/ 下（models/ 不入库）
PYTHONPATH=. venv/bin/python -m server.publish_det_model models/yolo26n.pt --platforms rk3568,rk3566 --quant fp16
# 不传 --platforms 则为旧行为：切换后全局生效
```

回滚：`PYTHONPATH=. venv/bin/python -c "from server import label_store as s; s.activate_model('det-yolo26s-640.pt')"`（激活通用模型会清空平台专用路由）。

## 🔧 常见问题

- **GPU 训练**：需先安装 NVIDIA 驱动（`nvidia-smi` 可见），`install.sh` 会检测并提示。
- **RKNN 转换失败**：确认已安装 `rknn-toolkit2`（仅 Linux x86_64/aarch64 + Python 3.8-3.12），并指定正确的目标平台（默认 rk3588）。
- **自定义数据集**：先在"数据集"页上传压缩包或新建 yaml，再到训练页选择。

## 🛠 技术栈

FastAPI · WebSocket · SQLite · Ultralytics YOLO · 原生 HTML/JS（无构建步骤）

## 📄 License

MIT
