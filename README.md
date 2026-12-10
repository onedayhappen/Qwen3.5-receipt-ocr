# Qwen3.5 Receipt OCR

基于 **Qwen3.5** 多模态模型，从拍摄的小票和多版式票据图像中提取结构化 JSON。工具链覆盖数据准备、SFT / DPO / GRPO 训练、批量推理、评估和带复核标记的上传 API。

## 快速开始

使用 Python 3.11–3.13。

```bash
git clone https://github.com/onedayhappen/Qwen3.5-receipt-ocr.git
cd Qwen3.5-receipt-ocr
python -m venv .venv
```

在 Windows PowerShell 中运行 `.\.venv\Scripts\Activate.ps1`，在 Linux 或 macOS 中运行 `source .venv/bin/activate`。激活环境后，安装依赖并运行 CPU 回归测试。

```bash
python -m pip install -e ".[data,serve,dev]"
python -m pytest tests -q
```

## 功能概览

| 环节 | 功能 |
|---|---|
| 数据准备 | 下载、校验和转换 CORD 与 FATURA 数据，构建数据清单，审计数据切分并导出训练数据 |
| 字段校验与评估 | 用 JSON Schema 校验 11 个票据字段（含商品明细），规范化字段并一对一匹配商品。以清单中的全部样本为分母，提供总体和分组指标 |
| 训练 | 提供 SFT、DPO 和 GRPO 训练入口，支持阶段配置校验、断点续训、DoRA、适配器合并和票据复合奖励 |
| 推理与服务 | 批量推理支持 Transformers 和 OpenAI 兼容后端。Flask 上传 API 返回结构化结果、校验信息和复核状态 |
| 复核与偏好 | API 对通过校验的结果返回 `review_required`。偏好数据支持导入人工审定的候选，仓库提供合成样例 |

CPU 回归、数据审计、训练启动配置和安装检查的结果见 [验收报告](reports/acceptance.json)。

## 常用命令

安装后可用以下入口，均支持 `--help`。

| 命令 | 用途 |
|---|---|
| `receipt-download` | 下载并校验 CORD 或 FATURA 数据 |
| `receipt-data` | 转换数据、审计切分、构建偏好对和导出训练数据 |
| `receipt-train` | 启动 SFT、DPO 或 GRPO 训练，或用 `--dry-run` 检查配置 |
| `receipt-batch-infer` | 对数据清单中的票据执行批量推理 |
| `receipt-evaluate` | 对照数据清单评估预测结果 |
| `receipt-serve` | 启动票据上传 API |

`tools/receipt/` 中的 `make_fixtures.py` 生成合成样例，`prepare_cord.py` 转换 CORD，`build_dataset.py` 构建数据清单，`export_training_data.py` 导出训练数据。

验收脚本 `verify_project.py` 需要已准备的 CORD 清单和 `dist/` 中的 wheel。运行时用 `--wheel-target` 指定该 wheel 的安装目录，报告写入 `reports/acceptance.json`。

数据重建、训练和推理示例见 [设计与实施文档](docs/plan.md)。

## 目录结构

```text
configs/          数据来源和票据训练配置
data/fixtures/    合成票据图像、标注和导出样例
src/receipt/      字段定义、校验、指标、奖励、推理与上传 API
src/model/        Qwen3.5 模型加载与建模
src/dataset/      训练数据集
src/train/        训练入口
src/trainer/      SFT、DPO、GRPO 和分类训练器
src/serve/        通用演示服务
scripts/          训练和合并脚本、DeepSpeed 配置
tools/receipt/    数据处理、导出和验收脚本
tests/            CPU 回归测试
reports/          下载、数据审计和验收报告
```

## 许可证

- 项目原创代码采用 [MIT 许可](LICENSE)。
- 适用 Apache-2.0 的文件、版权署名和修改记录见 [第三方声明](THIRD_PARTY_NOTICES.md)，许可全文见 [Apache-2.0 许可](licenses/Apache-2.0.txt)。
- 仓库附带的票据图像均为合成样例。数据许可见 [数据来源配置](configs/data_sources.json)。
