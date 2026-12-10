# Qwen3.5 票据结构化抽取设计与运行手册

本手册说明票据字段契约、数据处理、SFT / DPO / GRPO 训练、评估和上传 API 的工作流。安装、数据重建、训练及推理命令见第 13 节。

## 1. 项目定位与核心决策

Qwen3.5 Receipt OCR 将小票及多版式票据转换为可校验的结构化 JSON。它用同一套字段契约串联数据转换、模型输入、生成式评估和 API 结果复核。

### 1.1 技术路线

- 训练使用 Transformers、TRL 和 PEFT，主模型为 Qwen3.5-4B。可在同一数据和解码配置下对照 2B 或 9B。
- 先明确标注与评估口径，再以同一个 SFT 父模型分别运行 DPO 和 GRPO。串联 DPO 与 GRPO 时保留独立实验配置。
- 评估同时关注关键字段、商品明细、缺失字段和推理成本。商品匹配使用单据内一对一分配，批量指标以清单内全部样本为分母。

### 1.2 研究问题

1. **跨域泛化**。真实明细标注、多域数据和视觉适配分别如何影响手机拍摄小票的提取质量？
2. **结构与忠实性**。相对同一 SFT 父模型，DPO 和 GRPO 如何影响字段归属、商品遗漏和幻觉？
3. **效果与成本**。在相同硬件和推理预算下，模型规模、图像分辨率及约束解码对质量和延迟有何影响？

## 2. 数据、训练与推理流程

1. **数据准备**。将 CORD 小票或 FATURA 发票转为版本化清单，记录原始标注和字段可用性，再按 train / dev / test 审计切分。
2. **模型训练**。SFT 和 GRPO 读取 `conversations` 与 `image`，DPO 读取同一图像和提示词下的 `chosen` / `rejected`。GRPO 显式配置票据复合奖励。
3. **模型推理**。训练与推理使用一致的业务提示词、字段请求和图像预算。批量推理记录模型版本、响应、截断状态和耗时。
4. **校验与复核**。严格解析响应并按 JSON Schema 校验。字段规范化、规则校验和复核标记随结构化结果返回。

## 3. 业务范围、用户流程与边界

### 3.1 票据场景

**主场景：真实手机拍照消费小票的结构化归档。**

用户提交单张 JPG 或 PNG 票据照片。响应包含提取原文、规范化字段、商品明细和校验结果。通过校验的响应标为 `review_required`，供业务端复核。

**辅助场景：FATURA 多版式 invoice 的既有字段提取。**

FATURA 用于多版式发票字段提取和跨模板评估。小票与发票使用各自的 JSON Schema，共用数据清单、训练和批量评估接口。

### 3.2 提取与复核流程

```mermaid
flowchart LR
    A[上传票据图像] --> B[图像检查与预处理]
    B --> C[Qwen3.5 字段提取]
    C --> D[严格解析与字段校验]
    D --> E{校验状态}
    E -->|通过| F[结构化结果与复核标记]
    E -->|失败| G[失败状态与校验信息]
```

归档前保留原始提取值，日期、金额等规范化结果单独存放。经授权的复核记录可以用于构建新的训练或开发数据，测试集保持封存。

## 4. 数据建设与统一契约

### 4.1 数据分层及建议规模

| 数据层 | 用途 | 建设要求 |
|---|---|---|
| FATURA 多版式发票 | 发票字段对照与跨模板评估 | 保留 bbox 和字段归属，审计表格占位标注，按模板划分数据 |
| CORD 公开小票 | 小票商品与金额字段 | 按公开标注覆盖范围构建监督清单，保留原始标注和排除记录 |
| 真实小票核心集 | 主业务训练、开发、盲测 | 建议约 1000–2000 张独立原图；覆盖多商户、多版式、不同拍摄设备、长短小票与中英文 |
| 困难/缺失集 | 低质量、裁切、空字段与幻觉评估 | 在核心集之外或分层内部固定分组；记录退化类型、严重度和字段可读性 |
| 偏好集 | DPO | 从 train-only 小票上采候选，目标 1000–3000 对合格样本；不按数量硬凑 |
| RL 集 | GRPO/RLVR | 从 train-only、关键字段及明细已审定的 500–1500 张起步；可与 SFT 训练图重合，必须记录重合比例 |

数据规模用于规划对照实验。可用 200–300 张经授权的小票检查数据与训练流程，再扩展到多商户、多设备和不同拍摄质量。分组报告独立票据数量、标注覆盖率、样本来源和置信区间。

### 4.2 数据切分与防泄漏

- 在生成增强、候选输出、teacher 输出或偏好对之前，按原始文档完成切分。
- 真实小票建议 train/dev/test 约 70%/15%/15%，**商户/版式作为组优先隔离**；同时保持语言和拍摄质量的覆盖。组样本太少时报告限制，不伪装完全 OOD。
- FATURA 可以读取数据源提供的切分，也可以按模板重新分组。跨模板评估记录各集合的模板归属和重叠情况。
- 图片 SHA-256、近重复检测、`source_document_id` 和 `augmentation_parent_id` 共同约束：同一原件的所有拍照版本、增强和裁剪不得跨集合。
- 对几何增强后的图像检查字段可读性。裁切或变换影响标注时，重新标注或排除样本，并记录变化。
- 由业务规范或训练数据定义 schema 和字段枚举，并将冻结的合同应用于 dev 和 test。
- 训练/开发读取器显式拒绝 test manifest；候选生成、偏好构造和奖励调参只使用 train/dev。
- 最终盲测单独封存。用 dev 选择 checkpoint、prompt、像素预算、奖励权重和复核阈值；确认实验冻结后再运行 test。

### 4.3 统一 manifest：标注与模型输入分离

以版本化 JSONL manifest 作为内部事实源，再导出各训练格式。以下是**拟新增**的示意契约，示例值均为虚构：

```json
{
  "sample_id": "receipt_000001",
  "source_document_id": "source_000001",
  "image": "images/receipt_000001.jpg",
  "split": "train",
  "task": "receipt_extract",
  "schema_version": "receipt_v1",
  "template_group": "merchant_group_a",
  "language": ["zh"],
  "quality_tags": ["shadow"],
  "ground_truth": {
    "merchant_name": "示例商店",
    "address": null,
    "phone": null,
    "date": "2026-10-01",
    "time": null,
    "order_number": "DEMO-001",
    "items": [{"name": "示例商品", "quantity": "2", "price": "12.50"}],
    "subtotal": "25.00",
    "tax": "0.00",
    "total": "25.00",
    "payment_method": null
  },
  "annotation": {
    "field_status": {
      "merchant_name": "present_readable",
      "address": "not_printed",
      "phone": "not_printed",
      "date": "present_readable",
      "time": "not_printed",
      "order_number": "present_readable",
      "items": "present_readable",
      "subtotal": "present_readable",
      "tax": "present_readable",
      "total": "present_readable",
      "payment_method": "not_printed"
    },
    "items_complete": true,
    "price_basis": "unit",
    "subtotal_equation": "sum_quantity_times_unit_price",
    "total_equation": "subtotal_plus_tax",
    "reviewed": true
  },
  "provenance": {"source": "authorized_collection", "license": "recorded_in_data_card"}
}
```

- `annotation`、分组信息和 ground truth 只供数据治理/损失/评估/奖励使用，**不能混入模型 prompt**。模型只能看到图像、任务指令和预定义字段规范。
- `price` 保留票面数值；是单价还是行金额，由标注侧 `price_basis` 定义。不能默认所有小票都是 `quantity * price`，也不能推断单位后悄悄改写价格。
- 金额/数量先以字符串保存，避免 float 精度及格式损失；规范化模块用 Decimal。币种如扩展为字段，按票面/明确业务来源填写，未知返回 null，不默认所有历史数据都是人民币。
- `present_readable`、`not_printed`、`present_unreadable`、`unannotated` 必须区分。未标注不是纸面不存在；不可读不能凭推理补值。
- `null` 不能单独代表标注状态。`items=null` 与 `items=[]` 也不同：仅在已确认无商品明细时允许监督空列表。
- 完整标注的小票可以监督全部字段。部分标注样本用 `requested_fields` 从业务提示词、schema 和目标 JSON 中选择有监督依据的字段。

### 4.4 票据与发票的输出 schema

1. **`receipt_v1`**：以上 11 个已有 receipt API 字段。生成输出只含业务字段；`request_id`、校验状态、耗时与模型信息由服务外层生成。
2. **`invoice_fatura_v1`**。保留 FATURA 字段和原始归属关系。对 `TABLE=[[{}]]` 保留原标注，将占位表格排除出实际任务字段及目标。
3. 字段映射单独版本化；无法可靠映射的键保留在 invoice schema，不用模型“推断转换”。对 `GSTIN`/`GSTIN_SELLER` 等错归属单独诊断，不以宽松合并掩盖错误。
4. 原文层和标准化层分开：日期歧义、支付方式映射或商户纠错不能覆盖原始输出。训练与严格 EM 使用原文约定；规范化 EM 另行报告。

### 4.5 三类训练导出

- **SFT**：导出 JSON 数组，`image` 指向相对路径，`conversations=[human,gpt]`；human 含 `<image>` 和统一业务 prompt，gpt 为审定 JSON 字符串。
- **DPO**：导出 JSON 数组，`image`、`prompt`、`chosen`、`rejected`；同一图像、同一 prompt、同一 schema 和像素预算，不在 chosen/rejected 中额外塞提示信息。
- **GRPO**。基础格式与 SFT 相同，assistant 保存奖励参考。`GRPODataset` 透传 `sample_id`、`schema_version`、`annotation`、`ground_truth` 和 `requested_fields` 等奖励元数据。
- 原始 JSON 业务目标不写 think 块；Qwen3.5 非思考 scaffold 由 processor/数据层负责。测试训练 prompt、Transformers 推理与 vLLM 服务的等价性，防止重复或未闭合 think。
- 导出前必须校验图片存在、占位符与图片数一致、schema 合法、split 隔离、目标有效 token 数和截断风险。

## 5. 算法路线：围绕错误类型逐层深化

### 5.1 P0：零样本与可信 SFT 基线

先建立以下对照，防止把数据、解码、分辨率变化归功于后训练：

- **B0**：原始 Qwen3.5-4B + 固定业务 prompt，不微调。
- **B1**。4B + FATURA SFT，测量发票数据在真实小票上的跨域表现。
- **B2**。4B + 审计后的 FATURA 和小票混合数据，作为 DPO 和 GRPO 的共同 SFT 起点。
- **B3**：9B + 同样数据与评估配置，仅在预算允许时执行。

B2 比较真实商品行标注、缺失字段监督和多域数据配比。小票和 FATURA 的 1:1 与 2:1 采样比例可作为 dev 搜索候选。

**SFT 适配消融：**

- LLM-only LoRA：冻结视觉塔和 merger，是最小成本基线。
- LLM LoRA + merger 训练：观察视觉-结构对齐是否改善，明确记录新增可训练参数。
- LLM + vision LoRA：解决小字、退色、阴影等视觉域问题；不同时改变分辨率和数据量。
- DoRA 和量化 LoRA 可用于效率对照。用训练配置中的 `use_dora` 启用 DoRA，并检查目标模块、损失稳定性以及合并后的权重。

可用 LoRA rank 8 / 16 / 32 和 5e-5 到 1e-4 的学习率做小规模 dev 比较。视觉参数可使用更小的学习率。按实际目标 token 分布设置训练长度。

### 5.2 P1：错误驱动 DPO

**适用问题：**模型基本能读图，但会错字段归属、漏商品、重复商品、填造不存在字段、以空对象完成提取；这些是离散输出偏好，不只是 token loss 大小。

偏好数据构建流程：

1. 用 B2 在 train-only 图片上以多次采样生成候选，记录模型、prompt、解码配置、图像预算与输出。
2. 使用独立 schema/指标与人工审核确定候选排序；可注入真实错误模式，但不能全是明显乱码或随机数字。
3. chosen 优先采用完整审定标注或经人工纠正的候选；rejected 保留“格式合法但业务错误”的困难负例。
4. 候选的质量差要超过冻结阈值，chosen/rejected 不相同、长度差不过度悬殊；每张图限制对数，避免少量图支配训练。
5. 标注类型包括：商户/日期/总额错配、GSTIN 错归属、遗漏商品、价格错、重复行、已审定不存在字段的幻觉、空结构坍缩。
6. 不用只改一个像素/随机改一个数字就宣称具备复杂业务偏好；分别报告真实候选负例与合成负例占比。

执行 **B2→DPO**，beta 从 0.05/0.1/0.2 等少量候选起步。核对现有 `dpo_loss` 字段与 TRL/Liger 实际 `loss_type` 的接线，以运行时损失和配置日志为准。

DPO 只需可信离线偏好对，不要求训练 reward model。它与 GRPO 是可独立比较的分支；只有独立分支有效才尝试串联。

**验收：**偏好集抽样人工排序一致性、错误类型覆盖、held-out 开发偏好排序，以及真实开发集关键字段/明细提升。reward margin 变大不能代替业务验收。

### 5.3 P1：票据专用 GRPO / RLVR

**适用问题：**在已经能生成有效结构的 B2 上，进一步优化可验证字段、商品完整性、空字段忠实性和适用金额关系。无需先训练神经 reward model，也不强制输出推理过程。

#### A. 奖励必须是结构化、适用性感知的

复合奖励由 `src/receipt/rewards.py` 计算，使用固定分项、适用项归一化和幻觉惩罚。JSON 结构与非空内容作为奖励门控，金额一致性由字段和明细忠实性门控。

默认分项权重如下。奖励权重的对照使用 dev 集。

| 分项 | 默认权重 | 验证含义 |
|---|---:|---|
| schema | 0.05 | 严格 JSON 与对应业务 schema；不奖励提取回来的任意 JSON 子串 |
| 关键字段 | 0.35 | 商户、日期、总额等已审定字段匹配；严格与规范化分数分别留日志 |
| 商品明细 | 0.35 | 基于一对一行匹配的 name/quantity/price 与明细完整性；仅用于完整明细标签 |
| 原文忠实性/缺失字段 | 0.15 | 已确认不在票面上的字段不填造；unknown/unannotated 不作为负例 |
| 金额一致性 | 0.10 | 仅对币种、单价/行金额、税/折扣关系明确且适用的票据验证 |

奖励计算可概括如下。

```text
非法 JSON、schema 核心结构错误或明显空提取：R = -1
其余：
    R = weighted_mean(适用分项，使用固定权重)
        - 0.20 * 已审定字段的幻觉率
        - 0.15 * 重复/虚构商品率
```

- 各基础项先归一化至 [0,1]，惩罚归一化并限制范围。缺少商品标签的 invoice 移除该项后按适用权重重归一化，不能默默当 0 分或因 schema 易拿分成为优势样本。
- `weighted_mean` 的适用 mask 由任务/审定标注决定，对同一 prompt 的所有候选固定；不能让候选通过省略字段改变分母。
- 所有字段全 null 或空对象不能靠 schema 合法拿高分；有审定可见商品却返回 `[]` 必须处罚。真的没有商品或不可读的图则不能一律判空失败。
- 金额采用 Decimal 和币种最小单位容差。折扣、含税价、服务费、退款/负值均需适用规则；不符合明确关系的票据该项不适用。
- **自洽不等于正确**：虚构商品也能凑出正确总额。只有关键字段与明细忠实性达到门槛时才启用金额奖励；不让自洽抵消图像事实错误。
- 参考标签为 train-only 审定数据。纯无标注票据上的“JSON合法+金额自洽”不足以做主要 RLVR 数据。
- completion 可能是字符串或 conversational message，统一适配；每次返回与候选一一对应的有限浮点数。记录奖励覆盖率、分项分布、零方差组比例和 reward–业务指标偏离。

#### B. GRPO 的工程起点

- 首先 **B2→GRPO**，与 B2→DPO 并行比较；DPO→GRPO 仅作为后续增量实验。
- 通过训练配置中的 `reward_entrypoint` 显式指定 `receipt.rewards:receipt_composite_reward`。
- 先关闭 Liger 跑通标准 GRPO 小批量，再启用 Liger 对照；不要把更换 loss/backend 的差异当作票据奖励收益。
- `num_generations=2` 做链路 smoke test，主实验优先试 4；8 是资源充足后的消融。rollout batch 与 world size 的整除约束按固定 TRL 版本校验。
- 学习率从 1e-6～5e-6 量级起试，保留非零 KL 正则。记录 reference 是哪个阶段模型，防止禁用 adapter 后引用成未 SFT base。
- `max_prompt_length` 必须容纳真实视觉 token 和指令；`max_completion_length` 至少覆盖目标 JSON 的高分位长度。先统计，再选择 1024/2048 等候选，不用 256-token 默认值截掉商品尾部。
- 评估时将截断输出计为失败并单独统计。奖励计算对完整原始响应执行严格 JSON 解析。
- 长小票按输出长度和截断率分组。需要比较其他 loss 时固定数据、像素预算和奖励。

#### C. 防奖励投机与停止条件

建立 reward 单元测试与人工对抗样本：空对象、全 null、全零金额、缺商品但总额正确、虚构行凑总额、重复行、错误币种、缺失字段填造、合法 JSON 包装垃圾信息。

若 reward 上升但 dev 关键字段或商品 F1 下降、输出变短或幻觉增加，停止该设置，并记录失败样例与相对 SFT 的差异。

### 5.4 P2：选做的业务相关扩展

- **类型/拍摄质量分类**：复用现有分类头与 CE/Focal/Class-balanced loss。类型分类与质量分类分别建标签；质量只能识别拍摄风险，不能代替提取后正确性判断。没有真实分流价值/标签时不做。
- **离线序列蒸馏与伪标签**。在授权的训练图像上生成候选，按规则筛选并经人工复核后用于 SFT。与直接增加人工标注比较质量和成本。
- **风险驱动分辨率升级/局部裁剪**：从 1x 提取失败升级到 4x，记录触发率、重试成本和长尾质量；必须与一次 4x、固定 1x 公平比较。
- **量化部署**。在同一硬件和输入预算下比较 bf16 与 fp8 的准确率、幻觉率、延迟和显存。

## 6. 跨阶段模型、环境与权重约定

### 6.1 推荐的阶段连接方式

SFT 合并模型可作为两个后训练分支的共同父模型。

```text
固定 base revision
    → SFT adapter
    → 合并为 SFT-base
        ├─ 新 DPO adapter，reference = SFT-base
        └─ 新 GRPO adapter，reference = SFT-base

串联分支先合并为 DPO-base，再训练新的 GRPO adapter，reference = DPO-base
```

- 阶段间只继承模型权重和固定 processor/template，不继承上一阶段 optimizer/scheduler。断点续训仅用于同一阶段。
- 现有 PEFT disable-adapter reference 在“已合并的前一阶段 base + 新 adapter”下容易审计；若以后改成直接继续训练 SFT adapter，必须显式冻结 reference adapter/model，不能拿裸 base 充当 SFT reference。
- 记录父阶段、base/adapter hash、processor hash、可训练模块清单、dtype、prompt/schema/reward 版本。
- 每个阶段使用独立输出目录，禁止自动发现到另一个实验的 checkpoint 后无声恢复。

### 6.2 适配器合并与校验

- 本地完整 base checkpoint 为合并前提，以便读取 safetensors、核对 base-only 张量；远程 ID 必须先解析为固定 revision 的本地快照。
- 合并工具按 base 清单恢复 MTP 等仅在父模型中保存的张量，并保留这些张量的原始 dtype。
- 记录实际 LoRA 或 DoRA 适配器格式。合并前核对 `non_lora_state_dict.bin`、DoRA magnitude 参数及单独保存的视觉权重是否与当前配置对应。
- 固定几张测试图，比较“base+adapter”与“合并模型”的 logits/生成结果；另外检查 MTP、关键 fp32 张量、processor/chat_template 与 config 索引。
- DoRA 合并保留其 magnitude 参数语义，部署使用生成的合并权重。

### 6.3 环境与资源

- 在 Linux/CUDA 环境安装 `train` 依赖，版本见 `pyproject.toml`。训练配置显式使用 SDPA。
- Qwen3.5 图像像素预算按 1024 对齐。例如可用 602112 与 2408448 像素做 1× / 4× 对照。记录实际缩放尺寸和视觉 token 数。
- `global_batch = per_device_batch × 实际进程数 × gradient_accumulation`。记录 DPO reference、GRPO rollout 和长图对应的峰值显存，按实际设备调整图像及序列预算。

## 7. 评估体系与业务验收

### 7.1 指标定义

| 指标 | 口径 | 作用 |
|---|---|---|
| Strict JSON rate | 全响应可直接解析为所需 JSON 对象；额外文本/fence 另记 | 衡量模型原始格式可靠性 |
| Schema valid rate | 合法字段、类型与核心结构占全量请求的比例 | 区分合法 JSON 与可消费结构 |
| 关键字段 EM | 已审定字段的 raw/normalized EM，按字段宏平均并报样本数 | 避免大量容易字段掩盖总额/日期错误 |
| 商品 line-item P/R/F1 | 单据内候选行与真值行做一对一匹配，分别验证名称/数量/价格 | 评价漏行、重复行、错价 |
| Whole-document exact | 已审定完整文档全部关键字段、商品行和缺失字段正确 | 更贴近可直接使用的整单质量 |
| Hallucination rate | 审定不存在字段却填值、虚构/重复商品的比例，字段/商品分开 | 控制忠实性风险 |
| Empty/truncation rate | 应有信息却近空；finish reason/截断单独计数 | 揭示模式坍缩与长票据失败 |
| Consistency pass | 仅在关系适用、基数字段存在时校验金额；同时报告覆盖率 | 辅助诊断，不等于真值正确 |
| CER / ROUGE / BLEU | 可选的转写比较，记录文本范围和归一化口径 | 诊断字符与文本差异 |
| Risk–coverage | 不同复核阈值下，自动交付覆盖率与错误率 | 测自动化与人工负担的权衡 |
| 效率 | p50/p95 延迟、峰值显存、吞吐、平均输出 token、GPU 秒/单 | 避免只比质量不比成本 |

商品行匹配的规范预先冻结：先基于规范化名称及可用字段进行最大权重一对一匹配，再报告各属性正确率；不复用一个真值行匹配多个预测行。重名商品、票面顺序、数量缺失、单价与行金额均有测试用例。明细未完整审定的样本不计完整性 F1，但必须报告被排除比例。

字段评估分别统计已审定字段、确认不存在的字段和缺标字段，将数值 0 作为有效值处理。幻觉率以确认不存在的字段或经审定的商品明细为分母。

**失败不从分母删除**：无响应、非法 JSON、schema 错误和截断都进入全量请求统计；strict 与修复后指标分开。试图从错误响应里提取 JSON 子串只用于诊断，不能覆盖 raw metric。

### 7.2 开发选择与盲测

- 建议 dev 综合参考分：`0.40×关键字段宏 EM + 0.40×商品 F1 + 0.20×整单正确率`。需先满足 schema/幻觉门槛，且只在同一完整标注 receipt 子集上计算，不在不同覆盖率分母间直接比较。
- invoice dev 作为辅助防遗忘指标；dev loss 只监控优化，不单独决定最终业务 checkpoint。
- 每个主实验至少 3 个随机种子；预算不足时先单种子筛选，入围后补种子，并明确探索结果与正式结论的区别。
- 对文档/商户组做配对 bootstrap，报告 95% 置信区间、变化幅度和失败类型。独立票据数量远比增强图片数量更重要。
- 使用固定 blind test 做最终比较；提前登记入围分支，不在几十个测试 checkpoint 中挑最好。若看过 test 再改策略，该集合转为开发数据，重新收集独立盲测。

### 7.3 建议目标与停止门槛

下表给出实验比较的参考门槛。计算口径、样本分组和阈值在 dev 上确定。

| 层级 | 建议验收 |
|---|---|
| 数据/工程 | split 零原件泄漏；完整小票双审；schema、奖励与导出测试通过；smoke train 可重启/导出 |
| SFT 可用 | 固定 dev 上明显空响应率 ≤2%；无约束 schema 合法率目标 ≥98%；长输出截断可解释并可控 |
| 后训练价值 | 相对共同 B2，关键字段错误或商品漏项有稳定改善，关键字段 EM 不回退超过 1 个百分点；至少 3 seeds 的方向一致 |
| 业务方向目标 | 有足够独立测试样本时，尝试关键字段 EM ≥95%、商品 F1 ≥90%；若数据更困难，不以删困难图达到目标 |
| 交付分流 | dev 标定自动交付关键错误率目标 ≤1%，在独立 test 报告实际错误率、覆盖率与区间；样本不足不能证明 1% 风险 |
| 成本 | 固定硬件/像素/输出预算下报 p95 和 GPU 秒/单；预算和复核成本由实测确定，不预填“提升 xx%” |

线上的“自动交付”基于 schema/规则/开发标定风险，无法在线直接知道真值。规则通过不是正确保证；可信风险估计不足时，首版默认复核或人工抽检，不伪造模型 confidence。

## 8. 实验矩阵与归因

### 8.1 主对照与扩展对照

| ID | 方法 | 回答的问题 | 优先级 |
|---|---|---|---|
| E0 | 4B 零样本 | 基础模型在固定提示词下的表现 | 主对照 |
| E1 | 4B FATURA-only SFT | 单一发票数据的跨域表现 | 主对照 |
| E2 | 4B 混合数据 SFT（B2） | 真实明细监督和数据修正的影响 | 主对照 |
| E3 | E2 + DPO | 偏好学习对字段与明细错误的影响 | 主对照 |
| E4 | E2 + GRPO 票据奖励 | 与同起点 DPO 比较质量和资源消耗 | 主对照 |
| E5 | E3 + GRPO | 串联是否有独立增益而不是堆叠退化 | E3/E4 有效后选做 |
| E6 | 9B + 与 E2 相同数据 | 模型规模与后训练收益对照 | 资源允许选做 |
| E7 | 4B + 经审核 9B 序列标签 | 大模型知识迁移的质量/标注成本 | 选做 |

E3/E4 必须共用同一 E2 checkpoint、train source pool、prompt、processor 和评估集，并同时报告训练 GPU 小时、候选生成与人工审核成本。DPO 与 GRPO 见到的数据/算力通常不同：提供等数据对照和可行时的等算力/等总成本对照，不能只看最高分。

### 8.2 有诊断价值的消融

1. **数据**：FATURA-only / real-only / mixed；真实明细监督有无；legacy 占位标签与修正轨，后者不得影响盲测定义。
2. **视觉适配**：LLM-only / LLM+merger / vision LoRA，固定像素与数据。
3. **分辨率**：固定 1x / 固定 4x / 风险触发升级；先在推理端比较，再单独改变训练预算。
4. **解码**：无约束 / JSON schema 约束，所有方法同开或同关；质量与格式分别统计。
5. **DPO 负例**：真实模型错误 / 合成错误 / 混合；记录同等图像与对数。
6. **GRPO 奖励**：去掉商品项、去掉幻觉项、去掉金额项；另设 format-only 作为投机诊断，不作为推荐训练方案。
7. **稳定性**：G=2/4/8、KL、长度/截断、Liger 开关；只在观察到问题后缩小搜索，不做无限参数网格。
8. **遗忘与长尾**。按发票字段、未见商户与模板、长小票、低图像质量和语言分组。

每次比较只改变登记因素。所有成绩表保留 base revision、seed、样本数、GT 覆盖率、像素/token 预算、解码限制和错误样例。

## 9. 代码与配置

| 位置 | 职责 |
|---|---|
| `configs/receipt/` | SFT、DPO、GRPO 和视觉 LoRA 配置 |
| `src/receipt/schema.py`、`prompts.py` | 输出字段契约和业务提示词 |
| `src/receipt/sources.py`、`data.py`、`tools/receipt/` | 数据转换、切分审计、偏好构建与训练数据导出 |
| `src/dataset/`、`src/train/`、`src/trainer/` | 数据适配、训练启动和训练器 |
| `src/receipt/rewards.py`、`matching.py`、`metrics.py` | 票据复合奖励、商品匹配和生成式指标 |
| `src/receipt/inference.py`、`evaluate.py`、`service.py` | 批量推理、离线评估与上传 API |
| `src/merge_lora_weights.py` | 适配器合并、权重检查及合并记录 |

## 10. HTTP API 与人工复核

`POST /extract` 接受 multipart 图像或 JSON 中的 Base64 图像。可按 `receipt_v1` 传入所需的 `fields`。结构化响应包含 `request_id`、`schema_version`、`model_version`、`extracted` 原文、`normalized` 规范化结果、`validation` 校验详情和 `metrics` 运行记录。

| 响应 | 含义 |
|---|---|
| HTTP 200，`review_required` | 响应通过 JSON 和字段校验，可供人工复核 |
| HTTP 422，`failed` | 解析失败、字段校验失败或输出截断 |
| HTTP 400 或 413，`failed` | 请求格式或上传大小不符合接口要求 |
| HTTP 502、503 或 504，`failed` | 响应协议错误、推理后端不可用或请求超时 |

`GET /health` 通过 `api_alive` 和 `backend_ready` 分别表示 API 与模型后端状态。只在本地示范时可沿用默认监听地址。接入业务系统时，按实际使用环境配置访问控制和请求限流。

复核时保留原输出、修改字段、模型版本和数据授权记录。将授权用于训练的候选按训练或开发集合标记，经人工审定后可通过 `receipt-data build_preferences` 导入。

## 11. 实验执行顺序

1. 固定基础模型 revision、processor、提示词和字段契约。使用数据清单检查标注与切分，再生成训练和开发导出。
2. 用 E0 和 E2 比较零样本与 SFT。在 dev 上选择 SFT 父模型，保存模型谱系、图像预算、生成设置和错误分组。
3. 从同一个合并后的 SFT 父模型分别运行 DPO 和 GRPO。DPO 记录偏好对来源与数量，GRPO 记录奖励分项、生成组大小和 reference。
4. 为入围方案冻结生成设置与选择规则，运行封存测试集。按数据分组记录关键字段、商品明细、幻觉、性能开销和失败样例。

## 12. 诊断与实验记录

| 诊断项 | 核对方法 |
|---|---|
| 商品明细误监督 | 审计占位表格和缺标属性。保留原始标注，并按字段可用性限制监督目标 |
| 原件与模板交叉 | 根据原件 ID、文件 SHA-256 和近重复告警检查切分，单独报告模板覆盖 |
| 评估口径漂移 | 固定原文与规范化规则、匹配方法及失败分母，记录样本数和标注覆盖率 |
| 结构达标但字段出错 | 对照格式、关键字段、明细与幻觉分项，并检查约束解码前后的差异 |
| 显存和截断 | 对照预处理后的视觉 token 与目标长度，分组记录峰值显存和截断率 |
| 阶段 reference 或合并异常 | 校验父模型、适配器权重、dtype 及固定样本的合并前后输出 |
| 数据授权与隐私 | 使用明确许可的原始数据和脱敏日志。代码署名与许可见 [第三方声明](../THIRD_PARTY_NOTICES.md) |

实验记录保留运行配置、模型与数据版本、随机种子、图像与 token 预算、评估覆盖率、分组指标和失败样例。

## 13. 运行手册

### 13.1 安装与 CPU 回归

按快速开始创建并激活 Python 3.11–3.13 环境，再执行以下命令。[快速开始](../README.md#快速开始)

```bash
python -m pip install -e ".[data,serve,dev]"
python -m pytest tests -q
python -m compileall -q src tools tests
```

### 13.2 数据卡

- CORD-v2 固定 revision 为 `7f0115a4b758a71d6473b8d085751692da2fef98`。6 个 Parquet 文件均按配置中的官方 SHA-256 校验。来源、CC BY 4.0 许可和 Park et al. / NAVER CLOVA 的署名见 [数据来源配置](../configs/data_sources.json)。
- 原始图像和标注各 1000 份。转换后有 992 张可监督票据，train / dev / test 分别为 **794 / 100 / 98**。另有 8 张保留原始图像和标注，由数据统计记录排除原因。[CORD 数据统计](../data/receipt/manifests/cord-report.json)
- 有 777 张具备完整可监督商品明细，train / dev / test 分别为 **622 / 80 / 75**。商品数量或价格缺标时，从 `requested_fields`、提示词 schema 和目标 JSON 中排除整组 `items`。
- CORD 使用印尼消费小票的公开标注，字段覆盖以商品和金额为主。切分沿用官方集合。运行评估时，以 98 张可监督测试票据为范围，无响应、非法输出和截断仍计入分母。
- CORD 的 SFT 和 GRPO 导出各含 794 条训练、100 条开发记录。合成偏好对为 1326 组训练、172 组开发记录，文件名使用 `_synthetic` 标识。测试集作为评估清单使用。[数据构建报告](../reports/dataset_build.json)
- FATURA 转换读取 Original_Format 和 CSV 文件，保留 bbox 与字段归属，按模板切分并使用最终训练集冻结 schema。格式回归使用合成样例。原始归档的校验值、许可和作者署名见 [FATURA 来源信息](../configs/data_sources.json)。

### 13.3 数据重建

在仓库根目录执行。CORD 下载按固定 revision 校验，也可以用 `--endpoint` 指定镜像。

```bash
receipt-download --source cord --root .
python tools/receipt/build_dataset.py --cord-only --synthetic-preferences
receipt-data audit_splits --manifest data/receipt/manifests/manifest.jsonl --data-root data/receipt --report reports/data_audit.json
```

处理 FATURA 时，使用 `receipt-download --source fatura --root . --extract` 下载并校验原始归档，再转换数据。联合数据构建使用 `python tools/receipt/build_dataset.py --synthetic-preferences`。

### 13.4 训练与权重合并

用 `--dry-run` 展开相对路径，检查阶段配置和启动命令。

```bash
receipt-train --stage sft --config configs/receipt/sft.json --root . --dry-run
receipt-train --stage dpo --config configs/receipt/dpo_synthetic.json --root . --dry-run
receipt-train --stage grpo --config configs/receipt/grpo.json --root . --dry-run
```

在 Linux/CUDA 环境中安装训练依赖，准备第 13.3 节导出的数据和固定 revision 的 Qwen3.5 本地模型。将示例中的 `/path/to/qwen35-base` 替换为该模型目录。

```bash
python -m pip install -e ".[train]"
receipt-train --stage sft --config configs/receipt/sft.json --root . --model /path/to/qwen35-base
python -m merge_lora_weights --model-path models/sft-adapter --model-base /path/to/qwen35-base --save-model-path models/sft-merged
receipt-train --stage dpo --config configs/receipt/dpo_synthetic.json --root .
receipt-train --stage grpo --config configs/receipt/grpo.json --root .
```

DPO 与 GRPO 配置默认使用同一个合并后的 SFT 父模型。父模型目录包含完整 safetensors、`run_stage_config.json` 和 `merge_manifest.json`。续训时用阶段配置中的 `resume_checkpoint` 或 `resume_from_checkpoint` 指定同阶段检查点。主配置使用 bf16 和 SDPA，冻结视觉塔与 merger。视觉 LoRA 使用 `configs/receipt/vision_lora.json`。GRPO 使用票据复合奖励，默认每组生成 4 条候选，并检查训练和评估的批次整除条件。

### 13.5 导入人工审定的偏好候选

候选记录包括 `sample_id`、`model_version`、`prompt_version`、实际 `prompt`、`response`、`reviewed` 和 `split`。分开导入训练与开发候选，再使用 `configs/receipt/dpo.json`。

```bash
receipt-data build_preferences --manifest data/receipt/manifests/manifest-train.jsonl --data-root data/receipt --candidates reports/reviewed_train_candidates.jsonl --split train
receipt-data build_preferences --manifest data/receipt/manifests/manifest-dev.jsonl --data-root data/receipt --candidates reports/reviewed_dev_candidates.jsonl --split dev
receipt-train --stage dpo --config configs/receipt/dpo.json --root .
```

### 13.6 批量推理、评估和上传 API

以下示例使用 OpenAI 兼容推理后端。将 URL 和模型名替换为服务实际暴露的值。`receipt-batch-infer` 也可用 `--backend transformers` 从本地模型目录推理。

```bash
receipt-batch-infer --manifest data/receipt/manifests/manifest-dev.jsonl --image-root data/receipt --output reports/predictions-dev-run1.jsonl --base-url http://127.0.0.1:8080/v1 --model document-extraction
receipt-evaluate --manifest data/receipt/manifests/manifest-dev.jsonl --predictions reports/predictions-dev-run1.jsonl --output reports/evaluation-dev-run1.json --data-root data/receipt
receipt-serve --host 127.0.0.1 --port 58080 --base-url http://127.0.0.1:8080/v1 --model document-extraction
curl -F "image=@path/to/receipt.png" -F "fields=items,total" http://127.0.0.1:58080/extract
```

上传 API 使用 `receipt_v1`。发票批推理和评估使用训练集冻结的字段契约。模型预处理默认像素区间为 **65536–1048576**，按 32 像素网格缩放并应用 EXIF 方向。在线上传上限为 8 MiB，本地训练和批量处理的原始图像上限为 32 MiB，两者的解码像素上限均为 4000 万。

### 13.7 验收记录

验收报告记录 CPU 回归、CORD 数据审计、原图预处理、训练启动配置检查和 wheel 隔离导入。运行 `tools/receipt/verify_project.py` 前准备 CORD 清单和 `dist/` 中的 wheel，并用 `--wheel-target` 指定通过 `pip install --target` 安装该 wheel 的目录。[验收报告](../reports/acceptance.json)
