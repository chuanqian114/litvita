# Litvita

Litvita（Python 包名 `npc-tinygpt`）用于研究“角色级 TinyGPT 能否根据世界观约束生成合法 NPC JSON”的独立源码项目。模型架构为 RMSNorm、RoPE、GQA 和 SwiGLU，训练支持仅答案计损、JSON 首尾 token 加权、通用文本混训、验证集选模、完整通用 NLL 和自然语言采样。

> **状态：研究代码，不是生产 NPC 系统。** 仓库不包含模型权重、正式游戏世界观、引擎适配器或云端凭证。附带的 Harbor／Forest／Market 数据全是确定性虚构技术样例。代码可测试不等于模型生成有效，技术指标也不等于语义可靠。

## 环境

- Python 3.10 或更新版本。
- 正式训练默认要求 CUDA；模型和小批量单元测试可使用 CPU。
- 先按 PyTorch 官方安装说明选择适合本机的构建，再安装项目。

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e '.[torch,dev]'
```

只需要无 Torch 的数据与契约工具时，可安装 `pip install -e .`；模型、训练和完整测试需要 `torch` extra。

## 快速开始

生成虚构技术数据：

```bash
npc-tinygpt demo-data --out-dir data/npc_demo
```

目录不会被覆盖。旧实验检查点需单独放在 `checkpoints/`，仓库不会下载或附带它们。`configs/s12_boundary.json` 默认读取：

```text
checkpoints/ckpt_s11npc_demo.pt
```

先做两步冒烟，不写模型、指标或预测文件：

```bash
npc-tinygpt train --config configs/s12_boundary.json --smoke
```

确认日志出现 `TRAIN_SMOKE_OK files_written=0` 后，才启动正式实验：

```bash
npc-tinygpt train --config configs/s12_boundary.json
```

输出写入 `runs/`，已有同名产物会触发 `FileExistsError`，不会自动覆盖或延长训练。

## 评估

分别评估已见地区和未见的 Market，不使用 Market 选模：

```bash
npc-tinygpt evaluate-npc \
  --checkpoint runs/ckpt_s12npc_boundary.pt \
  --data data/npc_demo/validation.jsonl \
  --output runs/s12_seen_predictions.json \
  --region-label seen-validation

npc-tinygpt evaluate-npc \
  --checkpoint runs/ckpt_s12npc_boundary.pt \
  --data data/npc_demo/test.jsonl \
  --output runs/s12_market_predictions.json
```

地区列表始终从数据推导，`--region-label` 只是可读说明，不会把已见地区误标成 Market。

比较基座与候选模型的完整通用验证 NLL，并进行逐块配对 bootstrap：

```bash
npc-tinygpt evaluate-general \
  --baseline checkpoints/ckpt_s10b_best.pt \
  --candidate runs/ckpt_s12npc_boundary.pt \
  --cache-dir data \
  --corpus-mode legacy \
  --output runs/s12_general_comparison.json
```

自然语言采样：

```bash
npc-tinygpt language \
  --checkpoint s12=runs/ckpt_s12npc_boundary.pt \
  --cache-dir data \
  --corpus-mode legacy \
  --output-prefix runs/s12_language
```

`basic_technical_pass` 只检查非空、词数、允许字符、4-gram 多样性和控制字符；语法、事实性与语义质量仍需查看原始样本。

## 测试

```bash
ruff check .
pytest
python -m pip check
```

也可使用标准库运行同一组测试：`PYTHONPATH=src python -m unittest discover -s tests -v`。Windows PowerShell 可先设置 `$env:PYTHONPATH = 'src'`。

CI 在 Python 3.11 和 3.12 上运行相同检查。没有 Torch 的环境会明确跳过 Torch 测试，跳过不计作通过。

## 源码结构

```text
src/npc_tinygpt/
  model.py        # TinyGPT、RMSNorm、RoPE、GQA、SwiGLU
  data.py         # 虚构 NPC 数据、JSONL、地区标签
  corpus.py       # 统一下载／清理与显式历史语料口径
  contracts.py    # JSON、世界观、任务约束与只读引擎预览
  encoding.py     # 对齐编码与 completion-only batch
  objective.py    # 首尾 token 加权损失
  training.py     # 受控续训、选模、检查点安全加载
  evaluation.py   # NPC、完整 NLL、配对 bootstrap
  diagnostics.py  # 首 token 概率和排名
  language.py     # 自然语言采样与技术检查
scripts/          # 已安装包后的命令行薄入口
configs/          # 可审阅实验配置
tests/            # 无外部下载的单元测试
docs/             # 实验、复现、数据与引擎接入说明
```

## 文档与边界

- [当前能力说明](docs/CAPABILITIES.md)
- [实验结果](docs/EXPERIMENTS.md)
- [复现流程](docs/REPRODUCING.md)
- [数据与语料](docs/DATA.md)
- [引擎接入契约](docs/ENGINE_INTEGRATION.md)

统一清理模式会记录语料 SHA256。`legacy` 仅用于旧检查点对照，历史实现对“已缓存新书”和“首次下载新书”的头部清理不一致，因此必须同时保存缓存内容哈希，不能承诺逐位复现。

检查点使用 `torch.load(..., weights_only=True)` 加载；仍应只使用自己信任的来源。项目不会访问阿里云凭证，也不会自动创建 Git 仓库、提交或推送。
