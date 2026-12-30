# 复现流程

## 1. 固定环境与源码

记录 Python、PyTorch、CUDA、GPU 和操作系统版本，安装锁定范围内的项目依赖。正式运行前执行：

```bash
ruff check .
pytest
python -m pip check
```

CPU 单元测试不需要下载语料或模型。正式 S12 配置要求 CUDA 和本地旧检查点；不要在没有检查点时假装开始训练。

## 2. 生成技术数据

```bash
npc-tinygpt demo-data --out-dir data/npc_demo
```

保留 `manifest.json`。已有目录会拒绝覆盖；若需新实验，请使用新目录，不要删除旧实验记录。

## 3. 准备检查点与语料缓存

把旧检查点放入 `checkpoints/`。旧 S12 对照使用 `--corpus-mode legacy` 和 `--cache-dir data`，会读取旧式 `data/pg<ID>.txt` 缓存。新的独立实验建议使用 `unified` 和独立缓存目录。

每次训练配置都会记录 `corpus_sha256`。没有该哈希的旧运行只能参考其报告口径，不能据此承诺逐位复现。

## 4. 先冒烟，后正式训练

```bash
npc-tinygpt train --config configs/s12_boundary.json --smoke
npc-tinygpt train --config configs/s12_boundary.json
```

只有出现 `TRAIN_SMOKE_OK files_written=0` 才表示冒烟成功。正式训练最多 600 步，学习率从 2e-6 余弦下降到 2e-7，warmup 20，batch 8，seq 256，75％ NPC＋25％通用文本。优化器状态重新初始化，不自动延长。

每 200 步记录：

- 未加权 NPC 验证 loss／PPL；
- 通用文本监测 loss／PPL；
- 首 token top-1、期望字符平均概率和平均排名；
- 4 条验证样本的真实生成合法性。

选模顺序为 `task_valid`、`json_valid`、未加权 NPC loss。Market 测试集不参与选模。

## 5. 完成后复测

对最终模型分别评估 validation 和 Market；如果使用最佳模型，必须明确写出 `best_step` 和文件名。随后比较同一基座与候选模型的完整通用 NLL，并运行同提示、同随机种子的自然语言采样。

输出采用独占创建，已有文件会报错。不要通过覆盖旧预测来制造“最新结果”。

## 6. 结果解释

- JSON 合法、Schema 合法和任务约束合法是三个不同指标。
- 已见地区与未见地区必须分别报告，地区标签由数据推导。
- 加权训练 loss 与未加权验证 loss 不可直接比较。
- 通用 PPL 变化需同时看逐块配对 bootstrap 区间。
- 自然语言技术检查不证明语法、事实或语义可靠，必须保留原始样本。
- 重复姓名和重复 ID 只统计 Schema 合法样本，不能因为任务约束失败而显示虚假的 0。
- 代码通过测试只说明工程门槛达到相应覆盖范围，不说明模型生产可用。

## 7. Git 提交前

检查暂存区只包含源码、配置、测试、文档和 CI，不包含 `*.pt`、语料缓存、预测、日志、AccessKey、云端身份、会话记录或本地虚拟环境。项目不会自动执行 `git init`、`git commit` 或 `git push`。

## 8. 本次交付验证记录

- 本地 Ruff、Wheel 构建和 `pip check` 通过；本地 23 项中 12 项通过，11 项因无 Torch 明确跳过。
- 云端 PyTorch／CUDA 环境的 23 项测试全部通过，无跳过。
- 使用真实 S11 基座、NPC 数据和历史语料缓存的两步冒烟出现 `TRAIN_SMOKE_OK files_written=0`。
- 使用真实 S12 检查点完成修正契约评估，`weights_only=True` 加载成功，原始生成与旧评估逐条一致。
- 密钥专项扫描为 0 项；解析后的依赖清单未发现已知漏洞。OWASP 正则扫描对 `model.eval()` 的 6 条提示经人工核对为误报。
- 云实例的全局 `pip check` 存在预装 `ms-agent`、`lmdeploy`、`spacy` 等包之间的既有冲突；没有为通过检查而修改这些无关环境。项目 CI 应在干净环境执行自己的依赖检查。
