---
base_model: Qwen/Qwen3-8B-Base
base_model_relation: adapter
language:
- zh
library_name: peft
tags:
- lora
- constrained-decoding
---

# CharLock v2 LoRA 发布草稿

CharLock v2 适合对中文小说和短剧叙述做标点精修。引文保护、非标点字符顺序约束和输出校验由推理代码实现。

## 推理设置

基座固定到修订 `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`，该修订标注 Apache-2.0。适配器使用 PEFT LoRA，秩为 16。推荐使用项目的推理入口，内置提示词模板、C1 约束和对白扫描。采样温度为 0.45，top-p 为 0.90，句号和逗号的静态偏置分别为 −1.2 和 −0.5。[Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base/tree/49e3418fbbbca6ecbdf9608b4d22e5a407081db4) · [GitHub 推理仓库（待替换）](https://github.com/superwudi6669-cyber/charlock)

## 数据来源与许可

待维护者填写训练来源、使用授权、第三方生成样本的条款和适配器发布许可证。公开模型页撰写完成后应给出推理源码地址和模型权重的文件校验值。

## 评估和限制

项目的校验关注字符顺序、对白逐字保留和回退情况。标点改动可能影响叙述节奏或主语切换，建议人工审阅。对外公布质量数字时应列出样本数量、题材、对照设置、回退比例和评估数据授权。训练序列上限为 1,536 tokens，公开的跨题材效果尚待评估。
