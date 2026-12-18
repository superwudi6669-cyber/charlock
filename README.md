# CharLock v2

CharLock v2 为中文小说和短剧叙述调整标点与断句。约束解码器在全文扫描引号并保护引文，模型在文法允许的位置调整停顿。程序验证非标点、非空白字符的顺序以及引文全文，包括引号内的标点和空格。

## 快速开始

使用 Python 3.10 或更新版本。GPU 推理需要带 CUDA 的 PyTorch 和原生 BF16 支持。CPU 模式以 FP32 加载 8B 基座，内存和用时会增加。默认逐片推理，显存需求随输入长度、软件版本和设备而变化。

```sh
python -m pip install .
charlock rewrite examples/dialogue.txt --output runs/dialogue.txt
```

上述命令从 Hugging Face 加载固定修订的 `Qwen/Qwen3-8B-Base`，直接使用 CharLock 约束解码。使用 LoRA 时追加 `--adapter ./models/charlock-v2`，目录内需有 `adapter_config.json` 和 `adapter_model.safetensors`。该参数也接受 Hugging Face 模型 ID。用 `--base-model` 指定本地基座，用 `--device cuda:0` 或 `--device cpu` 选设备，用 `--offline` 从已有本地文件和缓存加载。

输出包括 `runs/dialogue.txt` 和 `runs/dialogue.audit.json`。成功退出码为 `0`。错配闭引号、生成未完成或校验失败时，程序原样写回全文，记录 `fallback` 原因并以状态码 `1` 退出。含有未配对开引号的文本会从该引号保护到文末。审计文件中的 `character_order_exact` 与 `dialogue_exact_match` 对应最终写出的文本。

## Python 示例

```python
from pathlib import Path

from charlock.inference import rewrite

source = Path("examples/dialogue.txt").read_bytes().decode("utf-8")
output, audit = rewrite(source)
print(output)
print(audit["fallback"], audit["dialogue_exact_match"])
```

## Before / After

```text
Before  她走进屋里，母亲说：“先坐。”她把伞放下，又看了看窗外。
After   她走进屋里。母亲说：“先坐。”她把伞放下，又看了看窗外。
Audit   {"fallback": null, "character_order_exact": true, "dialogue_exact_match": true, "adapter_sha256": null}
```

## 使用范围

解码器优先按换行或句末切片，默认每片最多 650 个 Unicode 字符。适配器的训练序列上限为 1,536 tokens，包含提示词和目标文本。含有大量英文、罕见字符或特殊符号的输入建议按实际 token 数评估。项目用于标点精修，词汇、情节和事实核对由作者处理。模型配置与评估范围见 [模型卡](MODEL_CARD.md)。

## 项目贡献者

- [wenhpoe](https://github.com/wenhpoe)　CharLock 合同开发者
