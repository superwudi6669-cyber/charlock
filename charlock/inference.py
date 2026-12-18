"""Load CharLock on a user-selected device and rewrite a document."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from .constraints import CharLockConfig, EOS
from .dialogue import scan_dialogue
from .pipeline import Decoder, rewrite_text, sha256_text


def rewrite(source, *, adapter=None, base_model=CharLockConfig.base_model,
            revision=CharLockConfig.revision, device='auto', offline=False):
    """Return edited text and audit data, optionally using a LoRA adapter."""
    config = replace(CharLockConfig(), adapter=str(adapter) if adapter is not None else None, base_model=str(base_model),
                     revision=revision, batch_size=1)
    digest = None
    if not source.strip() or not scan_dialogue(source).valid:
        output, audit = rewrite_text(source, None, config)
    else:
        decoder, digest = load_decoder(config, device=device, offline=offline)
        output, audit = rewrite_text(source, decoder, config)
        audit['device'] = str(decoder.device)
    audit['adapter_sha256'] = digest
    audit['config'] = config.to_dict()
    audit['config_sha256'] = sha256_text(json.dumps(audit['config'], sort_keys=True))
    return output, audit


def load_decoder(config, *, device='auto', offline=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == 'auto':
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    dtype = torch.float32
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable in the installed PyTorch build')
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError('CharLock CUDA inference requires native BF16 support')
        dtype = torch.bfloat16
    elif device.type != 'cpu':
        raise ValueError('Use auto, cpu, cuda, or a CUDA device index such as cuda:0')

    adapter = digest = None
    if config.adapter is not None:
        from huggingface_hub import snapshot_download

        adapter = Path(config.adapter)
        if not adapter.is_dir():
            adapter = Path(snapshot_download(config.adapter, local_files_only=offline,
                                             allow_patterns=['adapter_config.json', 'adapter_model.safetensors']))
        if not (adapter / 'adapter_config.json').is_file():
            raise FileNotFoundError(adapter / 'adapter_config.json')
        with (adapter / 'adapter_model.safetensors').open('rb') as weights:
            hasher = sha256()
            for block in iter(lambda: weights.read(8 * 1024 * 1024), b''):
                hasher.update(block)
            digest = hasher.hexdigest()

    revision = None if Path(config.base_model).is_dir() else config.revision
    tokenizer = AutoTokenizer.from_pretrained(
        config.base_model, revision=revision, local_files_only=offline, use_fast=True)
    if tokenizer.encode('<|endoftext|>', add_special_tokens=False) != [EOS]:
        raise ValueError('CharLock requires a compatible Qwen3-8B-Base tokenizer')
    tokenizer.padding_side = 'left'
    tokenizer.pad_token_id = EOS
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model, revision=revision, local_files_only=offline, use_safetensors=True,
        dtype=dtype, attn_implementation='sdpa', device_map={'': str(device)})
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    return Decoder(model.eval(), tokenizer, device=device), digest
