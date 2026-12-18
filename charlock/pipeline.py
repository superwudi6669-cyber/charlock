"""Constrained decoding and full-document quote projection."""
from dataclasses import dataclass
import hashlib
import json

from .constraints import ByteVocab, CharLockConfig, CharLockedLogitsProcessor, EOS, Grammar, plain
from .dialogue import dialogue_exact_match, scan_dialogue

def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def write_json(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode())


def punctuation_runs(text, marks):
    offset = 0
    runs = {}
    for index, char in enumerate(text):
        if char in marks:
            runs.setdefault(offset, []).append(index)
        else:
            offset += 1
    return runs


@dataclass(frozen=True)
class Slice:
    text: str
    spans: tuple | None
    condition: dict | None = None


def project(spans, start, end):
    return tuple((max(left, start) - start, min(right, end) - start)
                 for left, right in spans if left < end and right > start)


class Decoder:
    def __init__(self, model, tokenizer, guard=None, *, device='cuda:0'):
        self.model = model
        self.tokenizer = tokenizer
        self.guard = guard
        self.device = device
        self.vocab = ByteVocab(tokenizer)

    def decode(self, slices, config, arm):
        import torch
        from .prompt import prompt_for

        results = []
        for offset in range(0, len(slices), config.batch_size):
            batch = slices[offset:offset + config.batch_size]
            grammars = [Grammar(s.text, config, s.spans, self.tokenizer) for s in batch]
            prompts = [prompt_for(s.text, condition=s.condition) for s in batch]
            tokens = self.tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors='pt').to(self.device)
            width = tokens.input_ids.shape[1]
            processor = CharLockedLogitsProcessor(self.vocab, grammars, width)
            torch.manual_seed(config.seed + offset)
            if self.guard is not None:
                self.guard.begin(f'{arm}_{offset}')
                print(f'{arm} batch {offset}, {len(batch)} slices', flush=True)
            with torch.inference_mode():
                rows = self.model.generate(
                    **tokens, do_sample=True, top_k=0, temperature=config.temperature, top_p=config.top_p,
                    repetition_penalty=1., max_new_tokens=config.max_new_tokens, use_cache=True,
                    eos_token_id=EOS, pad_token_id=EOS, forced_eos_token_id=None,
                    logits_processor=[processor])[:, width:].tolist()
            if self.guard is not None:
                self.guard.end()
            for item, grammar, ids, token_fallbacks in zip(batch, grammars, rows, processor.fallbacks, strict=True):
                end = ids.index(EOS) if EOS in ids else len(ids)
                valid_eos = end < len(ids) and all(token == EOS for token in ids[end:])
                raw = b''.join(self.vocab.data[token] for token in ids[:end]).decode('utf-8', errors='replace')
                valid = valid_eos and grammar.accepts(raw)
                if item.spans is None:
                    # Historical inference uses tokenizer.decode(...).strip().
                    raw = self.tokenizer.decode(ids[:end], skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False).strip()
                    valid = valid_eos and plain(raw) == plain(item.text)
                if valid:
                    text, restored = restore_mid_period_if_overlong(item, raw, config.restore_max_sentence, grammar)
                    valid = item.spans is None or grammar.accepts(text)
                if not valid:
                    text, restored = item.text, []
                before, after = (punctuation_runs(value, '。，') for value in (grammar.prepared, text))
                changed_sites = sum(''.join(grammar.prepared[i] for i in before.get(k, [])) !=
                                    ''.join(text[i] for i in after.get(k, [])) for k in before.keys() | after.keys())
                results.append(dict(text=text, fallback=None if valid else 'incomplete_or_invalid_decode',
                                    token_fallbacks=token_fallbacks, restores=restored,
                                    extra_frozen_chars=grammar.extra_frozen_chars,
                                    changed_sites=changed_sites if valid else 0,
                                    baseline_sites=grammar.baseline_sites, editable_sites=grammar.editable_sites))
        return results


def alignment(text, symbol, mask):
    import unicodedata

    letters, points = [], {}
    for index, char in enumerate(text):
        if char == symbol and not mask[index]:
            points.setdefault(len(letters), []).append(index)
        if not char.isspace() and not unicodedata.category(char).startswith('P'):
            letters.append(char)
    return letters, points


def restore_mid_period_if_overlong(item, text, maximum, grammar):
    import re
    from .dialogue import protected_mask

    if item.spans is None:
        source_mask = protected_mask(len(item.text), scan_dialogue(item.text).protected_spans)
        output_mask = protected_mask(len(text), scan_dialogue(text).protected_spans)
    else:
        source_mask = protected_mask(len(item.text), item.spans)
        # Only these two punctuation marks vary within the byte grammar. Their
        # positions in the remaining character stream survive normalization and
        # sampling within the prepared slice, including partial quotations.
        prepared_runs = punctuation_runs(grammar.prepared, '。，')
        output_runs = punctuation_runs(text, '。，')
        output_mask = [False] * len(text)
        for key, indices in prepared_runs.items():
            if any(grammar.prepared_mask[i] or not grammar.units[i][1] for i in indices):
                for index in output_runs.get(key, []):
                    output_mask[index] = True
    before, stops = alignment(item.text, '。', source_mask)
    after, commas = alignment(text, '，', output_mask)
    if before != after:
        return text, []
    allowed = {indices[0] for key, indices in commas.items() if key in stops and len(indices) == len(stops[key]) == 1}
    result, restored = list(text), []
    for sentence in re.finditer(r'[^。！？]+', text):
        pending = [[i for i in range(*sentence.span()) if not text[i].isspace()]]
        while pending:
            span = pending.pop()
            if len(span) <= maximum:
                continue
            candidates = []
            for j, i in enumerate(span):
                if i not in allowed or not 0 < j < len(span) - 1:
                    continue
                position = (j + .5) / len(span)
                subject = re.match(r'\s*(?:她|他|母亲|父亲|姨|我|你|那人|老人|周宁|沈玉梅|陆慧芳|[\u4e00-\u9fff]{2,3}(?:把|走|站|起身|转身))', text[i + 1:])
                candidates.append((not .40 <= position <= .65, abs(2*j + 1 - len(span)), not subject, j))
            if candidates:
                j = min(candidates)[-1]
                result[span[j]] = '。'
                restored.append(span[j])
                pending.extend((span[:j], span[j + 1:]))
    return ''.join(result), sorted(restored)


def rewrite_text(source, decoder, config=CharLockConfig()):
    scan = scan_dialogue(source)
    audit = dict(protected_spans=scan.protected_spans, quote_errors=scan.errors, fallback=None,
                 protected_coverage=scan.protected_chars / len(source) if source else 0,
                 character_order_exact=True)
    if config.hard_lock and not scan.valid:
        return source, {**audit, 'fallback': 'quote_mismatch', 'dialogue_exact_match': True}
    if not source or source.isspace():
        return source, {**audit, 'dialogue_exact_match': True}
    slices = []
    start = 0
    while start < len(source):
        end = min(start + config.slice_chars, len(source))
        if end < len(source):
            boundary = source.rfind('\n', start + 1, end)
            if boundary == -1:
                boundary = max(source.rfind(mark, start + 1, end) for mark in '。！？')
            if boundary != -1:
                end = boundary + 1
        spans = project(scan.protected_spans, start, end) if config.hard_lock else None
        slices.append(Slice(source[start:end], spans))
        start = end
    records = decoder.decode(slices, config, 'rewrite')
    output = ''.join(record['text'] for record in records)
    audit['slices'] = [{key: value for key, value in record.items() if key != 'text'} for record in records]
    dialogue_intact = dialogue_exact_match(source, output)
    character_order_exact = plain(source) == plain(output)
    if (any(record['fallback'] for record in records) or not character_order_exact
            or (config.hard_lock and not dialogue_intact)):
        return source, {**audit, 'fallback': 'slice_or_document_validation_failed', 'dialogue_exact_match': True,
                        'rejected_dialogue_exact_match': dialogue_intact,
                        'rejected_character_order_exact': character_order_exact}
    audit['dialogue_exact_match'] = dialogue_intact
    baseline = sum(record['baseline_sites'] for record in records)
    editable = sum(record['editable_sites'] for record in records)
    audit.update(baseline_editable_sites=baseline, editable_sites=editable, editable_reduction=baseline-editable,
                 editable_reduction_rate=(baseline-editable) / baseline if baseline else 0,
                 extra_frozen_chars=sum(record['extra_frozen_chars'] for record in records),
                 edit_rate=sum(record['changed_sites'] for record in records) / editable if editable else 0)
    return output, audit
