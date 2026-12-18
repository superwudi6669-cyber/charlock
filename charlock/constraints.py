"""UTF-8 grammar migrated from the TASK-001 C1 decoder."""
from dataclasses import asdict, dataclass
from itertools import accumulate
import re
import unicodedata

from .dialogue import QUOTES, protected_mask


@dataclass(frozen=True)
class CharLockConfig:
    adapter: str | None = None
    base_model: str = "Qwen/Qwen3-8B-Base"
    revision: str = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
    style: str = "C1"
    temperature: float = 0.45
    top_p: float = 0.90
    seed: int = 3128
    period_bias: float = -1.2
    comma_bias: float = -0.5
    batch_size: int = 25
    slice_chars: int = 650
    max_new_tokens: int = 1100
    restore_max_sentence: int = 135
    hard_lock: bool = True

    def to_dict(self):
        return asdict(self)


EOS = 151643


def plain(text):
    return "".join(char for char in text if not char.isspace() and not unicodedata.category(char).startswith("P"))


def normalize(text):
    """Preserve the historical normalization for unlocked G2 replay."""
    text = re.sub(r'“([沙咔嗒砰哗啪咯吱响]+)(?:——|……)\1(?:——|……)”，?(?=的声)', r'“\1，\1”', text)
    text = re.sub(r'([说问喊答道应])“([^“”\n]+?)”([，。]?)',
                  lambda match: match[1] + '：“' + match[2].rstrip('—…')
                  + ('' if match[2][-1] in '。！？' else '。') + '”'
                  if not match[2].endswith('，') else match[0], text)
    text = re.sub(r'([，：。！？]|^|\n)“([^“”\n]+?)[—…]+”', r'\1“\2。”', text)
    text = re.sub(r'[—…；]+(?=\n|$)', '。', text)
    text = re.sub(r'[—…；]+(?=”)', '。', text)
    text = re.sub(r'[—…；]+(?=[，。！？])', '', text)
    text = re.sub(r'[—…；]+', '，', text)
    text = text.replace('“，', '“').replace('。，', '。').replace('，。', '。')
    if text and text[-1] not in '”！？。：':
        text += '。'
    return text


def normalize_locked(text, locked):
    """Return prepared text, a prepared-to-source map and the projected mask."""
    positions = list(range(len(text)))

    def substitute(pattern, replacement):
        nonlocal text, positions
        parts, mapped = [], []
        cursor = 0
        for match in re.finditer(pattern, text):
            start, end = match.span()
            if any(locked[index] for index in positions[start:end]):
                continue
            value = replacement(match) if callable(replacement) else replacement
            parts.extend((text[cursor:start], value))
            mapped.extend(positions[cursor:start])
            if value:
                mapped.extend([positions[start]] * len(value))
            cursor = end
        text = "".join(parts) + text[cursor:]
        positions = mapped + positions[cursor:]

    # Preserve the narration-only portion of the historical speech normalization.
    substitute(r'[说问喊答道应](?=“[^“”\n]+(?<!，)”)', lambda match: match[0] + '：')
    substitute(r'[—…；]+(?=\n|$)', '。')
    substitute(r'[—…；]+(?=”)', '。')
    substitute(r'[—…；]+(?=[，。！？])', '')
    substitute(r'[—…；]+', '，')
    substitute('。，', '。')
    substitute('，。', '。')
    if text and text[-1] not in QUOTES | set('！？。：') and not locked[-1]:
        text += '。'
        positions.append(len(locked))
    return text, positions, [index < len(locked) and locked[index] for index in positions]


def units(text, locked=None):
    inside = False
    for index, char in enumerate(text):
        previous = text[index - 1] if index else ''
        following = text[index + 1:index + 2]
        if char == '“':
            inside = True
        if char == '”':
            inside = False
        boundaries = {'“', '”', '\n'} if locked is None else QUOTES | {'\n', '\r'}
        protected = inside if locked is None else locked[index]
        editable = not protected and previous not in boundaries and following not in boundaries and bool(following)
        if char == '，' and previous in '上下' and text.startswith(('礼拜', '星期', '周'), index + 1):
            editable = False
        if editable and char in '。，':
            yield (('。', '，') if char == '。' else ('，', '', '。')), True
        else:
            yield (char,), False


def expand_tokens(text, locked, tokenizer):
    if tokenizer is None or not any(locked):
        return locked
    expanded = locked.copy()
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    for start, end in offsets:
        if any(locked[start:end]):
            expanded[start:end] = [True] * (end - start)
    return expanded


class Grammar:
    def __init__(self, source, config, spans=None, tokenizer=None):
        self.target_chars = plain(source)
        self.para_end_offsets = set(accumulate(len(plain(p)) for p in source.split('\n\n')))
        baseline = list(units(normalize(source)))
        self.baseline_sites = sum(editable for _, editable in baseline)
        self.extra_frozen_chars = 0
        self.prepared = normalize(source)
        self.prepared_mask = None
        if spans is None:
            self.units = baseline
        else:
            original_mask = protected_mask(len(source), spans)
            mask = expand_tokens(source, original_mask, tokenizer)
            while True:
                self.prepared, mapping, prepared_mask = normalize_locked(source, mask)
                expanded = expand_tokens(self.prepared, prepared_mask, tokenizer)
                extra = {mapping[i] for i, on in enumerate(expanded)
                         if on and not prepared_mask[i] and mapping[i] < len(source)}
                if not extra:
                    self.units = list(units(self.prepared, expanded))
                    self.prepared_mask = expanded
                    break
                for index in extra:
                    mask[index] = True
            self.extra_frozen_chars = sum(mask) - sum(original_mask)
        self.editable_sites = sum(editable for _, editable in self.units)
        if plain(self.prepared) != self.target_chars:
            raise ValueError('Character normalization changed content')
        penalties = {'。': config.period_bias, '，': config.comma_bias}
        self.edges = [{}]
        self.fallback = [b'']
        self.start = 0
        for options, editable in reversed(self.units):
            tail = self.start
            node = dict(self.edges[tail]) if '' in options else {}
            for char in options:
                if not char:
                    continue
                piece = char.encode()
                current = node
                for index, byte in enumerate(piece[:-1]):
                    if byte not in current:
                        current[byte] = (len(self.edges), 0.)
                        self.edges.append({})
                        self.fallback.append(piece[index + 1:])
                    current = self.edges[current[byte][0]]
                penalty = penalties.get(char, 0.) if editable else 0.
                current[piece[-1]] = (tail, penalty)
            self.start = len(self.edges)
            self.edges.append(node)
            self.fallback.append(self.fallback[tail] if '' in options else options[0].encode())

    def walk(self, position, piece):
        penalty = 0.
        for byte in piece:
            edge = self.edges[position].get(byte)
            if edge is None:
                return None
            position, score = edge
            penalty += score
        return position, penalty

    def accepts(self, text):
        result = self.walk(self.start, text.encode())
        return result is not None and result[0] == 0


class ByteVocab:
    def __init__(self, tokenizer):
        from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

        inverse = {char: byte for byte, char in bytes_to_unicode().items()}
        vocabulary = tokenizer.get_vocab()
        self.data = [b''] * (max(vocabulary.values()) + 1)
        special = set(tokenizer.all_special_ids)
        for token, index in vocabulary.items():
            if index not in special and all(char in inverse for char in token):
                self.data[index] = bytes(inverse[char] for char in token)
        self.ids = {piece: index for index, piece in enumerate(self.data) if piece}
        if not all(bytes([byte]) in self.ids for byte in range(256)):
            raise ValueError('Tokenizer is missing byte fallback tokens')

    def shortest(self, piece):
        for length in range(len(piece), 0, -1):
            if piece[:length] in self.ids:
                return self.ids[piece[:length]]
        raise ValueError('No byte fallback')


class CharLockedLogitsProcessor:
    def __init__(self, vocab, grammars, prompt_width):
        self.vocab = vocab
        self.grammars = grammars
        self.positions = [grammar.start for grammar in grammars]
        self.width = prompt_width
        self.fallbacks = [0] * len(grammars)
        self.transitions = [{} for _ in grammars]

    def __call__(self, input_ids, scores):
        import torch

        if input_ids.shape[1] not in (self.width, self.width + 1):
            raise ValueError('Nonsequential token stream')
        ids = scores.topk(64, dim=-1).indices
        rows = torch.cat([input_ids[:, -1:], ids], dim=1).tolist()
        allowed, biases, indices = [], [], []
        for index, (grammar, row) in enumerate(zip(self.grammars, rows, strict=True)):
            if input_ids.shape[1] > self.width:
                self.positions[index] = self.transitions[index][row[0]]
            position = self.positions[index]
            choices = {}
            if position == 0:
                choices[EOS] = (0, 0.)
            else:
                start = grammar.edges[position]
                for token in row[1:]:
                    if token >= len(self.vocab.data):
                        continue
                    piece = self.vocab.data[token]
                    if piece and piece[0] in start:
                        result = grammar.walk(position, piece)
                        if result is not None:
                            choices[token] = result
                if not choices:
                    token = self.vocab.shortest(grammar.fallback[position])
                    choices[token] = grammar.walk(position, self.vocab.data[token])
                    self.fallbacks[index] += 1
            self.transitions[index] = {token: state for token, (state, _) in choices.items()}
            for token, (_, bias) in choices.items():
                indices.append(index)
                allowed.append(token)
                biases.append(bias)
        self.width = input_ids.shape[1]
        output = torch.full_like(scores, -torch.inf)
        row_indices = torch.tensor(indices, device=scores.device)
        token_indices = torch.tensor(allowed, device=scores.device)
        output[row_indices, token_indices] = scores[row_indices, token_indices] + torch.tensor(
            biases, dtype=scores.dtype, device=scores.device)
        return output
