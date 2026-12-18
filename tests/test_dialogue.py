import unittest

from charlock.constraints import CharLockConfig, Grammar
from charlock.dialogue import dialogue_exact_match, protected_texts, restore_dialogue, scan_dialogue
from charlock.pipeline import Slice, project, restore_mid_period_if_overlong, rewrite_text


class DialogueTest(unittest.TestCase):
    def test_boundaries(self):
        samples = [
            ('甲“乙”丙', '“乙”'),
            ('“外层「里层『里‘内层’』」结束”', '“外层「里层『里‘内层’』」结束”'),
            ('独立‘原稿’。', '‘原稿’'),
            ('他说“ 甲——乙……\r\n\n 丙；,. ”。', '“ 甲——乙……\r\n\n 丙；,. ”'),
            (r'"ascii \"quote\"" end', r'"ascii \"quote\""'),
            ("it's a word and '独白'", "'独白'"),
        ]
        for text, expected in samples:
            with self.subTest(text=text):
                scan = scan_dialogue(text)
                self.assertFalse(scan.errors)
                self.assertEqual(protected_texts(text, scan), [expected])

    def test_unclosed_freezes_tail(self):
        source = '她想。然后说“ 未闭合‘另一层——……\r\n '
        scan = scan_dialogue(source)
        self.assertTrue(scan.valid)
        self.assertEqual(len(scan.unmatched_openers), 2)
        grammar = Grammar(source, CharLockConfig(), scan.protected_spans)
        self.assertTrue(grammar.prepared.endswith(source[source.index('“'):]))
        self.assertFalse(grammar.accepts(grammar.prepared.rstrip()))

    def test_mismatch_returns_original_without_decoder(self):
        for source in ('孤立”', '“错」', '“「交叉”」', '\"「交叉\"」'):
            with self.subTest(source=source):
                output, audit = rewrite_text(source, None)
                self.assertEqual(output, source)
                self.assertEqual(audit['fallback'], 'quote_mismatch')

    def test_two_slices_share_original_quote_state(self):
        source = '他走。她说“甲——\n\n乙，丙……”，她走。'
        split = source.index('乙')
        spans = scan_dialogue(source).protected_spans
        for start, end in ((0, split), (split, len(source))):
            local = source[start:end]
            grammar = Grammar(local, CharLockConfig(), project(spans, start, end))
            frozen = '甲——' if start == 0 else '乙，丙……'
            self.assertIn(frozen, grammar.prepared)
            self.assertFalse(grammar.accepts(grammar.prepared.replace(frozen, frozen[:-1])))

    def test_token_boundary_expansion_freezes_narrative_char(self):
        from types import SimpleNamespace

        def tokenizer(text, **kwargs):
            return SimpleNamespace(offset_mapping=[(1, 4)])

        text = '甲—“乙”'
        grammar = Grammar(text, CharLockConfig(), scan_dialogue(text).protected_spans, tokenizer)
        self.assertEqual(grammar.extra_frozen_chars, 1)
        self.assertTrue(grammar.accepts(text))
        self.assertFalse(grammar.accepts(text.replace('—', '，')))

    def test_posthoc_control(self):
        source = '甲“原始——对白……”乙“第二句”丙'
        restored, audit = restore_dialogue(source, '甲“改写”乙“也改写”丙')
        self.assertEqual(restored, source)
        self.assertTrue(audit['dialogue_exact_match'])
        self.assertTrue(dialogue_exact_match(source, restored))

    def test_restore_overlong_never_edits_partial_quote(self):
        source = '乙，丙，丁”戊戊戊。己己己。'
        protected = ((0, source.index('”') + 1),)
        item = Slice(source, protected)
        grammar = Grammar(source, CharLockConfig(), protected)
        generated = source.replace('戊。', '戊，')
        self.assertTrue(grammar.accepts(generated))
        result, restored = restore_mid_period_if_overlong(item, generated, 6, grammar)
        self.assertEqual(result, source)
        self.assertEqual(restored, [source.index('。')])
