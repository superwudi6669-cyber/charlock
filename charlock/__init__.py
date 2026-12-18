"""Dialogue-preserving punctuation editing for Chinese narrative text."""
from .constraints import CharLockConfig
from .dialogue import DialogueScan, dialogue_exact_match, scan_dialogue
from .pipeline import rewrite_text

__all__ = ['CharLockConfig', 'DialogueScan', 'dialogue_exact_match', 'scan_dialogue', 'rewrite_text']
