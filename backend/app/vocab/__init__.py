"""单词背诵模块：人教版词库 + 搭配短语 + 语音判定 + 多邻国闯关状态机与错题本。"""

from app.vocab.bank import VocabBank, VocabMistakeStore, mask_word_in_phrase, parse_vocab_entry
from app.vocab.matcher import match_spoken_word
from app.vocab.session import VocabController

__all__ = [
    "VocabBank",
    "VocabMistakeStore",
    "VocabController",
    "mask_word_in_phrase",
    "parse_vocab_entry",
    "match_spoken_word",
]
