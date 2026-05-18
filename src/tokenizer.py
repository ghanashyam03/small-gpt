import json
from collections import Counter


class CharTokenizer:
    def __init__(self, vocab=None, unk_token='<unk>'):
        self.unk_token = unk_token
        if vocab:
            self.itos = list(vocab)
            self.stoi = {s: i for i, s in enumerate(self.itos)}
        else:
            self.itos = []
            self.stoi = {}

    def build(self, text: str):
        chars = sorted(set(text))
        self.itos = [self.unk_token] + chars
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    def encode(self, text: str):
        return [self.stoi.get(ch, 0) for ch in text]

    def decode(self, ids):
        return ''.join(self.itos[i] if 0 <= i < len(self.itos) else self.unk_token for i in ids)

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.itos, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, 'r', encoding='utf-8') as f:
            itos = json.load(f)
        tok = cls(vocab=itos)
        return tok

    @classmethod
    def load_or_build(cls, path, source_path=None):
        try:
            return cls.load(path)
        except FileNotFoundError:
            if source_path is None:
                raise
            tokenizer = build_tokenizer_from_file(source_path, vocab_out=path)
            return tokenizer

    @property
    def vocab_size(self):
        return len(self.itos)


def build_tokenizer_from_file(path, vocab_out=None):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    tok = CharTokenizer()
    tok.build(text)
    if vocab_out:
        tok.save(vocab_out)
    return tok
