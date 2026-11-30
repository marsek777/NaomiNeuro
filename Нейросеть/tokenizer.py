import os
import json
import regex as re
from collections import Counter

PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w\d]+|\s+(?!\S)|\s+""")


class BPETokenizer:
    def __init__(self):
        self.merges = {}
        self.vocab = {}
        self.inv_vocab = {}
        self.vocab_size = 0

    def _get_pairs(self, word):
        pairs = set()
        prev = word[0]
        for char in word[1:]:
            pairs.add((prev, char))
            prev = char
        return pairs

    def _merge_vocab(self, pair, v_in):
        v_out = {}
        bigram = re.escape(" ".join(pair))
        p = re.compile(r"(?<!\S)" + bigram + r"(?!\S)")
        for word in v_in:
            w_out = p.sub("".join(pair), word)
            v_out[w_out] = v_in[word]
        return v_out

    def train(self, data, vocab_size=4096, verbose=False):
        text = data
        tokens = re.findall(PAT, text)
        vocab_freq = Counter(tokens)

        word_freqs = {}
        for word, freq in vocab_freq.items():
            w = " ".join(list(word))
            word_freqs[w] = freq

        merges = {}
        base_vocab = set()
        for word in word_freqs:
            for ch in word.split(" "):
                base_vocab.add(ch)

        num_merges = vocab_size - len(base_vocab)
        for i in range(num_merges):
            pairs = Counter()
            for word, freq in word_freqs.items():
                chars = word.split(" ")
                for j in range(len(chars) - 1):
                    pairs[(chars[j], chars[j + 1])] += freq
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            word_freqs = self._merge_vocab(best, word_freqs)
            merges[best] = i
            if verbose and i % 100 == 0:
                print(f"Merge {i}/{num_merges}: {best}")

        self.merges = merges
        vocab = {ch: i for i, ch in enumerate(sorted(base_vocab))}
        for pair in merges:
            new_token = "".join(pair)
            if new_token not in vocab:
                vocab[new_token] = len(vocab)
        vocab["<PAD>"] = len(vocab)
        vocab["<BOS>"] = len(vocab)
        vocab["<EOS>"] = len(vocab)
        vocab["<UNK>"] = len(vocab)
        self.vocab = vocab
        self.inv_vocab = {v: k for k, v in vocab.items()}
        self.vocab_size = len(vocab)

    def encode(self, text):
        tokens = re.findall(PAT, text)
        ids = []
        for token in tokens:
            chars = list(token)
            while len(chars) >= 2:
                pairs = [(chars[i], chars[i + 1]) for i in range(len(chars) - 1)]
                valid = [(p, self.merges[p]) for p in pairs if p in self.merges]
                if not valid:
                    break
                best = min(valid, key=lambda x: x[1])[0]
                new_chars = []
                i = 0
                while i < len(chars):
                    if i < len(chars) - 1 and (chars[i], chars[i + 1]) == best:
                        new_chars.append(chars[i] + chars[i + 1])
                        i += 2
                    else:
                        new_chars.append(chars[i])
                        i += 1
                chars = new_chars
            for ch in chars:
                ids.append(self.vocab.get(ch, self.vocab.get("<UNK>", 0)))
        return ids

    def decode(self, ids):
        tokens = [self.inv_vocab.get(i, "<UNK>") for i in ids]
        text = "".join(tokens)
        return text

    def save(self, path):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        data = {
            "merges": {f"{k[0]}||{k[1]}": v for k, v in self.merges.items()},
            "vocab": self.vocab,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def load(self, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.merges = {tuple(k.split("||")): v for k, v in data["merges"].items()}
        self.vocab = data["vocab"]
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        self.vocab_size = len(self.vocab)
