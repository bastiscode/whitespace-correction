from typing import Any

import numpy as np

# order defines the token ids, duplicates are ignored
_CHARS = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    "\"\"!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~\"\" "
)
UNK = "<unk>"


class Tokenizer:
    """
    Tokenizes a sequence of characters (grapheme clusters) into token ids,
    adding the configured prefix and suffix tokens.
    """

    def __init__(self, num_regular_tokens: int, special: dict[str, Any], unk: str | None = None):
        tokens = list(special["tokens"])
        if unk is not None:
            tokens.append(unk)
        # remove duplicates but keep the order, it defines the ids
        tokens = list(dict.fromkeys(tokens))
        self.special_vocab = {
            token: num_regular_tokens + i
            for i, token in enumerate(tokens)
        }
        assert special["pad"] in self.special_vocab, "pad token not in special tokens"
        self.prefix_token_ids = [self.special_vocab[t] for t in special.get("prefix", [])]
        self.suffix_token_ids = [self.special_vocab[t] for t in special.get("suffix", [])]
        self.pad_token_id = self.special_vocab[special["pad"]]
        self.vocab_size = num_regular_tokens + len(self.special_vocab)

    @property
    def num_prefix_tokens(self) -> int:
        return len(self.prefix_token_ids)

    @property
    def num_suffix_tokens(self) -> int:
        return len(self.suffix_token_ids)

    def tokenize(self, chars: list[str]) -> list[int]:
        raise NotImplementedError

    @staticmethod
    def from_config(cfg: dict[str, Any]) -> "Tokenizer":
        if "language" in cfg:
            raise ValueError("tokenizers with language tokens are not supported")
        tokenize_cfg = cfg["tokenize"]
        if not tokenize_cfg.get("use_graphemes", True):
            raise ValueError("only tokenizers using grapheme clusters are supported")
        tokenizer_type = tokenize_cfg["type"]
        if tokenizer_type == "character":
            return CharTokenizer(cfg["special"])
        elif tokenizer_type == "byte":
            if tokenize_cfg.get("pad_to_multiple_of") is not None:
                raise ValueError("pad_to_multiple_of is not supported for byte tokenizers")
            return ByteTokenizer(
                cfg["special"],
                tokenize_cfg["groups"],
                tokenize_cfg.get("aggregation", "mean")
            )
        else:
            raise ValueError(f"unsupported tokenizer type {tokenizer_type}")


class CharTokenizer(Tokenizer):
    def __init__(self, special: dict[str, Any]):
        self.vocab = {c: i for i, c in enumerate(dict.fromkeys(_CHARS))}
        self.reverse_vocab = {i: c for c, i in self.vocab.items()}
        super().__init__(len(self.vocab), special, UNK)
        self.unk_token_id = self.special_vocab[UNK]

    def tokenize(self, chars: list[str]) -> list[int]:
        # characters made up of multiple code points are unknown,
        # because the vocabulary only contains single code points
        return (
            self.prefix_token_ids
            + [self.vocab.get(c, self.unk_token_id) for c in chars]
            + self.suffix_token_ids
        )

    def de_tokenize(self, token_ids: list[int]) -> str:
        # special tokens are ignored
        return "".join(
            self.reverse_vocab[token_id]
            for token_id in token_ids
            if token_id in self.reverse_vocab
        )


class ByteTokenizer(Tokenizer):
    """
    Tokenizes characters into their utf8 bytes. Also returns which group each
    byte belongs to and its weight within the group, so the model can
    aggregate byte representations into character representations.
    """

    def __init__(self, special: dict[str, Any], groups: str, aggregation: str):
        super().__init__(256, special)
        assert groups in {"bytes", "code_points"}, f"unknown byte groups {groups}"
        assert aggregation in {"mean", "sum"}, f"unknown group aggregation {aggregation}"
        self.groups = groups
        self.aggregation = aggregation
        self.group_name = "byte_groups" if groups == "bytes" else "code_point_groups"

    def _char_weights(self, char: str) -> list[np.float32]:
        if self.aggregation == "sum":
            return [np.float32(1.0)] * len(char.encode("utf8"))
        elif self.groups == "bytes":
            num_bytes = len(char.encode("utf8"))
            return [np.float32(1.0) / np.float32(num_bytes)] * num_bytes
        # mean over code points of mean over their bytes,
        # computed in float32 like the original implementation
        code_point_weight = np.float32(1.0) / np.float32(len(char))
        weights = []
        for code_point in char:
            num_bytes = len(code_point.encode("utf8"))
            weights.extend([np.float32(1.0) / np.float32(num_bytes) * code_point_weight] * num_bytes)
        return weights

    def tokenize(self, chars: list[str]) -> list[int]:
        return (
            self.prefix_token_ids
            + list("".join(chars).encode("utf8"))
            + self.suffix_token_ids
        )

    def groups_and_weights(self, chars: list[str]) -> tuple[list[int], list[np.float32]]:
        """
        Returns the group index and the group weight for every token
        returned by tokenize(chars). Every character and every special token
        is its own group.
        """
        group_indices = list(range(self.num_prefix_tokens))
        weights = [np.float32(1.0)] * self.num_prefix_tokens
        for i, char in enumerate(chars):
            char_weights = self._char_weights(char)
            group_indices.extend([self.num_prefix_tokens + i] * len(char_weights))
            weights.extend(char_weights)
        num_groups = self.num_prefix_tokens + len(chars)
        group_indices.extend(range(num_groups, num_groups + self.num_suffix_tokens))
        weights.extend([np.float32(1.0)] * self.num_suffix_tokens)
        return group_indices, weights
