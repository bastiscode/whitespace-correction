import copy
import math
from typing import Any

import torch
from torch import nn

from whitespace_correction.tokenization import Tokenizer


def _activation(name: str) -> nn.Module:
    if name == "gelu":
        return nn.GELU()
    elif name == "gelu_approximate":
        return nn.GELU(approximate="tanh")
    elif name == "relu":
        return nn.ReLU()
    raise ValueError(f"unknown activation {name}")


class TokenEmbedding(nn.Module):
    def __init__(self, embedding_dim: int, num_embeddings: int, padding_idx: int, scale_embeddings: bool):
        super().__init__()
        self.emb = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.scale = math.sqrt(embedding_dim) if scale_embeddings else 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.emb(x) * self.scale


class SinusoidalPositionalEmbedding(nn.Module):
    pos_emb: torch.Tensor

    def __init__(self, embedding_dim: int, num_embeddings: int):
        super().__init__()
        pe = torch.zeros(num_embeddings, embedding_dim, dtype=torch.float)
        position = torch.arange(0, num_embeddings, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2, dtype=torch.float)
            * -(math.log(10_000.0) / embedding_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pos_emb", pe)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        pos_emb = torch.index_select(self.pos_emb, 0, positions.reshape(-1))
        return pos_emb.view((*positions.shape, -1))


class PositionalEmbedding(nn.Module):
    def __init__(self, embedding_dim: int, max_length: int):
        super().__init__()
        self.pos_embedding = SinusoidalPositionalEmbedding(embedding_dim, max_length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(x.shape[1], device=x.device).expand(x.shape[0], -1)
        return self.pos_embedding(positions)


class StandardEmbedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        pad_token_id: int,
        dropout: float,
        max_length: int,
        positional_embeddings: str = "sinusoidal",
        mode: str = "add_norm",
        scale_embeddings: bool = False,
    ):
        super().__init__()
        if positional_embeddings != "sinusoidal":
            raise ValueError(f"unsupported positional embeddings {positional_embeddings}")
        if mode not in {"add", "add_norm"}:
            raise ValueError(f"unsupported embedding mode {mode}")
        self.embedding = TokenEmbedding(embedding_dim, num_embeddings, pad_token_id, scale_embeddings)
        self.pos_embedding = PositionalEmbedding(embedding_dim, max_length)
        if mode == "add_norm":
            self.norm = nn.LayerNorm(embedding_dim)
        self.mode = mode
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        emb = self.embedding(x)
        pos_emb = self.pos_embedding(emb)
        emb = emb + pos_emb
        if self.mode == "add_norm":
            emb = self.norm(emb)
        return self.drop(emb), pos_emb, kwargs


def _embedding_from_config(cfg: dict[str, Any], tokenizer: Tokenizer) -> StandardEmbedding:
    cfg = copy.deepcopy(cfg)
    emb_type = cfg.pop("type")
    if emb_type != "standard":
        raise ValueError(f"unsupported embedding type {emb_type}")
    return StandardEmbedding(
        num_embeddings=tokenizer.vocab_size,
        pad_token_id=tokenizer.pad_token_id,
        **cfg
    )


class Grouping(nn.Module):
    """
    Aggregates features of groups of tokens, e.g. the bytes of a character,
    into a single feature per group.
    """

    def __init__(self, group_name: str, group_lengths: str, group_padding_mask: str):
        super().__init__()
        self.group_name = group_name
        self.group_lengths = group_lengths
        self.group_padding_mask = group_padding_mask

    def forward(self, feats: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        (indices, values, size, lengths), padding_mask = kwargs[self.group_name]
        weights = torch.sparse_coo_tensor(indices, values, size, device=feats.device)
        kwargs[self.group_lengths] = lengths
        kwargs[self.group_padding_mask] = padding_mask
        with torch.autocast(device_type=feats.device.type, enabled=False):
            return torch.bmm(weights.float(), feats.float()), kwargs


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        add_pos: bool,
        dim_feedforward: int,
        dropout: float,
        activation: str
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _activation(activation)
        self.add_pos = add_pos

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor | None,
        padding_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.norm1(x + self._sa_block(x, pos, padding_mask, attn_mask))
        return self.norm2(x + self._ff_block(x))

    def _sa_block(
        self,
        x: torch.Tensor,
        pos: torch.Tensor | None,
        padding_mask: torch.Tensor | None,
        attn_mask: torch.Tensor | None
    ) -> torch.Tensor:
        q = x + pos if self.add_pos and pos is not None else x
        x = self.self_attn(
            q,
            q,
            x,
            key_padding_mask=padding_mask,
            attn_mask=attn_mask,
            need_weights=True,
            average_attn_weights=False
        )[0]
        return self.dropout1(x)

    def _ff_block(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        dim: int,
        num_layers: int,
        heads: int,
        ffw_dim: int,
        dropout: float,
        with_pos: str | None = None,
        activation: str = "gelu",
        share_parameters: bool = False,
        padding_mask: str = "padding_mask",
    ):
        super().__init__()
        if with_pos not in {None, "attention"}:
            raise ValueError(f"unsupported with_pos {with_pos}")
        self.num_layers = num_layers
        self.share_parameters = share_parameters
        self.padding_mask = padding_mask
        self.transformer = nn.ModuleList(
            TransformerEncoderLayer(dim, heads, with_pos == "attention", ffw_dim, dropout, activation)
            for _ in range(1 if share_parameters else num_layers)
        )

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor | None = None,
        **kwargs: Any
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        padding_mask = kwargs[self.padding_mask]
        for i in range(self.num_layers):
            x = self.transformer[0 if self.share_parameters else i](x, pos, padding_mask=padding_mask)
        return x, kwargs


class GroupingEncoder(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        group_first: bool = True,
        group_aggregation: str = "mean",
        group_name: str = "groups",
        group_lengths: str = "group_lengths",
        group_padding_mask: str = "group_padding_mask"
    ):
        super().__init__()
        # the aggregation itself is done by the weights coming from the tokenizer
        if group_aggregation not in {"mean", "sum"}:
            raise ValueError(f"unsupported group aggregation {group_aggregation}")
        self.encoder = encoder
        self.grouping = Grouping(group_name, group_lengths, group_padding_mask)
        self.group_first = group_first

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor | None = None,
        **kwargs: Any
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if self.group_first:
            if pos is not None:
                pos, _ = self.grouping(pos, **kwargs)
            x, kwargs = self.grouping(x, **kwargs)
        x, kwargs = self.encoder(x, pos=pos, **kwargs)
        if not self.group_first:
            x, kwargs = self.grouping(x, **kwargs)
        return x, kwargs


def _encoder_from_config(cfg: dict[str, Any]) -> nn.Module:
    cfg = copy.deepcopy(cfg)
    enc_type = cfg.pop("type")
    if enc_type == "transformer":
        return TransformerEncoder(**cfg)
    elif enc_type == "grouping":
        encoder = _encoder_from_config(cfg.pop("encoder"))
        return GroupingEncoder(encoder, **cfg)
    raise ValueError(f"unsupported encoder type {enc_type}")


class TransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        add_pos: bool,
        memories: list[str],
        dim_feedforward: int,
        dropout: float,
        activation: str
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.memories = memories
        self.memory_attns = nn.ModuleDict({
            memory: nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            for memory in memories
        })
        self.memory_norms = nn.ModuleDict({memory: nn.LayerNorm(d_model) for memory in memories})
        self.memory_dropouts = nn.ModuleDict({memory: nn.Dropout(dropout) for memory in memories})
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _activation(activation)
        self.add_pos = add_pos

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor | None,
        padding_mask: torch.Tensor,
        attn_mask: torch.Tensor,
        memories: dict[str, torch.Tensor],
        memory_padding_masks: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        q = x + pos if self.add_pos and pos is not None else x
        sa = self.self_attn(
            q,
            q,
            x,
            key_padding_mask=padding_mask,
            attn_mask=attn_mask,
            need_weights=True,
            average_attn_weights=False
        )[0]
        x = self.norm1(x + self.dropout1(sa))
        for memory in self.memories:
            mem = self.memory_attns[memory](
                x,
                memories[memory],
                memories[memory],
                key_padding_mask=memory_padding_masks[memory],
                need_weights=True,
                average_attn_weights=False
            )[0]
            x = self.memory_norms[memory](x + self.memory_dropouts[memory](mem))
        ff = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.norm2(x + self.dropout2(ff))


class TransformerDecoder(nn.Module):
    def __init__(
        self,
        dim: int,
        num_layers: int,
        heads: int,
        ffw_dim: int,
        dropout: float,
        with_pos: str | None = None,
        memories: list[str] | None = None,
        activation: str = "gelu",
        share_parameters: bool = False,
    ):
        super().__init__()
        if with_pos not in {None, "attention"}:
            raise ValueError(f"unsupported with_pos {with_pos}")
        self.num_layers = num_layers
        self.share_parameters = share_parameters
        self.transformer = nn.ModuleList(
            TransformerDecoderLayer(
                dim, heads, with_pos == "attention", memories or [], ffw_dim, dropout, activation
            )
            for _ in range(1 if share_parameters else num_layers)
        )

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor | None,
        padding_mask: torch.Tensor,
        memories: dict[str, torch.Tensor],
        memory_padding_masks: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        # causal mask, True means not allowed to attend
        attn_mask = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device).triu(diagonal=1)
        for i in range(self.num_layers):
            x = self.transformer[0 if self.share_parameters else i](
                x, pos, padding_mask, attn_mask, memories, memory_padding_masks
            )
        return x


class SequenceClassificationHead(nn.Module):
    def __init__(self, dim: int, num_classes: int, num_layers: int, dropout: float, activation: str = "gelu"):
        super().__init__()
        layers = []
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(dim, dim), _activation(activation), nn.Dropout(dropout)])
        layers.append(nn.Linear(dim, num_classes))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


def _head_from_config(cfg: dict[str, Any]) -> SequenceClassificationHead:
    cfg = copy.deepcopy(cfg)
    head_type = cfg.pop("type")
    if head_type != "sequence_classification":
        raise ValueError(f"unsupported head type {head_type}")
    return SequenceClassificationHead(**cfg)


class EncoderWithHead(nn.Module):
    def __init__(self, embedding: StandardEmbedding, encoder: nn.Module, head: SequenceClassificationHead):
        super().__init__()
        self.embedding = embedding
        self.encoder = encoder
        self.head = head

    def forward(self, token_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        emb, pos_emb, kwargs = self.embedding(token_ids, **kwargs)
        enc, _ = self.encoder(emb, pos=pos_emb, **kwargs)
        return self.head(enc)


class EncoderDecoderWithHead(nn.Module):
    def __init__(
        self,
        encoder_embedding: StandardEmbedding,
        encoder: nn.Module,
        decoder_embedding: StandardEmbedding,
        decoder: TransformerDecoder,
        head: nn.Module,
        share_decoder_embedding_with_head: bool,
    ):
        super().__init__()
        self.encoder_embedding = encoder_embedding
        self.encoder = encoder
        self.decoder_embedding = decoder_embedding
        self.decoder = decoder
        self.head = head
        if share_decoder_embedding_with_head:
            self.head.weight = self.decoder_embedding.embedding.emb.weight

    def encode(self, token_ids: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        emb, pos_emb, kwargs = self.encoder_embedding(token_ids, **kwargs)
        return self.encoder(emb, pos_emb, **kwargs)

    def decode(
        self,
        token_ids: torch.Tensor,
        padding_mask: torch.Tensor,
        memories: dict[str, torch.Tensor],
        memory_padding_masks: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        emb, pos_emb, _ = self.decoder_embedding(token_ids)
        dec = self.decoder(emb, pos_emb, padding_mask, memories, memory_padding_masks)
        return self.head(dec)


def model_from_config(
    cfg: dict[str, Any],
    input_tokenizer: Tokenizer,
    output_tokenizer: Tokenizer | None,
) -> nn.Module:
    model_type = cfg["type"]
    if model_type == "encoder_with_head":
        return EncoderWithHead(
            _embedding_from_config(cfg["embedding"], input_tokenizer),
            _encoder_from_config(cfg["encoder"]),
            _head_from_config(cfg["head"])
        )
    elif model_type == "encoder_decoder_with_head":
        assert output_tokenizer is not None, "encoder-decoder models need an output tokenizer"
        if cfg.get("share_encoder_embedding_with_decoder_embedding", False):
            raise ValueError("sharing encoder and decoder embeddings is not supported")
        decoder_cfg = copy.deepcopy(cfg["decoder"])
        if decoder_cfg.pop("type") != "transformer":
            raise ValueError("only transformer decoders are supported")
        share_head = cfg.get("share_decoder_embedding_with_head", False)
        if share_head:
            head = nn.Linear(decoder_cfg["dim"], output_tokenizer.vocab_size)
        else:
            head = _head_from_config(cfg["head"])
        return EncoderDecoderWithHead(
            _embedding_from_config(cfg["encoder_embedding"], input_tokenizer),
            _encoder_from_config(cfg["encoder"]),
            _embedding_from_config(cfg["decoder_embedding"], output_tokenizer),
            TransformerDecoder(**decoder_cfg),
            head,
            share_head
        )
    raise ValueError(f"unsupported model type {model_type}")
