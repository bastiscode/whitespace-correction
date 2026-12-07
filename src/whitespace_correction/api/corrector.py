import collections
import math
import os
import pprint
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, TextIO

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from whitespace_correction import text, utils
from whitespace_correction.model import EncoderDecoderWithHead, model_from_config
from whitespace_correction.tokenization import UNK, ByteTokenizer, CharTokenizer, Tokenizer

ModelInfo = collections.namedtuple("ModelInfo", ["name", "description", "tags"])

Device = str | int | torch.device

_BASE_URL = "https://ad-publications.informatik.uni-freiburg.de/" \
    "ACL_whitespace_correction_transformer_BHW_2023.materials"
_NAME_TO_ZIP = {
    "eo_large_char_v1": "eo_large_v1.zip",
    "eo_large_char": "eo_large_char_v2.zip",
    "eo_large_byte": "eo_large_byte_v2.zip",
    "eo_larger_byte": "eo_huge_byte_v2.zip",
    "eo_medium_char_v1": "eo_medium_v1.zip",
    "eo_medium_char": "eo_medium_char_v2.zip",
    "eo_medium_byte": "eo_medium_byte_v2.zip",
    "ed_large_char": "ed_large_v1.zip",
    "ed_medium_char": "ed_medium_v1.zip",
}


@dataclass
class _Item:
    # index of the input sequence this window belongs to
    idx: int
    # characters (grapheme clusters) of the full input sequence
    chars: list[str]
    # (context_start, window_start, window_end, context_end) in characters
    window: tuple[int, int, int, int]
    token_ids: list[int]


def _fix_char_special_tokens(cfg: dict[str, Any]) -> None:
    # the pretrained char models were trained with <unk> as the first special
    # token (text-correction-utils < 0.2), but some of their configs do not list
    # it, and dtpu >= 0.2 appends it after the configured tokens instead, which
    # shifts the ids of <bos> and <eos>; put it first again
    for key in ["input_tokenizer", "output_tokenizer"]:
        if key in cfg and cfg[key]["tokenize"]["type"] == "character":
            special = cfg[key]["special"]
            special["tokens"] = list(dict.fromkeys([UNK, *special["tokens"]]))


class WhitespaceCorrector:
    task = "whitespace correction"

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        return [
            ModelInfo(
                name="eo_large_byte",
                description="Byte-level model combining fast inference and good quality",
                tags=["default", "lang::en", "arch::encoder-only", "input::byte"]
            ),
            ModelInfo(
                name="eo_large_char",
                description="Character-level model combining fast inference and good quality",
                tags=["lang::en", "arch::encoder-only", "input::char"]
            ),
            ModelInfo(
                name="eo_large_char_v1",
                description="Character-level model combining fast inference and good quality, "
                "trained with a different loss than eo_large_char",
                tags=["lang::en", "arch::encoder-only", "input::char"]
            ),
            ModelInfo(
                name="eo_larger_byte",
                description="Larger and slower than eo_large_byte, but also more accuracte",
                tags=["lang::en", "arch::encoder-only", "input::byte"]
            ),
            ModelInfo(
                name="eo_medium_byte",
                description="Smaller and faster than eo_large_byte, but less accurate",
                tags=["lang::en", "arch::encoder-only", "input::byte"]
            ),
            ModelInfo(
                name="eo_medium_char",
                description="Smaller and faster than eo_large_char, but less accurate",
                tags=["lang::en", "arch::encoder-only", "input::char"]
            ),
            ModelInfo(
                name="eo_medium_char_v1",
                description="Smaller and faster than eo_large_char_v1, but less accurate",
                tags=["lang::en", "arch::encoder-only", "input::char"]
            ),
            ModelInfo(
                name="ed_large_char",
                description="Similar to eo_large_byte in size and quality, but slower due to "
                "its autoregressive decoder",
                tags=["lang::en", "arch::encoder-decoder", "input::char", "output::char"]
            ),
            ModelInfo(
                name="ed_medium_char",
                description="Smaller and faster than ed_large, but less accurate",
                tags=["lang::en", "arch::encoder-decoder", "input::char", "output::char"]
            ),
        ]

    @classmethod
    def default_model(cls) -> ModelInfo:
        return next(info for info in cls.available_models() if "default" in info.tags)

    @classmethod
    def download_dir(cls) -> str:
        return os.environ.get(
            "WHITESPACE_CORRECTION_DOWNLOAD_DIR",
            os.path.join(os.path.dirname(__file__), ".download")
        )

    @classmethod
    def cache_dir(cls) -> str:
        return os.environ.get(
            "WHITESPACE_CORRECTION_CACHE_DIR",
            os.path.join(os.path.dirname(__file__), ".cache")
        )

    @classmethod
    def from_pretrained(
        cls,
        model: str | None = None,
        device: Device = "cuda",
        download_dir: str | None = None,
        cache_dir: str | None = None,
        force_download: bool = False
    ) -> "WhitespaceCorrector":
        name = cls.default_model().name if model is None else model
        assert any(name == m.name for m in cls.available_models()), \
            f"model {name} does not match any of the available models:\n" \
            f"{pprint.pformat(cls.available_models())}"

        zip_dir = os.path.join(cache_dir or cls.cache_dir(), name)
        utils.download_zip(
            name,
            f"{_BASE_URL}/{_NAME_TO_ZIP[name]}",
            download_dir or cls.download_dir(),
            zip_dir,
            force_download
        )
        sub_dirs = os.listdir(zip_dir)
        assert len(sub_dirs) == 1, \
            f"expected extracted zip for model {name} to contain one subdirectory, " \
            f"but got {len(sub_dirs)}:\n{pprint.pformat(sub_dirs)}"
        return cls.from_experiment(os.path.join(zip_dir, sub_dirs[0]), device, pretrained=True)

    @classmethod
    def from_experiment(
        cls,
        experiment_dir: str,
        device: Device = "cuda",
        pretrained: bool = False
    ) -> "WhitespaceCorrector":
        info = utils.load_config(os.path.join(experiment_dir, "info.yaml"))
        cfg = utils.load_config(os.path.join(experiment_dir, info["config_name"]))
        if pretrained:
            _fix_char_special_tokens(cfg)
        input_tokenizer = Tokenizer.from_config(cfg["input_tokenizer"])
        output_tokenizer = Tokenizer.from_config(cfg["output_tokenizer"]) \
            if "output_tokenizer" in cfg else None
        model = model_from_config(cfg["model"], input_tokenizer, output_tokenizer)
        checkpoint_path = os.path.join(experiment_dir, "checkpoints", "checkpoint_best.pt")
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["model_state_dict"])
        model = model.eval().requires_grad_(False)
        return cls(model, cfg, device, pretrained)

    def __init__(
        self,
        model: nn.Module,
        cfg: dict[str, Any],
        device: Device = "cuda",
        pretrained: bool = False
    ) -> None:
        self.logger = utils.get_logger("WHITESPACE CORRECTION")
        torch.set_num_threads(utils.cpu_cores())
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

        self.cfg = cfg
        self.pretrained = pretrained
        self.model = model
        self.to(device)
        self.logger.info(
            f"running {self.name} whitespace corrector on device {utils.device_info(self.device)}"
        )

        self.input_tokenizer = Tokenizer.from_config(cfg["input_tokenizer"])
        assert isinstance(self.input_tokenizer, (CharTokenizer, ByteTokenizer))
        if "output_tokenizer" in cfg:
            self.output_tokenizer = Tokenizer.from_config(cfg["output_tokenizer"])
            assert isinstance(self.output_tokenizer, CharTokenizer)
        else:
            self.output_tokenizer = None
        self._encoder_decoder = isinstance(self.model, EncoderDecoderWithHead)

        # use the training max length here, even though some models
        # work with longer sequences, for better accuracy
        self._max_window_length = self.max_length \
            - self.input_tokenizer.num_prefix_tokens \
            - self.input_tokenizer.num_suffix_tokens
        window_size = math.ceil(0.75 * self._max_window_length)
        self._context_length = (self._max_window_length - window_size) // 2

        self.set_precision(cfg["train"].get("precision", "fp32"))

    @property
    def name(self) -> str:
        return self.cfg["experiment"]["name"]

    @property
    def max_length(self) -> int:
        return self.cfg["train"]["data"].get("max_length", 512)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def to(self, device: Device) -> "WhitespaceCorrector":
        self.model = self.model.to(torch.device(device))
        return self

    def set_precision(self, precision: str) -> "WhitespaceCorrector":
        assert precision in {"fp32", "fp16", "bfp16"}, \
            f"precision must be one of fp32, fp16 or bfp16, but got {precision}"
        if self.pretrained and self.device.type == "cpu" and precision != "fp32":
            self.logger.info(
                f"setting precision to fp32 instead of {precision}, because the pretrained "
                f"whitespace correction models do not support {precision} on CPU"
            )
            precision = "fp32"
        elif self.device.type == "cpu" and precision == "fp16":
            self.logger.info("setting precision to bfp16 instead of fp16, because fp16 is not supported on CPU")
            precision = "bfp16"

        self._precision = precision
        return self

    @property
    def precision(self) -> str:
        return self._precision

    def _items(self, idx: int, s: str) -> list[_Item]:
        s = text.normalize(text.clean(s))
        chars = text.graphemes(s)
        if isinstance(self.input_tokenizer, ByteTokenizer):
            windows = text.byte_windows(
                [len(c.encode("utf8")) for c in chars],
                self._max_window_length,
                self._context_length
            )
        else:
            windows = text.char_windows(len(chars), self._max_window_length, self._context_length)
        return [
            _Item(idx, chars, window, self.input_tokenizer.tokenize(chars[window[0]:window[3]]))
            for window in windows
        ]

    def _batches(
        self,
        items: Iterable[_Item],
        batch_size: int,
        batch_max_tokens: int | None
    ) -> Iterator[list[_Item]]:
        # always returns at least one item per batch,
        # even if that item alone exceeds the limit
        if batch_max_tokens is None:
            limit = max(1, batch_size)
        else:
            limit = max(batch_max_tokens, self.max_length)
        batch: list[_Item] = []
        max_tokens = 0
        for item in items:
            num_tokens = max(max_tokens, len(item.token_ids))
            size = len(batch) + 1 if batch_max_tokens is None else (len(batch) + 1) * num_tokens
            if batch and size > limit:
                yield batch
                batch = []
                num_tokens = len(item.token_ids)
            batch.append(item)
            max_tokens = num_tokens
        if batch:
            yield batch

    def _inputs(self, batch: list[_Item]) -> dict[str, Any]:
        lengths = [len(item.token_ids) for item in batch]
        max_length = max(lengths)
        token_ids = np.full((len(batch), max_length), self.input_tokenizer.pad_token_id, dtype=np.int64)
        for i, item in enumerate(batch):
            token_ids[i, :lengths[i]] = item.token_ids
        padding_mask = np.arange(max_length)[None, :] >= np.array(lengths)[:, None]
        inputs: dict[str, Any] = {
            "token_ids": torch.from_numpy(token_ids).to(self.device, non_blocking=True),
            "padding_mask": torch.from_numpy(padding_mask).to(self.device, non_blocking=True),
            "lengths": lengths,
        }
        if not isinstance(self.input_tokenizer, ByteTokenizer):
            return inputs

        # sparse matrix of shape [batch, groups, tokens] for aggregating
        # the byte representations of each character
        pfx = self.input_tokenizer.num_prefix_tokens
        sfx = self.input_tokenizer.num_suffix_tokens
        batch_indices = []
        group_indices = []
        token_indices = []
        values = []
        group_lengths = []
        for i, item in enumerate(batch):
            groups, weights = self.input_tokenizer.groups_and_weights(
                item.chars[item.window[0]:item.window[3]]
            )
            batch_indices.extend([i] * len(groups))
            group_indices.extend(groups)
            token_indices.extend(range(len(groups)))
            values.extend(weights)
            group_lengths.append(item.window[3] - item.window[0] + pfx + sfx)
        max_groups = max(group_lengths)
        indices = torch.tensor([batch_indices, group_indices, token_indices], dtype=torch.long)
        group_padding_mask = np.arange(max_groups)[None, :] >= np.array(group_lengths)[:, None]
        inputs[self.input_tokenizer.group_name] = (
            (
                indices.to(self.device, non_blocking=True),
                torch.from_numpy(np.array(values, dtype=np.float32)).to(self.device, non_blocking=True),
                [len(batch), max_groups, max_length],
                group_lengths
            ),
            torch.from_numpy(group_padding_mask).to(self.device, non_blocking=True)
        )
        return inputs

    @torch.inference_mode()
    def _run_model(self, batch: list[_Item]) -> list[list[int]]:
        inputs = self._inputs(batch)
        if self._precision == "fp32" or (self.device.type == "cpu" and self._precision != "bfp16"):
            return self._inference(batch, inputs)
        dtype = torch.float16 if self._precision == "fp16" else torch.bfloat16
        with torch.autocast(device_type=self.device.type, dtype=dtype):
            return self._inference(batch, inputs)

    def _inference(self, batch: list[_Item], inputs: dict[str, Any]) -> list[list[int]]:
        if not self._encoder_decoder:
            # whitespace operation (0 = keep, 1 = insert, 2 = delete) for every token
            return self.model(**inputs).argmax(dim=-1).tolist()

        # encoder-decoder models generate the output character by character, here
        # we only allow them to either copy the next input character or insert a whitespace
        assert isinstance(self.model, EncoderDecoderWithHead)
        assert self.output_tokenizer is not None
        memory, encoder_kwargs = self.model.encode(**inputs)
        pfx = self.input_tokenizer.num_prefix_tokens
        sfx = self.input_tokenizer.num_suffix_tokens
        bos_token_id = self.output_tokenizer.special_vocab["<bos>"]
        eos_token_id = self.output_tokenizer.special_vocab["<eos>"]
        pad_token_id = self.output_tokenizer.pad_token_id
        ws_token_id = self.output_tokenizer.tokenize([" "])[pfx]
        non_ws_token_ids = [
            [t for t in item.token_ids[pfx:len(item.token_ids) - sfx] if t != ws_token_id]
            for item in batch
        ]
        max_output_length = self.cfg["model"]["decoder_embedding"].get("max_length", 2 * self.max_length)

        batch_size = len(batch)
        token_ids = torch.full(
            (batch_size, max_output_length + 1), pad_token_id, dtype=torch.long, device=self.device
        )
        token_ids[:, 0] = bos_token_id
        lengths = [1] * batch_size
        input_positions = [0] * batch_size
        last_was_ws = [False] * batch_size
        active = [i for i in range(batch_size) if lengths[i] < max_output_length]
        while active:
            active_tensor = torch.tensor(active, device=self.device)
            decoder_length = max(lengths[i] for i in active)
            decoder_token_ids = token_ids[active_tensor, :decoder_length]
            outputs = self.model.decode(
                decoder_token_ids,
                padding_mask=decoder_token_ids == pad_token_id,
                memories={"encoder": memory[active_tensor]},
                memory_padding_masks={"encoder": encoder_kwargs["padding_mask"][active_tensor]}
            )
            rows = torch.arange(len(active), device=self.device)
            last = torch.tensor([lengths[i] - 1 for i in active], device=self.device)
            scores = torch.log_softmax(outputs[rows, last], dim=-1)
            # next input token for each sequence, None at the end of the input
            next_input_token_ids = [
                non_ws_token_ids[idx][input_positions[idx]]
                if input_positions[idx] < len(non_ws_token_ids[idx]) else None
                for idx in active
            ]
            ws_scores = scores[:, ws_token_id].tolist()
            input_scores = scores[
                rows,
                torch.tensor([0 if t is None else t for t in next_input_token_ids], device=self.device)
            ].tolist()
            next_active = []
            for i, idx in enumerate(active):
                input_token_id = next_input_token_ids[i]
                if input_token_id is None:
                    token_ids[idx, lengths[idx]] = eos_token_id
                    lengths[idx] += 1
                    continue

                if ws_scores[i] > input_scores[i] and not last_was_ws[idx]:
                    token_id = ws_token_id
                    last_was_ws[idx] = True
                else:
                    token_id = input_token_id
                    input_positions[idx] += 1
                    last_was_ws[idx] = False
                token_ids[idx, lengths[idx]] = token_id
                lengths[idx] += 1
                if lengths[idx] < max_output_length:
                    next_active.append(idx)
            active = next_active

        # output without the initial bos token
        return [ids[1:length] for ids, length in zip(token_ids.tolist(), lengths)]

    def _postprocess(self, items: list[_Item], outputs: list[list[int]]) -> str:
        pfx = self.input_tokenizer.num_prefix_tokens
        if not self._encoder_decoder:
            operations = []
            for item, output in zip(items, outputs):
                context_start, window_start, window_end, _ = item.window
                operations.extend(output[pfx + window_start - context_start:pfx + window_end - context_start])
            return text.repair(items[0].chars, operations).strip()

        # replace unknown tokens in the output with the original input characters
        output_tokenizer = self.output_tokenizer
        assert isinstance(output_tokenizer, CharTokenizer)
        unk_token_id = output_tokenizer.unk_token_id
        out_sfx = output_tokenizer.num_suffix_tokens
        sfx = self.input_tokenizer.num_suffix_tokens
        merged = ""
        for item, output in zip(items, outputs):
            context_start, window_start, window_end, context_end = item.window
            input_chars = item.chars[context_start:context_end]
            input_unk_chars = [
                char
                for char, token_id in zip(input_chars, item.token_ids[pfx:len(item.token_ids) - sfx])
                if token_id == unk_token_id
            ]
            output_token_ids = output[:-out_sfx] if out_sfx > 0 else output
            output_unk_indices = [i for i, token_id in enumerate(output_token_ids) if token_id == unk_token_id]
            assert len(input_unk_chars) == len(output_unk_indices)
            output_str = ""
            start = 0
            for unk_idx, unk_char in zip(output_unk_indices, input_unk_chars):
                output_str += output_tokenizer.de_tokenize(output_token_ids[start:unk_idx]) + unk_char
                start = unk_idx + 1
            output_str += output_tokenizer.de_tokenize(output_token_ids[start:])
            window_str = "".join(item.chars[window_start:window_end])
            window_output = text.find_substring_ignoring_whitespace(output_str, window_str)
            assert window_output is not None
            merged += window_output.lstrip()
        return merged.rstrip()

    def _correct(
        self,
        inputs: Iterable[str],
        batch_size: int,
        batch_max_tokens: int | None,
        sort: bool,
        show_progress: bool,
        total: int | None = None
    ) -> Iterator[str]:
        pbar = tqdm(
            desc="Correcting whitespaces",
            total=total,
            disable=not show_progress,
            ascii=True,
            leave=False,
            unit="seq",
        )
        if sort:
            items = [self._items(idx, s) for idx, s in enumerate(inputs)]
            pbar.total = len(items)
            # process longest windows first
            sorted_items = sorted((item for windows in items for item in windows), key=lambda i: len(i.token_ids))
            outputs: dict[int, list[int]] = {}
            for batch in self._batches(reversed(sorted_items), batch_size, batch_max_tokens):
                for item, output in zip(batch, self._run_model(batch)):
                    outputs[id(item)] = output
            for windows in items:
                yield self._postprocess(windows, [outputs[id(item)] for item in windows])
                pbar.update(1)
        else:
            windows_per_input: dict[int, int] = {}

            def _all_items() -> Iterator[_Item]:
                for idx, s in enumerate(inputs):
                    windows = self._items(idx, s)
                    windows_per_input[idx] = len(windows)
                    yield from windows

            # windows come in input order, so we can yield an input
            # as soon as all of its windows are processed
            done: list[tuple[_Item, list[int]]] = []
            for batch in self._batches(_all_items(), batch_size, batch_max_tokens):
                done.extend(zip(batch, self._run_model(batch)))
                while done and len(done) >= windows_per_input[done[0][0].idx]:
                    num_windows = windows_per_input.pop(done[0][0].idx)
                    windows, window_outputs = zip(*done[:num_windows])
                    done = done[num_windows:]
                    yield self._postprocess(list(windows), list(window_outputs))
                    pbar.update(1)
        pbar.close()

    def correct_text(
        self,
        inputs: str | list[str],
        batch_size: int = 16,
        batch_max_tokens: int | None = None,
        sort: bool = True,
        show_progress: bool = False
    ) -> str | list[str]:
        input_is_string = isinstance(inputs, str)
        assert input_is_string or (isinstance(inputs, list) and all(isinstance(s, str) for s in inputs)), \
            "input needs to be a string or a list of strings"
        if input_is_string:
            inputs = [inputs]
        outputs = list(self._correct(inputs, batch_size, batch_max_tokens, sort, show_progress, len(inputs)))
        return outputs[0] if input_is_string else outputs

    def correct_iter(
        self,
        inputs: Iterable[str],
        batch_size: int = 16,
        batch_max_tokens: int | None = None,
        sort: bool = True,
        show_progress: bool = False
    ) -> Iterator[str]:
        """
        Corrects the given strings. With sort=False the inputs are processed
        and returned one batch at a time, otherwise all inputs are read first.
        """
        yield from self._correct(inputs, batch_size, batch_max_tokens, sort, show_progress)

    def correct_file(
        self,
        input_file: str,
        output_file: TextIO | str | None = None,
        batch_size: int = 16,
        batch_max_tokens: int | None = None,
        sort: bool = True,
        show_progress: bool = False
    ) -> Iterator[str] | None:
        """
        Corrects a text file line by line. Returns an iterator over the
        corrected lines, or None if an output file is given.
        """
        def _lines() -> Iterator[str]:
            with open(input_file, "rb") as inf:
                for line in inf:
                    yield line.decode("utf8", errors="replace")

        outputs = self._correct(_lines(), batch_size, batch_max_tokens, sort, show_progress)
        if output_file is None:
            return outputs

        if isinstance(output_file, str):
            output_dir = os.path.dirname(output_file)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            with open(output_file, "w", encoding="utf8") as of:
                for output in outputs:
                    of.write(output + "\n")
        else:
            for output in outputs:
                output_file.write(output + "\n")
        return None
