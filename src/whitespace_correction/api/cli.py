import argparse
import logging
import os
import sys
import time
import warnings

import torch

from whitespace_correction import utils, version
from whitespace_correction.api.corrector import WhitespaceCorrector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "wsc",
        description="Correct missing or spurious whitespaces in text"
    )
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument(
        "-m",
        "--model",
        choices=[model.name for model in WhitespaceCorrector.available_models()],
        default=WhitespaceCorrector.default_model().name,
        help="Name of the model to use for whitespace correction"
    )
    model_group.add_argument(
        "-e",
        "--experiment",
        type=str,
        default=None,
        help="Path to an experiment directory from which the model will be loaded "
        "(use this when you trained your own model and want to use it)"
    )
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "-p",
        "--process",
        type=str,
        default=None,
        help="Text to process"
    )
    input_group.add_argument(
        "-f",
        "--file",
        type=str,
        default=None,
        help="Path to a text file which will be processed line by line"
    )
    input_group.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Start an interactive session where your command line input is processed"
    )
    input_group.add_argument(
        "-l",
        "--list",
        action="store_true",
        help="List all available models with short descriptions"
    )
    input_group.add_argument(
        "--server",
        type=str,
        default=None,
        help="Path to a yaml config file to run a whitespace correction server, the models, devices and batch "
        "sizes are taken from the config, not from the command line"
    )
    parser.add_argument(
        "-o",
        "--out-path",
        type=str,
        default=None,
        help="Path where processed text should be saved to"
    )
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default=None,
        help="Device to use for inference, by default a GPU is used if available"
    )
    batch_limit_group = parser.add_mutually_exclusive_group()
    batch_limit_group.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=16,
        help="Determines how many inputs will be processed at the same time, larger values should usually result "
        "in faster processing but require more memory"
    )
    batch_limit_group.add_argument(
        "-t",
        "--batch-max-tokens",
        type=int,
        default=None,
        help="Determines the maximum number of tokens processed at the same time, larger values should usually "
        "result in faster processing but require more memory"
    )
    parser.add_argument(
        "-u",
        "--unsorted",
        action="store_true",
        help="Disable sorting of the inputs before processing (for a large number of inputs or large text files "
        "sorting the sequences beforehand leads to speed ups because it minimizes the amount of padding "
        "needed within a batch of sequences)"
    )
    parser.add_argument(
        "--precision",
        choices=["auto", "fp32", "fp16", "bfp16"],
        default="auto",
        help="Choose the precision for inference, fp16 or bfp16 can result in faster runtimes when running on a "
        "new GPU that supports lower precision, but it can be slower on older GPUs. Auto will set the precision to "
        "the precision used for training if it is available, otherwise it will use fp32."
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=version.__version__,
        help="Print the version of the whitespace correction library"
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Download the model again even if it already was downloaded"
    )
    parser.add_argument(
        "--download-dir",
        type=str,
        default=None,
        help="Directory the model will be downloaded to (as zip file)"
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Directory the downloaded model will be extracted to"
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print a runtime report (ignoring startup time) at the end of the processing"
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Show a progress bar while processing"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["none", "info", "debug"],
        default="none",
        help="Sets the logging level for the underlying loggers"
    )
    return parser.parse_args()


def _report(
    cor: WhitespaceCorrector,
    args: argparse.Namespace,
    num_sequences: int,
    num_bytes: int,
    runtime: float
) -> str:
    num_params = sum(p.numel() for p in cor.model.parameters())
    return utils.generate_table(
        headers=["REPORT", "whitespace correction"],
        data=[
            ["Model", cor.name],
            ["Input size 1", f"{num_sequences} sequences"],
            ["Input size 2", f"{num_bytes / 1000:,.2f} kB"],
            ["Runtime", f"{runtime:,.1f} s"],
            ["Throughput 1", f"{num_sequences / runtime:,.1f} Seq/s"],
            ["Throughput 2", f"{num_bytes / runtime / 1000:,.1f} kB/s"],
            [
                "GPU memory",
                f"{torch.cuda.max_memory_reserved(cor.device) // 1024 ** 2:,} MiB"
                if cor.device.type == "cuda" else "-"
            ],
            ["Parameters", f"{num_params / 1000 ** 2:,.1f} M"],
            ["Precision", cor.precision],
            ["Batch size", f"{args.batch_size:,}"] if args.batch_max_tokens is None
            else ["Batch max tokens", f"{args.batch_max_tokens:,}"],
            ["Sorted", "no" if args.unsorted else "yes"],
            ["Device", utils.device_info(cor.device)],
        ],
        max_column_width=80
    )


def run(args: argparse.Namespace) -> None:
    if args.list:
        print(utils.generate_table(
            headers=["Model", "Description", "Tags"],
            data=[
                [model.name, model.description, ", ".join(model.tags)]
                for model in WhitespaceCorrector.available_models()
            ],
            max_column_width=80
        ))
        return
    elif args.server is not None:
        from whitespace_correction.api.server import WhitespaceCorrectionServer
        WhitespaceCorrectionServer.from_config(args.server).run()
        return

    if args.log_level == "info":
        logging.basicConfig(level=logging.INFO)
    elif args.log_level == "debug":
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.disable(logging.CRITICAL)

    if not (args.process is not None or args.file is not None or args.interactive) and sys.stdin.isatty():
        return

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.experiment:
        cor = WhitespaceCorrector.from_experiment(args.experiment, device)
    else:
        cor = WhitespaceCorrector.from_pretrained(
            args.model,
            device,
            args.download_dir,
            args.cache_dir,
            args.force_download
        )
    if args.precision != "auto":
        cor.set_precision(args.precision)
    if cor.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(cor.device)

    batch_args = {
        "batch_size": args.batch_size,
        "batch_max_tokens": args.batch_max_tokens,
        "sort": not args.unsorted,
    }
    start = time.perf_counter()
    if args.process is not None:
        print(cor.correct_text(args.process, **batch_args))
        return

    elif args.interactive:
        while True:
            try:
                ipt = input(">> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return
            print(cor.correct_text(ipt, **batch_args))

    elif args.file is not None:
        cor.correct_file(
            args.file,
            output_file=args.out_path or sys.stdout,
            show_progress=args.progress,
            **batch_args
        )
        with open(args.file, "rb") as inf:
            num_sequences = sum(1 for _ in inf)
        num_bytes = os.path.getsize(args.file)

    else:
        # by default, read from stdin
        num_sequences = 0
        num_bytes = 0

        def _lines():
            nonlocal num_sequences, num_bytes
            for line in sys.stdin:
                num_sequences += 1
                num_bytes += len(line.encode("utf8"))
                yield line

        out = sys.stdout if args.out_path is None else open(args.out_path, "w", encoding="utf8")
        for output in cor.correct_iter(_lines(), show_progress=args.progress, **batch_args):
            out.write(output + "\n")
            if args.unsorted:
                out.flush()
        if out is not sys.stdout:
            out.close()

    if args.report:
        if cor.device.type == "cuda":
            torch.cuda.synchronize(cor.device)
        print(_report(cor, args, num_sequences, num_bytes, time.perf_counter() - start))


def main() -> None:
    # ignore warnings in CLI, so the user doesn't get confused
    warnings.filterwarnings("ignore")
    try:
        run(parse_args())
    except BrokenPipeError:
        # python flushes stdout on exit, avoid another broken pipe error there
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
