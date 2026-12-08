import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from typing import Any

import torch
import yaml

from whitespace_correction import metrics, utils
from whitespace_correction.api.corrector import WhitespaceCorrector

try:
    from flask import Flask, Response, abort, cli, jsonify, request
except ImportError as e:
    raise ImportError(
        "the server needs flask, install it with pip install whitespace-correction[server]"
    ) from e


class WhitespaceCorrectionServer:
    @classmethod
    def from_config(cls, path: str) -> "WhitespaceCorrectionServer":
        return cls(utils.load_config(path))

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.logger = utils.get_logger("WHITESPACE CORRECTION SERVER")
        self.logger.info(f"loaded server config:\n{yaml.dump(config)}")
        self.port = int(config.get("port", 40000))
        self.timeout = float(config.get("timeout", 10.0))
        self.batch_size = config.get("batch_size", 1)
        self.batch_max_tokens = config.get("batch_max_tokens")
        base_url = config.get("base_url", "")
        allow_origin = config.get("allow_origin", "*")
        num_gpus = torch.cuda.device_count()

        # disable flask startup message and request logging
        cli.show_server_banner = lambda *_: None
        logging.getLogger("werkzeug").disabled = True
        self.server = Flask(__name__)
        self.server.config["MAX_CONTENT_LENGTH"] = int(float(config.get("max_content_length", 1000.0)) * 1000.0)

        assert len(config.get("models", [])) > 0, "expected at least one model in the server config"
        self.correctors: dict[str, WhitespaceCorrector] = {}
        model_infos = []
        for cfg in config["models"]:
            if "device" in cfg:
                device = cfg["device"]
            elif num_gpus > 0:
                device = f"cuda:{len(self.correctors) % num_gpus}"
            else:
                device = "cpu"

            if "name" in cfg:
                self.logger.info(f"loading pretrained model {cfg['name']} onto device {device}")
                cor = WhitespaceCorrector.from_pretrained(cfg["name"], device)
                info = next(m for m in WhitespaceCorrector.available_models() if m.name == cfg["name"])
                name, description, tags = info.name, info.description, info.tags + ["src::pretrained"]
            elif "path" in cfg:
                self.logger.info(f"loading model from experiment {cfg['path']} onto device {device}")
                cor = WhitespaceCorrector.from_experiment(cfg["path"], device)
                name, description, tags = cor.name, "loaded from custom experiment", ["src::custom"]
            else:
                raise RuntimeError("expected either name or path in model config")

            # handle the case when two models have the same name
            base_name = name
            dup_num = 0
            while name in self.correctors:
                dup_num += 1
                name = f"{base_name}_{dup_num}"
            if name != base_name:
                self.logger.warning(f"found another model with name {base_name}, renaming it to {name}")
            self.correctors[name] = cor
            model_infos.append({"name": name, "description": description, "tags": tags})

        self.lock = Lock()

        @self.server.after_request
        def _after_request(response: Response) -> Response:
            response.headers.add("Access-Control-Allow-Origin", allow_origin)
            response.headers.add("Access-Control-Allow-Headers", "*")
            response.headers.add("Access-Control-Allow-Private-Network", "true")
            return response

        @self.server.route(f"{base_url}/info")
        def _info() -> Response:
            return jsonify({
                "gpu": [utils.gpu_info(i) for i in range(num_gpus)],
                "cpu": utils.cpu_info(),
                "timeout": self.timeout,
            })

        @self.server.route(f"{base_url}/models")
        def _models() -> Response:
            return jsonify({"task": WhitespaceCorrector.task, "models": model_infos})

        @self.server.route(f"{base_url}/correct", methods=["POST"])
        def _correct() -> Response:
            json = request.get_json(silent=True)
            if json is None:
                abort(Response("request body must be json", status=400))
            elif "model" not in json:
                abort(Response("missing model in json", status=400))
            elif "text" not in json:
                abort(Response("missing text in json", status=400))

            with self._corrector(json["model"]) as cor:
                try:
                    start = time.perf_counter()
                    corrected = list(cor.correct_iter(
                        json["text"],
                        batch_size=self.batch_size,
                        batch_max_tokens=self.batch_max_tokens,
                    ))
                    runtime = time.perf_counter() - start
                except Exception as error:
                    abort(Response(f"request failed with unexpected error: {error}", status=500))

            return jsonify({
                "text": corrected,
                "runtime": {"b": sum(len(t.encode("utf8")) for t in json["text"]), "s": runtime}
            })

        @self.server.route(f"{base_url}/evaluate", methods=["POST"])
        def _evaluate() -> Response:
            json = request.get_json(silent=True)
            if json is None:
                abort(Response("request body must be json", status=400))
            for key in ["input", "output", "groundtruth"]:
                if key not in json:
                    abort(Response(f"missing {key} in json", status=400))

            try:
                seq_acc = metrics.accuracy(json["output"], json["groundtruth"])
                (f1_micro, *_), _ = metrics.whitespace_correction_f1(
                    json["input"], json["output"], json["groundtruth"], sequence_averaged=False
                )
                (f1_seq_avg, *_), infos = metrics.whitespace_correction_f1(
                    json["input"], json["output"], json["groundtruth"], sequence_averaged=True
                )
            except Exception as error:
                abort(Response(
                    f"request failed with unexpected error, most likely the request data is malformed: {error}",
                    status=400
                ))

            return jsonify({
                "metrics": [
                    {"name": "Sequence accuracy", "score": seq_acc * 100, "largerIsBetter": True, "precision": 2},
                    {"name": "Micro-averaged F1", "score": f1_micro * 100, "largerIsBetter": True, "precision": 2},
                    {"name": "Sequence-averaged F1", "score": f1_seq_avg * 100, "largerIsBetter": True, "precision": 2},
                ],
                "info": [{"tp": tp, "fp": fp, "fn": fn} for tp, fp, fn in infos]
            })

    @contextmanager
    def _corrector(self, name: str) -> Iterator[WhitespaceCorrector]:
        if name not in self.correctors:
            abort(Response(f"model {name} does not exist", status=404))
        if not self.lock.acquire(timeout=self.timeout):
            abort(Response(f"failed to reserve model within {self.timeout}s", status=503))
        try:
            yield self.correctors[name]
        finally:
            self.lock.release()

    def run(self) -> None:
        self.server.run("0.0.0.0", self.port, debug=False, use_reloader=False)
