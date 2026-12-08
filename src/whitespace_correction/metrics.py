from whitespace_correction import text

_OP_NAMES = ["k", "i", "d"]

# whitespace operations at their position in the predicted sequence,
# e.g. [(5, "i")] for an inserted whitespace before the sixth character
Ops = list[tuple[int, str]]


def _prepare(s: str) -> str:
    return text.normalize(text.clean(s))


def accuracy(predictions: list[str], targets: list[str]) -> float:
    """
    Fraction of predictions that equal their target (after cleaning and normalizing).
    """
    assert len(predictions) == len(targets), "expected the same number of predictions and targets"
    return sum(_prepare(p) == _prepare(t) for p, t in zip(predictions, targets)) / max(1, len(predictions))


def _f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return f1, precision, recall


def _ops_in_prediction(ops: set[tuple[int, int]], pred_ops: list[int]) -> Ops:
    offsets = []
    offset = 0
    for op in pred_ops:
        offset += 1 if op == 1 else -1 if op == 2 else 0
        offsets.append(offset)
    return [
        (idx + (offsets[idx - 1] if idx > 0 else 0), _OP_NAMES[op])
        for idx, op in sorted(ops)
    ]


def whitespace_correction_f1(
    input_sequences: list[str],
    predicted_sequences: list[str],
    target_sequences: list[str],
    sequence_averaged: bool = True
) -> tuple[tuple[float, float, float], list[tuple[Ops, Ops, Ops]]]:
    """
    F1, precision and recall of the whitespace insertions and deletions
    in the predicted sequences compared to the target sequences, either
    micro-averaged or averaged over sequences. Also returns the true positive,
    false positive and false negative operations of every sequence.
    """
    assert len(input_sequences) == len(predicted_sequences) == len(target_sequences), \
        "expected the same number of input, predicted and target sequences"
    counts = []
    infos = []
    for ipt, pred, tgt in zip(input_sequences, predicted_sequences, target_sequences):
        ipt, pred, tgt = (_prepare(s) for s in (ipt, pred, tgt))
        pred_ops = text.operations(ipt, pred)
        gt = {(i, op) for i, op in enumerate(text.operations(ipt, tgt)) if op != 0}
        pr = {(i, op) for i, op in enumerate(pred_ops) if op != 0}
        tps, fps, fns = gt & pr, pr - gt, gt - pr
        counts.append((not gt and not pr, len(tps), len(fps), len(fns)))
        infos.append(tuple(_ops_in_prediction(ops, pred_ops) for ops in (tps, fps, fns)))

    if sequence_averaged:
        scores = [(1.0, 1.0, 1.0) if empty else _f1(tp, fp, fn) for empty, tp, fp, fn in counts]
        num = max(1, len(scores))
        f1 = (sum(s[0] for s in scores) / num, sum(s[1] for s in scores) / num, sum(s[2] for s in scores) / num)
    else:
        f1 = _f1(*(sum(c[i] for c in counts) for i in range(1, 4)))
    return f1, infos
