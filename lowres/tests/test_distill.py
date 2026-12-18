import numpy as np
import torch

from lowres import distill as D
from lowres.prompts import mbpp_prompt, ngrams


def test_weights_and_batches():
    r = np.array([[0, 2, 0], [1, 0, 0]])
    assert D.token_weights(r, "v1", 2.0).tolist() == [[1, 1, 1], [1, 1, 1]]
    assert D.token_weights(r, "v3", 2.0).tolist() == [[1, 3, 1], [3, 1, 1]]
    lens = [10, 50, 20, 30, 40, 5]
    bs = D.make_batches(lens, 64, seed=0)
    assert sorted(i for b in bs for i in b) == list(range(6))
    assert all(len(b) * max(lens[i] for i in b) <= 64 or len(b) == 1 for b in bs)


def test_collate_aligns_predictions_and_loss_is_weighted_mean():
    rows = [{"prompt_ids": [5, 6, 7], "output_ids": [8, 9]}, {"prompt_ids": [1], "output_ids": [2, 3]}]
    W = [np.array([1.0, 3.0]), np.array([1.0, 1.0])]
    ids, att, sb, st, tgt, w = D.collate(rows, [0, 1], W, "cpu")
    assert ids[sb, st + 1].tolist() == tgt.tolist() == [8, 9, 2, 3]  # each position predicts the next token
    torch.manual_seed(0)
    h, head = torch.randn(4, 16), torch.nn.Linear(16, 12, bias=False)
    loss, _ = D.chunked_loss(h, head, tgt, w, chunk=3)
    ce = torch.nn.functional.cross_entropy(head(h), tgt, reduction="none")
    assert torch.allclose(loss, (ce * w).sum() / w.sum())


def test_mbpp_prompt_is_humaneval_shaped_and_ngrams():
    p = mbpp_prompt({"code": "import re\ndef f(x):\n    return x", "text": "Return x.", "test_list": ["assert f(1) == 1"]})
    assert p.startswith("def f(x):\n    \"\"\"Return x.") and ">>> f(1) == 1" in p
    assert ngrams(list(range(10)), 8) == {tuple(range(0, 8)), tuple(range(1, 9)), tuple(range(2, 10))}
