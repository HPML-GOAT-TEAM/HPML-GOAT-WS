import torch

from lowres.collect_traces import rank_and_topp


def test_rank_and_topp():
    logits = torch.tensor([[3.0, 1.0, 2.0, 0.0], [0.0, 5.0, 5.0, 1.0]])
    rank, topp = rank_and_topp(logits, torch.tensor([0, 2]), topk=3)
    assert rank.tolist() == [0, 0]  # a tie counts in the target's favour
    rank, _ = rank_and_topp(logits, torch.tensor([3, 3]), topk=3)
    assert rank.tolist() == [3, 2]
    assert abs(float(topp[0].sum()) - float(torch.softmax(logits[0], -1).topk(3).values.sum())) < 1e-3
