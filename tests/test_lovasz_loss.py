import pytest
import torch

from src.loss.lovasz import LovaszLoss, lovasz


def _manual_drop_ignore_class(logits, labels, ignore_index, weight=None):
    keep_pts = labels != ignore_index
    keep_cls = [c != ignore_index for c in range(logits.shape[1])]
    trimmed_logits = logits[keep_pts][:, keep_cls]
    trimmed_labels = labels[keep_pts]
    trimmed_labels = torch.where(trimmed_labels > ignore_index, trimmed_labels - 1, trimmed_labels)
    trimmed_weight = weight[keep_cls] if weight is not None else None
    return trimmed_logits, trimmed_labels, trimmed_weight


@pytest.mark.parametrize("ignore_index", [0, 1, 2, 3])
@pytest.mark.parametrize("class_to_sum", ["present", "all"])
@pytest.mark.parametrize("reduction", ["sum", "none"])
@pytest.mark.parametrize("use_weight", [False, True])
def test_ignore_index_within_classes_matches_manual_removal(
    ignore_index, class_to_sum, reduction, use_weight
):
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(40, 4, generator=g)
    labels = torch.randint(0, 4, (40,), generator=g)
    weight = torch.tensor([0.5, 1.0, 2.0, 1.5]) if use_weight else None

    actual = lovasz(
        logits,
        labels,
        class_to_sum=class_to_sum,
        reduction=reduction,
        ignore_index=ignore_index,
        weight=weight,
    )
    ref_logits, ref_labels, ref_weight = _manual_drop_ignore_class(
        logits, labels, ignore_index, weight
    )
    expected = lovasz(
        ref_logits,
        ref_labels,
        class_to_sum=class_to_sum,
        reduction=reduction,
        ignore_index=-1,
        weight=ref_weight,
    )
    torch.testing.assert_close(actual, expected)


def test_ignore_index_silent_misalignment_perfect_predictions():
    logits = torch.tensor(
        [
            [10.0, -10.0, -10.0, -10.0],
            [-10.0, 10.0, -10.0, -10.0],
            [-10.0, -10.0, 10.0, -10.0],
        ]
    )
    labels = torch.tensor([0, 1, 2])
    loss = LovaszLoss(ignore_index=0)(logits, labels)
    assert loss.item() < 1e-4


def test_ignore_index_gradients_match_manual_removal():
    g = torch.Generator().manual_seed(1)
    base = torch.randn(20, 4, generator=g)
    labels = torch.randint(0, 4, (20,), generator=g)

    logits = base.clone().requires_grad_(True)
    lovasz(logits, labels, ignore_index=1).backward()

    ref_logits = base[labels != 1][:, [0, 2, 3]].detach().clone().requires_grad_(True)
    ref_labels = labels[labels != 1]
    ref_labels = torch.where(ref_labels > 1, ref_labels - 1, ref_labels)
    lovasz(ref_logits, ref_labels, ignore_index=-1).backward()

    assert torch.all(logits.grad[:, 1] == 0)
    assert torch.all(logits.grad[labels == 1] == 0)
    torch.testing.assert_close(logits.grad[labels != 1][:, [0, 2, 3]], ref_logits.grad)


@pytest.mark.parametrize(
    "class_to_sum, expected_remapped",
    [
        ([0, 2, 3], [0, 1, 2]),
        ([0, 1, 3], [0, 2]),
        (torch.tensor([2, 3]), [1, 2]),
        (torch.tensor([True, True, False, True]), [0, 2]),
    ],
)
def test_ignore_index_with_explicit_class_to_sum(class_to_sum, expected_remapped):
    g = torch.Generator().manual_seed(2)
    logits = torch.randn(30, 4, generator=g)
    labels = torch.randint(0, 4, (30,), generator=g)

    actual = lovasz(logits, labels, class_to_sum=class_to_sum, ignore_index=1)
    ref_logits, ref_labels, _ = _manual_drop_ignore_class(logits, labels, 1)
    expected = lovasz(ref_logits, ref_labels, class_to_sum=expected_remapped, ignore_index=-1)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("ignore_index", [-1, 4])
def test_ignore_index_outside_logits_unchanged(ignore_index):
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(30, 4, generator=g)
    labels = torch.randint(0, 4, (30,), generator=g)
    labels[::5] = ignore_index

    actual = lovasz(logits, labels, ignore_index=ignore_index)
    expected = lovasz(
        logits[labels != ignore_index], labels[labels != ignore_index], ignore_index=-1
    )
    torch.testing.assert_close(actual, expected)
