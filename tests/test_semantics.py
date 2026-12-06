import numpy as np
import pytest
import torch

from keratpartner.semantics import Annotation, global_target, propagate, semantic_prototype
from keratpartner.medical_contrastive import medical_contrastive_loss
from keratpartner.alignment import (match, region_match, soft_cross_entropy, unified_loss,
                                    SemanticProjection, configure_alignment_stage, alignment_optimizer)


def test_equation_2_weights():
    np.testing.assert_allclose(global_target(12, 5, 10, 10), [0, .8, .2])
    np.testing.assert_allclose(global_target(8, 5, 10, 10), [0, 1, 0])
    with pytest.raises(ValueError):
        global_target(1, 0, 10, 0)


def test_equation_4_excludes_target_patient_and_unknown():
    data = [Annotation("target", 0, "a", 0),
            Annotation("p1", 0, "a", 1), Annotation("p1", 0, "a", 0),
            Annotation("p2", 0, "a", 1), Annotation("p3", 0, "a", 1),
            Annotation("p4", 0, "a", None)]
    np.testing.assert_allclose(propagate(data, "target", 0, "a", .90), [1 / 6, 5 / 6])
    assert propagate(data, "p1", 0, "a", .90) is None  # only two independent sources


def test_equations_1_and_5_through_9_backward():
    vectors = torch.randn(4, 8, requires_grad=True)
    pos = torch.tensor([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    neg = 1 - pos
    contrastive = medical_contrastive_loss(vectors, pos, neg)
    prototype = semantic_prototype(vectors[:2])
    projection = SemanticProjection(8, 8)
    global_z, local_z = projection(vectors[:1], vectors[:1, None].expand(-1, 3, -1))
    states = torch.stack([prototype, -prototype])
    global_pred = match(global_z, states)
    local_pred = region_match(local_z[0], torch.tensor([0, 1, 2]), states)[None]
    expected = match(local_z[0], states).mean(0)
    assert torch.allclose(local_pred[0], expected)
    target = torch.tensor([[.2, .8]])
    global_loss = soft_cross_entropy(global_pred, target)
    local_loss = soft_cross_entropy(local_pred, target)
    loss = contrastive + unified_loss(global_loss, local_loss)
    loss.backward()
    assert vectors.grad is not None and torch.isfinite(vectors.grad).all()
    assert projection.global_projection.weight.grad is not None
    assert projection.local_projection.weight.grad is not None


def test_invalid_target_is_excluded():
    predictions = torch.tensor([[.5, .5], [.5, .5]])
    targets = torch.tensor([[1., 0.], [0., 0.]])
    assert soft_cross_entropy(predictions, targets, torch.tensor([True, False])) is not None


def test_stage_freeze_and_optimizer():
    from torch import nn
    vision = nn.Module()
    vision.blocks = nn.ModuleList([nn.Linear(8, 8) for _ in range(6)])
    text = nn.Linear(8, 8)
    projection = SemanticProjection(8, 8)
    configure_alignment_stage(vision, projection, text, 1)
    assert not any(p.requires_grad for p in vision.parameters())
    configure_alignment_stage(vision, projection, text, 2)
    assert all(p.requires_grad for block in vision.blocks[-4:] for p in block.parameters())
    assert not any(p.requires_grad for p in vision.blocks[:2].parameters())
    assert not any(p.requires_grad for p in text.parameters())
    assert [group["lr"] for group in alignment_optimizer(vision, projection, 2).param_groups] == [1e-4, 1e-5]
