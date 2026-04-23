import torch
from models.prunable_layer import PrunableLinear

def calculate_sparsity(model, threshold=1e-2):
    total, pruned = 0, 0

    for m in model.modules():
        if isinstance(m, PrunableLinear):
            gates = torch.sigmoid(m.gate_scores)
            total += gates.numel()
            pruned += (gates < threshold).sum().item()

    return 100 * pruned / total