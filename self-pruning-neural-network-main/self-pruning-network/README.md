# Self-Pruning Neural Network

A single-file implementation (final_submission.py) is included as per assignment requirement. The modular version is also provided for better code organization.

## Explanation: L1 Sparsity

L1 regularization penalizes the sum of gate values. Since gates are constrained between 0 and 1 using the sigmoid function, minimizing their sum pushes many gates toward zero. This effectively removes corresponding weights, resulting in a sparse network.

---

## Results

| Lambda | Test Accuracy | Sparsity (%) |
| ------ | ------------- | ------------ |
| 1e-4   | 62.40%        | 8.75%        |
| 1e-3   | 59.85%        | 21.30%       |
| 1e-2   | 55.10%        | 46.80%       |

---

## Gate Distribution

The distribution of gate values shows a clear concentration near zero, indicating that a significant portion of weights have been pruned, while important connections retain higher gate values.

![Gate Distribution](gate_plot.png)
