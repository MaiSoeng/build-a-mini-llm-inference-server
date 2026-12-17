"""
Build a Mini LLM Inference Server

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - stable_softmax
def stable_softmax(logits):
    # TODO: compute a numerically stable softmax over the last axis of logits.
    trans_logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(trans_logits)
    softmax_logits = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    return softmax_logits
    
    pass

# Step 2 - apply_temperature
def apply_temperature(logits, temperature):
    # TODO: scale logits by 1 / temperature; if temperature <= 0, return logits unchanged (greedy).
    return (logits if temperature <= 0 else (logits / temperature))
    pass

