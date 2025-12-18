import torch
import torch.nn as nn
import torch.nn.functional as F

class NoisyGate(nn.Module):
    def __init__(self, d_model, num_expert, world_size=1, top_k=2):
        super().__init__()
        self.w_gate = nn.Linear(d_model, num_expert, bias=False)
        self.w_noise = nn.Linear(d_model, num_expert, bias=False)
        self.top_k = top_k
        self.num_expert = num_expert
        self.softplus = nn.Softplus()
        self.noise_epsilon = 1e-2
        self.loss = None

    def cv_squared(self, x):
        """
        The squared coefficient of variation of x.
        """
        eps = 1e-10
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return x.var() / (x.mean()**2 + eps)

    def forward(self, inp, expert_indices=None):
        # inp: [Batch, D_model]
        clean_logits = self.w_gate(inp)
        
        if self.training:
            raw_noise_stddev = self.w_noise(inp)
            noise_stddev = self.softplus(raw_noise_stddev) + self.noise_epsilon
            noisy_logits = clean_logits + (torch.randn_like(clean_logits) * noise_stddev)
            logits = noisy_logits
        else:
            logits = clean_logits

        # Select Top-K
        # top_logits: [Batch, K], top_indices: [Batch, K]
        top_logits, top_indices = logits.topk(min(self.top_k, self.num_expert), dim=1)
        top_k_gates = F.softmax(top_logits, dim=1)

        # Calculate Load Balancing Loss (Simplified)
        if self.training:
            # Importance: Sum of gate values for each expert
            # Load: Probability of being selected
            # Here uses a simplified differentiable approximation
            gates_prob = F.softmax(logits, dim=1)
            importance = gates_prob.sum(0)
            
            # Simple Load Balance Loss
            loss = self.cv_squared(importance)
            self.loss = loss
        else:
            self.loss = 0.0

        return top_indices, top_k_gates

class AddtionalNoisyGate(NoisyGate):
    """
    Inherits from NoisyGate, compatible with Flex-MoE requirements.
    """
    def __init__(self, d_model, num_expert, world_size=1, top_k=2):
        super().__init__(d_model, num_expert, world_size, top_k)

class FixedFMoE(nn.Module):
    """
    A pure PyTorch implementation of MoE layer to replace FastMoE dependency.
    """
    def __init__(self, num_expert=32, d_model=1024, world_size=1, top_k=2, expert=None, **kwargs):
        super().__init__()
        self.num_expert = num_expert
        self.d_model = d_model
        self.top_k = top_k
        
        # Experts (MLPs)
        # Using a ModuleList of MLPs
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.ReLU(),
                nn.Linear(d_model * 2, d_model)
            ) for _ in range(num_expert)
        ])
        
        self.gate = AddtionalNoisyGate(d_model, num_expert, world_size, top_k)

    def forward(self, moe_inp, expert_indices=None):
        # moe_inp: [Batch, Tokens, D] -> We usually operate on flattened [Batch*Tokens, D]
        original_shape = moe_inp.shape
        x_flat = moe_inp.view(-1, self.d_model)
        
        # 1. Gating
        # idx: [N, K], scores: [N, K]
        idx, scores = self.gate(x_flat, expert_indices)
        
        # 2. Expert Routing & Execution (Vectorized Loop)
        # Output container
        final_output = torch.zeros_like(x_flat)
        
        # Iterate over each rank k in top-k
        for k in range(self.top_k):
            # Get the expert index for the k-th choice for each sample
            expert_idx_k = idx[:, k] # [N]
            gate_score_k = scores[:, k].unsqueeze(1) # [N, 1]
            
            # Iterate through all experts
            for i, expert in enumerate(self.experts):
                # Mask for samples that chose expert i as their k-th choice
                mask = (expert_idx_k == i)
                
                if mask.any():
                    # Select valid inputs
                    selected_input = x_flat[mask]
                    
                    # Run expert
                    expert_out = expert(selected_input)
                    
                    # Weighted addition to output
                    final_output[mask] += gate_score_k[mask] * expert_out
        
        return final_output.view(original_shape)