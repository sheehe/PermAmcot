import torch
import torch.nn as nn
import torch.nn.functional as F
from moe_module import AddtionalNoisyGate
from models import MLP, Attention # 假设 models.py 里还保留着 MLP 和 Attention

# ==========================================
# 1. 3D Patch Embedding (核心修复)
# ==========================================
class PatchEmbed3D(nn.Module):
    """
    将 3D MRI 图像切割成 Patch 并进行线性投影。
    Input: [B, 1, D, H, W] -> Output: [B, Num_Patches, Embed_Dim]
    """
    def __init__(self, img_size=(96, 96, 96), patch_size=(16, 16, 16), in_chans=1, embed_dim=128):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        
        # 计算 Patch 数量
        self.grid_size = (
            img_size[0] // patch_size[0],
            img_size[1] // patch_size[1],
            img_size[2] // patch_size[2]
        )
        self.num_patches = self.grid_size[0] * self.grid_size[1] * self.grid_size[2]
        
        # 使用 3D 卷积实现 Patch 投影 (这是最快的方法)
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: [B, 1, 96, 96, 96]
        x = self.proj(x) # -> [B, embed_dim, grid_d, grid_h, grid_w]
        x = x.flatten(2) # -> [B, embed_dim, num_patches]
        x = x.transpose(1, 2) # -> [B, num_patches, embed_dim]
        return x

# ==========================================
# 2. Per-Modality Router & MoE Layer
# ==========================================
class PerModalityRouter(nn.Module):
    """
    为每个模态维护一个独立的 Router。
    """
    def __init__(self, num_modalities, d_model, num_expert, world_size, top_k):
        super().__init__()
        self.num_modalities = num_modalities
        # 独立的 Router 列表 (AddtionalNoisyGate 来自 moe_module.py)
        self.routers = nn.ModuleList([
            AddtionalNoisyGate(d_model, num_expert, world_size, top_k) 
            for _ in range(num_modalities)
        ])
        
    def forward(self, modality_inputs, expert_indices=None):
        """
        modality_inputs: List of tensors [B, N_patches, D]
        """
        combined_gate_outputs = []
        total_aux_loss = 0
        
        for i, inp in enumerate(modality_inputs):
            # 将 Patch 展平用于 Routing: [B, N, D] -> [B*N, D]
            original_shape = inp.shape
            inp_flat = inp.reshape(-1, inp.shape[-1])
            
            # Router 选择专家
            # idx: [Tokens, K], score: [Tokens, K]
            idx, score = self.routers[i](inp_flat, expert_indices) 
            
            combined_gate_outputs.append({
                'idx': idx, 
                'score': score, 
                'shape': original_shape
            })
            
            # 累加 Gate Loss (负载均衡等)
            if self.routers[i].loss is not None:
                total_aux_loss += self.routers[i].loss

        return combined_gate_outputs, total_aux_loss

class PerModalityMoELayer(nn.Module):
    """
    PerM-MoE 层：包含 Self-Attention 和 MoE FFN。
    """
    def __init__(self, num_modalities, num_experts, d_model, num_heads, dropout=0.1, top_k=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Self-Attention (跨模态交互)
        self.attn = Attention(d_model, num_heads=num_heads, attn_drop=dropout, proj_drop=dropout)
        
        # Per-Modality Routers
        self.router_bank = PerModalityRouter(num_modalities, d_model, num_experts, world_size=1, top_k=top_k)
        
        # 共享专家库 (MLP)
        self.experts = nn.ModuleList([
            MLP(d_model, d_model * 2, d_model, num_layers=2) for _ in range(num_experts)
        ])
        
        self.top_k = top_k

    def forward(self, x_list):
        # 1. Self-Attention (Global)
        chunk_sizes = [t.shape[1] for t in x_list]
        x_concat = torch.cat(x_list, dim=1) # [B, Total_Patches, D]
        
        # Norm -> Attn -> Residual
        x_norm = self.norm1(x_concat)
        attn_out = self.attn(x_norm, x_norm)
        x_concat = x_concat + self.dropout(attn_out)
        
        # Split back
        x_split = list(torch.split(x_concat, chunk_sizes, dim=1))
        
        # 2. Per-Modality MoE
        # Norm before Routing
        x_norm_split = [self.norm2(t) for t in x_split]
        
        # Routing
        routing_info, aux_loss = self.router_bank(x_norm_split)
        
        final_outputs = []
        for i, info in enumerate(routing_info):
            # 获取当前模态的输入
            flat_input = x_norm_split[i].reshape(-1, x_split[i].shape[-1]) # [Total_Tokens, D]
            out_flat = torch.zeros_like(flat_input)
            
            indices = info['idx']   # [Tokens, K]
            scores = info['score']  # [Tokens, K]
            
            # --- Vectorized Expert Execution (Slow but Correct Loop) ---
            # 遍历 Top-K 中的每一个 Rank
            for k in range(self.top_k):
                expert_idx = indices[:, k] # [Tokens]
                gate_val = scores[:, k].unsqueeze(1) # [Tokens, 1]
                
                # 遍历所有专家 (虽然慢，但 PyTorch 很难完全并行化稀疏操作，除非用 Triton/CUDA)
                for e_id, expert in enumerate(self.experts):
                    # 找出选择了当前专家 e_id 的 token
                    mask = (expert_idx == e_id)
                    if mask.any():
                        selected_input = flat_input[mask]
                        expert_out = expert(selected_input)
                        # 加权累加
                        out_flat[mask] += gate_val[mask] * expert_out
            
            # Residual Connection
            final_outputs.append(out_flat.reshape(info['shape']) + x_split[i])

        return final_outputs, aux_loss

# ==========================================
# 3. Flex-AMCOT 主模型
# ==========================================
class FlexAMCOT(nn.Module):
    def __init__(self, args, num_modalities, input_dims):
        super().__init__()
        self.args = args
        self.num_modalities = num_modalities # 通常为 2 (Image, Clinical)
        self.hidden_dim = args.hidden_dim
        
        # --- Encoders ---
        self.encoders = nn.ModuleDict()
        
        # 1. Image Encoder (3D Patch)
        # 假设输入是 96x96x96，PatchSize 16 -> 6x6x6 = 216 Patches
        self.encoders['image'] = PatchEmbed3D(
            img_size=(96, 96, 96), 
            patch_size=(args.patch_size, args.patch_size, args.patch_size) if hasattr(args, 'patch_size') else (16,16,16),
            embed_dim=self.hidden_dim
        )
        
        # 2. Clinical Encoder (Simple MLP)
        # input_dims['clinical'] 是特征数量
        self.encoders['clinical'] = nn.Sequential(
            nn.Linear(input_dims['clinical'], self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim) # 输出 [B, D] -> [B, 1, D]
        )
        
        # --- Missing Modality Bank ---
        # Image 对应 Bank[0], Clinical 对应 Bank[1]
        # Image 需要 216 个 Patch，Clinical 需要 1 个 Patch
        # 为了通用，我们定义最大 Patch 数，或者分开定义
        # 这里为了简单，我们动态生成
        self.missing_token_image = nn.Parameter(torch.randn(1, 216, self.hidden_dim)) 
        self.missing_token_clinical = nn.Parameter(torch.randn(1, 1, self.hidden_dim))
        
        # --- Fusion Layers ---
        self.fusion_layers = nn.ModuleList([
            PerModalityMoELayer(
                num_modalities=num_modalities,
                num_experts=args.num_experts,
                d_model=self.hidden_dim,
                num_heads=args.num_heads,
                top_k=args.top_k,
                dropout=0.1
            ) for _ in range(args.num_layers_fus)
        ])
        
        # --- Prediction Head (AMCOT) ---
        self.head_dim = args.num_timepoints * args.num_tasks
        
        # 融合后的特征整合
        # 简单将所有模态的 Token 求平均，然后拼接? 
        # 或者使用一个 CLS Token? 
        # Flex-MoE 是取 Mean pooling
        self.pre_head = MLP(self.hidden_dim * num_modalities, self.hidden_dim, self.hidden_dim, num_layers=1)
        self.final_layer = nn.Linear(self.hidden_dim, self.head_dim) # This is 'W' used in AMCOT regularization
        
    def forward(self, inputs, observed_mask):
        """
        inputs: dict {'image': [B,1,96..], 'clinical': [B, N_feat]}
        observed_mask: [B, 4] (index 0: image, index 1: clinical)
        """
        embeddings = []
        
        # --- 1. Image Encoding ---
        # 假设一定有 'image' 键 (在 dataset 里保证了，哪怕是全0)
        # 检查是否缺失 (通过 mask)
        # observed_mask[:, 0] == 1 表示存在
        img_x = inputs['image']
        img_emb = self.encoders['image'](img_x) # [B, 216, D]
        
        # 处理缺失: 如果 observed_mask[b, 0] == 0，替换为 learnable token
        # Expand missing token to batch size
        B = img_x.shape[0]
        missing_img = self.missing_token_image.expand(B, -1, -1)
        
        # 创建 mask: [B, 1, 1]
        mask_img = observed_mask[:, 0].view(B, 1, 1).float() 
        # 融合: 存在取原值，不存在取 bank
        img_emb = img_emb * mask_img + missing_img * (1 - mask_img)
        
        embeddings.append(img_emb)
        
        # --- 2. Clinical Encoding ---
        clin_x = inputs['clinical']
        clin_emb = self.encoders['clinical'](clin_x) # [B, D]
        clin_emb = clin_emb.unsqueeze(1) # [B, 1, D]
        
        missing_clin = self.missing_token_clinical.expand(B, -1, -1)
        mask_clin = observed_mask[:, 1].view(B, 1, 1).float()
        clin_emb = clin_emb * mask_clin + missing_clin * (1 - mask_clin)
        
        embeddings.append(clin_emb)
        
        # --- 3. Fusion (MoE) ---
        total_aux_loss = 0
        x_list = embeddings # [Image_Tokens, Clinical_Tokens]
        
        for layer in self.fusion_layers:
            x_list, aux = layer(x_list)
            total_aux_loss += aux
            
        # --- 4. Prediction ---
        # Mean Pooling per modality
        pooled = [x.mean(dim=1) for x in x_list] # [B, D] each
        concat = torch.cat(pooled, dim=1) # [B, 2*D]
        
        features = self.pre_head(concat)
        output = self.final_layer(features)
        
        return output, total_aux_loss, self.final_layer.weight