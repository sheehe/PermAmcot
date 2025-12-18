import torch
import numpy as np

class AMCOTManager:
    """
    Paper 2: Adaptive Multi-Cognitive Objective Temporal Task Manager.
    Refactored to match the MATLAB implementation logic strictly.
    """
    def __init__(self, num_tasks, num_timepoints, device='cuda'):
        self.num_tasks = num_tasks        # e.g., 3 (CDR-SB, MMSE, ADAS)
        self.num_timepoints = num_timepoints # e.g., 3 (M06, M12, M24)
        self.total_outputs = num_tasks * num_timepoints
        self.device = device
        self.R = None 

    def generate_relation_matrix(self, train_loader, num_batches=20):
        """
        Generates the Relation Matrix R exactly as in the provided MATLAB code.
        R encodes both Temporal Smoothness and Target Correlation.
        """
        print("Generating AMCOT Relation Matrix (R)...")
        
        # 1. Data Collection Phase
        all_targets = []
        count = 0
        
        # [修改点] 这里增加了第5个接收变量 (下划线)
        # collate_fn 返回: data, labels, masks, mcs, observeds
        for _, labels, _, _, _ in train_loader:
            all_targets.append(labels.float())
            count += 1
            if count >= num_batches:
                break
        
        if len(all_targets) == 0:
            raise ValueError("Train loader is empty, cannot generate R matrix.")

        Y = torch.cat(all_targets, dim=0).cpu().numpy() # [N_samples, Total_Outputs]
        
        TT = self.num_timepoints
        target_num = self.num_tasks
        
        # 2. Construct Temporal Smoothness Matrix (RR1T in Matlab)
        # R(1:(TT + 1):end) = 1; R(2:(TT + 1):end) = -1;
        # Creates a matrix that computes diff: w_t - w_{t+1}
        RR1T = torch.zeros(TT, TT - 1)
        for i in range(TT - 1):
            RR1T[i, i] = 1.0
            RR1T[i+1, i] = -1.0
        
        # 3. Expand for all targets (Kronecker Product)
        # Matlab: R = kron(eye(target), RR1T);
        eye_target = torch.eye(target_num)
        R_temp = torch.kron(eye_target, RR1T) 
        
        # 4. Construct Correlation Weight Matrix (M)
        M = torch.zeros(target_num * TT, target_num * TT)
        M1 = torch.eye(TT)
        
        # Extract data for each task-time pair
        # Y is [N, Total_Outputs]. We need to handle potential reshaping based on column order.
        # Assuming Data.py stacks columns as: [Task1_T1, Task1_T2, ..., Task2_T1...]? 
        # Wait, data.py loop was: for tp in timepoints: for task in tasks
        # So order is: [T1_Task1, T1_Task2, ..., T2_Task1, T2_Task2...]
        # Matlab code expects: [Task1_T1...T_last, Task2_T1...T_last]
        # We need to be careful here. Let's strictly follow the Data.py generation order.
        
        # Current Data.py order: Timepoint major (m06_CDRSB, m06_MMSE, m12_CDRSB...)
        # But for R construction, it's easier to view as Task major.
        # Let's verify correlation regardless of order by indexing correctly.
        
        # We need to map linear index k to (task_idx, time_idx)
        # Data.py: k = time_idx * num_tasks + task_idx
        
        for i in range(target_num): # Task i
            for j in range(target_num): # Task j
                if i == j:
                    val = 1.0 * target_num
                    # For diagonal blocks, we need to find indices corresponding to Task i across all times
                    # Construct sub-matrix for Task i vs Task i (Identity scaled)
                    # This implies we are re-ordering the matrix M to be Task-Major for calculation, then mapping back?
                    # To simplify: Let's assume standard Correlation calculation logic adapted to current column order.
                    
                    # Instead of complex re-indexing, let's implement the core idea:
                    # M(u, v) scales the relation between output u and output v.
                    pass 
                else:
                    pass

        # --- RE-IMPLEMENTATION TO MATCH DATA.PY COLUMN ORDER ---
        # Data.py order: [T1_Task1, T1_Task2, ..., T2_Task1, T2_Task2...]
        # Matlab logic expects Task-Major blocks.
        # Let's perform permutation to Task-Major first to match Matlab logic exactly.
        
        # Create permutation indices
        # We want: [Task1_T1, Task1_T2..., Task2_T1...]
        perm_indices = []
        for task_idx in range(target_num):
            for time_idx in range(TT):
                # Original index in Data.py
                original_idx = time_idx * target_num + task_idx
                perm_indices.append(original_idx)
        
        Y_permuted = Y[:, perm_indices] # Now Y is Task-Major
        
        # Now run Matlab logic on Y_permuted
        M_task_major = torch.zeros(target_num * TT, target_num * TT)
        
        # Y_reshaped for correlation: [N, Task, Time]
        # Since Y_permuted is Task-Major: Block i is Task i (with all times)
        Y_reshaped = Y_permuted.reshape(Y.shape[0], target_num, TT)
        
        for i in range(target_num):
            for j in range(target_num):
                row_start, row_end = i*TT, (i+1)*TT
                col_start, col_end = j*TT, (j+1)*TT
                
                if i == j:
                    val = 1.0 * target_num
                    M_task_major[row_start:row_end, col_start:col_end] = M1 * val
                else:
                    corrs_t = []
                    for t in range(TT):
                        vec_i = Y_reshaped[:, i, t]
                        vec_j = Y_reshaped[:, j, t]
                        if np.std(vec_i) < 1e-9 or np.std(vec_j) < 1e-9:
                            c = 0.0
                        else:
                            c = np.corrcoef(vec_i, vec_j)[0, 1]
                            if np.isnan(c): c = 0.0
                        corrs_t.append(-c)
                    
                    cor_diag = torch.diag(torch.tensor(corrs_t, dtype=torch.float32))
                    M_task_major[row_start:row_end, col_start:col_end] = torch.matmul(M1, cor_diag)
        
        # Calculate R in Task-Major space
        # R_temp (from Kronecker) is already in Task-Major structure (because eye(target) is outer)
        R_task_major = torch.matmul(M_task_major, R_temp)
        
        # Now R_task_major corresponds to weights ordered as [Task1_T1...T_last, Task2...]
        # BUT, our Neural Network weights W are ordered as Data.py (Time-Major).
        # We need to permute R back or permute W during loss calc.
        # It is cleaner to permute R columns back to match W's order.
        
        # R maps W (features) -> Constraints.
        # The penalty is || W * R^T ||. 
        # R is [Outputs, Constraints] (before transpose in Matlab) -> [Constraints, Outputs] (after transpose)
        # Let's stick to: Penalty = || W_task_major * R_task_major^T ||
        # Since our W is Time-Major, we need permutation matrices.
        
        # Let P be the permutation matrix such that W_task_major = W_time_major * P
        # Actually easier: Just verify permutation index map
        # perm_indices maps: Index in Task-Major -> Index in Time-Major (Data.py)
        # Actually perm_indices list created above: perm_indices[k] is the index in Time-Major corresponding to k in Task-Major.
        
        # So, R_task_major's rows correspond to Task-Major outputs.
        # We need to shuffle R's rows (if we view it as Output x Constraint) to match Time-Major W.
        # Or shuffle columns if we view as Constraint x Output.
        # Matlab R is [Constraint x Output] (after transpose).
        # Let's transpose it first to match my python implementation:
        
        R_final_task_major = R_task_major.t() # [Constraints, Outputs(TaskMajor)]
        
        # Re-order columns of R to match Data.py output order
        # We need inverse permutation
        inv_perm = [0] * len(perm_indices)
        for i, p in enumerate(perm_indices):
            inv_perm[p] = i
            
        # R_final columns are currently Task-Major (0, 1, 2...)
        # We want column 0 to correspond to Time-Major index 0.
        # Time-Major Index 0 corresponds to perm_indices.index(0) in Task-Major.
        # Actually, let's just shuffle the tensor columns.
        
        R_final_time_major = torch.zeros_like(R_final_task_major)
        
        # R_final_task_major[:, i] corresponds to the i-th element in Task-Major vector.
        # That element comes from perm_indices[i] in the Time-Major vector.
        # So W_time_major[perm_indices[i]] matches R_task_major column i.
        # We want R_final[:, k] to match W_time_major[k].
        # So R_final[:, perm_indices[i]] = R_task_major[:, i]
        
        for i, p_idx in enumerate(perm_indices):
            R_final_time_major[:, p_idx] = R_final_task_major[:, i]

        self.R = R_final_time_major.to(self.device)
        
        print(f"R Matrix Generated. Shape: {self.R.shape}")
        return self.R

    def compute_penalty(self, W, lambda_1, lambda_2, lambda_3):
        """
        W shape: [Feature_Dim, Total_Outputs]
        """
        if self.R is None:
            return torch.tensor(0.0).to(W.device)
            
        # 1. L1 Norm (Sparsity)
        l1_norm = torch.norm(W, p=1)
        
        # 2. L2,1 Norm (Group Feature Selection)
        l2_1_norm = torch.sum(torch.norm(W, p=2, dim=1))
        
        # 3. AMCOT Structured Penalty
        # Penalty = || W * R^T ||_1
        # W: [Features, Outputs], R^T: [Outputs, Constraints]
        wr = torch.matmul(W, self.R.t()) 
        amcot_term = torch.norm(wr, p=1)
            
        loss = (lambda_1 * l1_norm) + (lambda_2 * l2_1_norm) + (lambda_3 * amcot_term)
        return loss