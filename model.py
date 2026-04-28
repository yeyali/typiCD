from select import select
import torch
import torch.nn as nn
import numpy as np



device = torch.device(('cuda:1') if torch.cuda.is_available() else 'cpu')

class Net(nn.Module):
    '''
    NeuralCDM
    '''

    def __init__(self, student_n, exer_n, knowledge_n):
        self.knowledge_dim = knowledge_n
        self.exer_n = exer_n
        self.emb_num = student_n
        self.stu_dim = self.knowledge_dim
        self.prednet_input_len = self.knowledge_dim
        self.prednet_len1, self.prednet_len2 = 256,128 
        self.typenum=self.knowledge_dim

        super(Net, self).__init__()
        # Buffers to track historical interactions, problem types, and integrity status
        self.register_buffer('select_matrix', torch.zeros(self.emb_num, self.exer_n).to(device))
        self.register_buffer('sk_matrix', torch.zeros(self.emb_num, self.knowledge_dim).to(device))
        self.register_buffer('ptype_matrix', torch.zeros(self.exer_n).to(device))  
        self.register_buffer('integrity_matrix', torch.zeros(self.exer_n).to(device))

        # Basic Cognitive Diagnosis Model Embeddings
        self.student_emb = nn.Embedding(self.emb_num, self.stu_dim)
        self.kno_emb = nn.Embedding(self.knowledge_dim, self.knowledge_dim)
        self.k_difficulty = nn.Embedding(self.exer_n, self.knowledge_dim)
        self.e_difficulty = nn.Linear(self.knowledge_dim,1)
        self.prob_emb = nn.Embedding(self.exer_n, self.knowledge_dim)
        self.e_discrimination = nn.Embedding(self.exer_n, 1)
        self.prednet_ptype=nn.Linear(3*self.knowledge_dim, self.typenum)

        self.relu = nn.ReLU()

        # Neural Cognitive Diagnosis Base Network
        self.prednet_full1 = nn.Linear(self.prednet_input_len, self.prednet_len1)
        self.drop_1 = nn.Dropout(p=0.5)
        self.prednet_full2 = nn.Linear(self.prednet_len1, self.prednet_len2)
        self.drop_2 = nn.Dropout(p=0.5)
        self.prednet_full3 = nn.Linear(self.prednet_len2, 1)

        
        # Fully connected layers for Scoring Predictors
        self.select_fc = nn.Linear(self.knowledge_dim * 1, 1)
        self.integrity_fc=nn.Linear(self.knowledge_dim*4,1)
        self.allbasis_fc=nn.Linear(self.knowledge_dim*3,1)

        self.sigmoid = nn.Sigmoid()

        # MLP for guess
        self.guess_mlp = nn.Sequential(
            nn.Linear(self.typenum, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

        # MLP for slip
        self.slip_mlp = nn.Sequential(
            nn.Linear(self.typenum, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )


        self.dis_mlp = nn.Sequential(
            nn.Linear(3 * self.knowledge_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )
        self.integrity_fc_mlp = nn.Sequential(
            nn.Linear(4 * self.knowledge_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

        # initialization    
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)

    
    def forward(self, stu_id, exer_id, kn_emb,kn_codes,prob_type,integrity,epoch,batch_count,train_num):    
        # 1. Update tracking matrices before processing
        self.set_select_matrix(stu_id,exer_id,kn_codes)
        self.set_ptype_matrix(exer_id,prob_type)
        self.set_integrity_matrix(exer_id,integrity)
        # 2. Extract latent embeddings
        stu_emb = torch.sigmoid(self.student_emb(stu_id))
        know_emb = torch.sigmoid(self.kno_emb(kn_codes))
        e_probtype =torch.sigmoid(self.prob_emb(prob_type)) 
        k_difficulty = torch.sigmoid(self.k_difficulty(exer_id))
        # Scale discrimination to (0, 10) as standard in IRT assumptions
        e_discrimination = torch.sigmoid(self.e_discrimination(exer_id)) * 10  # 原文中给的disc∈(0,1)
        e_preference=e_discrimination*torch.cat((e_probtype, k_difficulty), dim=1) 
        # Problem-Type Contingency Module: c_ij (integrity) acts as a "Switcher". 
        # If missing (c_ij=0), features are explicitly forced to zero.
        probtype = torch.sigmoid(self.prednet_ptype(torch.cat((e_preference,stu_emb),dim=1)))* integrity[:, None]  
        # Base CD prediction (y^*) representing the ideal mastery state
        input_x = e_discrimination * (stu_emb - k_difficulty) *know_emb
        input_x = torch.sigmoid(self.prednet_full1(input_x))
        input_x = torch.sigmoid(self.prednet_full2(input_x))
        o = torch.sigmoid(self.prednet_full3(input_x))
        g = self.guess_mlp(probtype)* integrity[:, None]
        s = self.slip_mlp(probtype)* integrity[:, None]
        output = ((1-s)*o) + (g*(1-o))
        
        # 3. Propensity Scoring Predictor
        
        select_out = self.sigmoid(self.select_fc(probtype))# \omega_{pro} for observed data
        unobserved_stu_id, unobserved_exer_id=self.generate_unobserved_interactions(stu_id,len(stu_id))
        # Generate unobserved interactions
        unobserved_stu_id, unobserved_exer_id=unobserved_stu_id.to(device), unobserved_exer_id.to(device)
        unobserved_stu_emb = torch.sigmoid(self.student_emb(unobserved_stu_id))
        unobserved_exer_emb = torch.sigmoid(self.k_difficulty(unobserved_exer_id))
        
        self.ptype_matrix = self.ptype_matrix.to(torch.int64)
        unobserved_exer_id = unobserved_exer_id.to(torch.int64)

        unobserved_e_probtype=torch.sigmoid(self.prob_emb(self.ptype_matrix[unobserved_exer_id]))  
        unobserved_e_preference=e_discrimination*torch.cat((unobserved_e_probtype, unobserved_exer_emb), dim=1)
        unobserved_probtype = torch.sigmoid(self.prednet_ptype(torch.cat((unobserved_e_preference,unobserved_stu_emb),dim=1)))
        unobserved_select_out = self.sigmoid(self.select_fc(unobserved_probtype))
        output_o=torch.cat([torch.ones(len(stu_id)),torch.zeros(len(stu_id))]).to(device)
        # 4. Distinguishability Scoring Predictor
        observed_dis_score = self.sigmoid(self.dis_mlp(torch.cat((e_preference,stu_emb),dim=1)))* integrity[:, None]
        
        # 5. Integrity-aware Bias-Correction and Error Imputation
        # Calculate base expected error \mathcal{E}_{all}(\nu) for observed interactions
        integrity_feature = integrity.unsqueeze(1).repeat(1,self.knowledge_dim)
        observed_s_e=torch.cat([stu_emb,k_difficulty],dim=-1)
        observed_s_e_p=torch.cat([observed_s_e,e_probtype],dim=-1)   
        observed_allbasis_m=self.sigmoid(self.allbasis_fc(observed_s_e_p))
        observed_s_e_p_r=torch.cat([observed_s_e_p,integrity_feature],dim=-1)
        observed_integrity_m=self.sigmoid(self.integrity_fc_mlp(observed_s_e_p_r))
        # Dynamic observed interpolation combining \omega_{dis}, \omega_{pro}, and \omega_{int}
        interplor_integrity_m=torch.mean((observed_dis_score*select_out*(observed_allbasis_m+(1-integrity)*observed_integrity_m)),dim=1).unsqueeze(1)
        
        #model allbasis
        unobserved_s_e=torch.cat([unobserved_stu_emb,unobserved_exer_emb],dim=-1)
        unobserved_s_e_p=torch.cat([unobserved_s_e,unobserved_e_probtype],dim=-1)
        unobserved_allbasis_m=self.sigmoid(self.allbasis_fc(unobserved_s_e_p))
        allbasis_m=torch.cat([observed_allbasis_m,unobserved_allbasis_m],dim=0) 

        return output,select_out,unobserved_select_out,interplor_integrity_m,observed_dis_score,allbasis_m,output_o
    



    def set_select_matrix(self,stu_id,exer_id,kn_codes):
        self.select_matrix[stu_id, exer_id] = 1
        self.sk_matrix[stu_id,kn_codes] = 1
    
    def set_ptype_matrix(self,exer_id,ptype):
        self.ptype_matrix[exer_id] = ptype.to(self.ptype_matrix.dtype)
    
    def set_integrity_matrix(self,exer_id,integrity):
        self.integrity_matrix[exer_id] = integrity.to(self.integrity_matrix.dtype)


    def generate_unobserved_interactions(self, stu_id, num_samples):
        unique_stu_ids = torch.unique(stu_id)
        max_possible_interactions = unique_stu_ids.size(0) * self.exer_n  
        temp_stu_ids = torch.zeros(max_possible_interactions, dtype=torch.long, device=device)
        temp_exer_ids = torch.zeros(max_possible_interactions, dtype=torch.long, device=device)
        current_idx = 0
        
        
        for i, stu in enumerate(unique_stu_ids):
            unobserved_mask = (self.select_matrix[stu] == 0)
            unobserved_indices = torch.where(unobserved_mask)[0]
            
            if unobserved_indices.size(0) == 0:
                continue
                
            num_to_select = unobserved_indices.size(0)
            perm = torch.randperm(num_to_select, device=device)
            selected_exer = unobserved_indices[perm]
            end_idx = current_idx + num_to_select
            temp_stu_ids[current_idx:end_idx] = stu
            temp_exer_ids[current_idx:end_idx] = selected_exer
            current_idx = end_idx
        
        unobserved_stu_id = temp_stu_ids[:current_idx]
        unobserved_exer_id = temp_exer_ids[:current_idx]
        
        if current_idx < num_samples and current_idx > 0:
            repeats = (num_samples + current_idx - 1) // current_idx
            unobserved_stu_id = unobserved_stu_id.repeat(repeats)[:num_samples]
            unobserved_exer_id = unobserved_exer_id.repeat(repeats)[:num_samples]
        elif current_idx > num_samples:
            perm = torch.randperm(current_idx, device=device)[:num_samples]
            unobserved_stu_id = unobserved_stu_id[perm]
            unobserved_exer_id = unobserved_exer_id[perm]
        if current_idx == 0:
            unobserved_stu_id = torch.randint(0, self.emb_num, (num_samples,), device=device)
            unobserved_exer_id = torch.randint(0, self.exer_n, (num_samples,), device=device)
        
        return unobserved_stu_id, unobserved_exer_id
  
    def apply_clipper(self):
        clipper = NoneNegClipper()
        self.prednet_full1.apply(clipper)
        self.prednet_full2.apply(clipper)
        self.prednet_full3.apply(clipper)

class NoneNegClipper(object): 
    def __init__(self):
        super(NoneNegClipper, self).__init__()

    def __call__(self, module):
        if hasattr(module, 'weight'):  # w = relu(w)
            w = module.weight.data
            a = torch.relu(torch.neg(w))
            w.add_(a)

