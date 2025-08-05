import torch.nn as nn
from transformers import PreTrainedModel
from transformers import LlamaPreTrainedModel, AutoTokenizer
from transformers.modeling_outputs import TokenClassifierOutput
from utils.utils import mean_pooling
from torch.cuda.amp import autocast
import torch
import torch.nn.functional as F
import transformers
import math
import numpy as np
import random

class TransAttBertClassifier(PreTrainedModel):
    def __init__(self, token_model, n_labels, dropout=0.0, seed=0, cla_bias=True, feat_shrink='', use_cls=True):
        super().__init__(token_model.config)

        self._set_seed(seed)

        self.token_encoder = token_model
        self.dropout = nn.Dropout(dropout)
        self.feat_shrink = feat_shrink
        self.use_cls = use_cls
        hidden_dim = token_model.config.hidden_size
        self.loss_func = nn.CrossEntropyLoss(
            label_smoothing=0.3, reduction='mean')
        # self.node_input_norm  = nn.LayerNorm(token_model.config.hidden_size)

        # 节点内注意力机制 
        # self.intra_node_attention  = nn.Sequential(
        #     nn.Linear(token_model.config.hidden_size,  128),
        #     nn.Tanh(),
        #     nn.Linear(128, 1, bias=False)
        # )

        if feat_shrink:
            self.feat_shrink_layer = nn.Linear(
                token_model.config.hidden_size, int(feat_shrink), bias=cla_bias)
            hidden_dim = int(feat_shrink)
        self.classifier = nn.Linear(hidden_dim, n_labels, bias=cla_bias)

        self.attention_co = [1, 1, 1, 1, 0, 0, 0]

        self.Q = nn.Linear(hidden_dim, hidden_dim)
        self.K = nn.Linear(hidden_dim, hidden_dim)
        self.hidden_dim = hidden_dim

    def _set_seed(self, seed):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        np.random.seed(seed)
        random.seed(seed)

    def compute_attention_mask(self, seq_length, block_rules, boundary):
        batch_size = block_rules.size(0) 
        device = block_rules.device 
        
        #attention_mask = torch.full((batch_size, seq_length, seq_length), 0.9999999, dtype=torch.float32, device=device)
        attention_mask = torch.zeros(batch_size,  seq_length, seq_length, device=device)
        # attention_mask = torch.zeros(batch_size, seq_length, device=device)
        for b in range(batch_size):
            true_seq_length = -1
            nodes = []
            for index in boundary[b]:
                start, end = index[0].item(), index[1].item()
                if end == -1:
                    break
                nodes.append((start,  end))
                true_seq_length = end + 1

            #attention_mask[b, :, 0:true_seq_length+1] = 1
            # attention_mask[b, 0:true_seq_length+1] = 1
            attention_mask[b, true_seq_length+1:, 0:true_seq_length+1] = 1
            
            for i, (src_start, src_end) in enumerate(nodes):
                for j, (tgt_start, tgt_end) in enumerate(nodes):
                    rule_idx = block_rules[b, i, j]
                    co_value = self.attention_co[rule_idx]
                    attention_mask[b, src_start:src_end+1, tgt_start:tgt_end+1] = co_value
                    # attention_mask[b, src_start:src_end+1, tgt_start:tgt_end+1] = 1

            #处理SEP符号
            for i, (src_start, src_end) in enumerate(nodes):
                attention_mask[b, src_end+1, 0:true_seq_length+1] = 1
                attention_mask[b, 0:true_seq_length+1, src_end+1] = 1
 
        #torch.set_printoptions(precision=10)
        #print(boundary[0])
        #print(attention_mask[0, 0])
        return attention_mask

    def get_node_embedding(self, token_embeddings, block_rules, boundary, root):
        batch_size = block_rules.size(0)
        device = block_rules.device

        node_embeddings = []
        for b in range(batch_size):
            root_start = 0
            root_end = 0
            value = []
            for idx, item in enumerate(boundary[b]):
                start, end = item[0].item(), item[1].item()
                if idx == root[b].item():
                    root_start = start
                    root_end = end
                    continue
                if block_rules[b][root[b].item()][idx] > 1:
                    continue
                for index in range(start, end+1):
                    value.append(token_embeddings[b][index])

            if not value:
                # 如果没有邻域 token，直接使用 root token
                for index in range(root_start, root_end+1):
                    value.append(token_embeddings[b][index])

            value = torch.stack(value).to(device)
            query = self.Q(value)
            key = self.K(value)

            root_value = token_embeddings[b, root_start:root_end+1]
            root_query = self.Q(root_value)
            root_key = self.K(root_value)

            attn_from_neighbors = torch.matmul(query, root_key.transpose(0, 1))  
            attn_from_neighbors = attn_from_neighbors / (self.hidden_dim ** 0.5)
            neighbor_attn_weights = torch.softmax(attn_from_neighbors, dim=-1)
            neighbor_contribution = neighbor_attn_weights.sum(dim=0)
            outra_attns = torch.softmax(neighbor_contribution.unsqueeze(0), dim=-1).squeeze(0)

            intra_attns = torch.matmul(root_query, root_key.transpose(0, 1)) / (self.hidden_dim ** 0.5)
            intra_attns = torch.softmax(intra_attns, dim=-1)
            intra_attns = intra_attns.sum(dim=0)
            intra_attns = torch.softmax(intra_attns.unsqueeze(0), dim=-1).squeeze(0)
            
            final_weights = 0.9 * intra_attns + 0.1 * outra_attns 
            # final_weights = intra_attns
            # final_weights = outra_attns

            weighted_value = root_value * final_weights.unsqueeze(-1)  # [N, d]
            node_embedding = weighted_value.sum(dim=0, keepdim=True)  # [1, d]

            node_embeddings.append(node_embedding)

        node_embeddings = torch.cat(node_embeddings, dim=0)  # [B, d]
        return node_embeddings

    def forward(self,
                input_ids=None,
                block_rules=None,
                labels=None,
                return_dict=None,
                root=None,
                boundary=None,
                root_mask=None,
                sorted_sequence=None):


        batch_size = input_ids.size(0) 
        seq_length = input_ids.size(1)

        attention_mask = self.compute_attention_mask(seq_length, block_rules, boundary)
       
        outputs = self.token_encoder(input_ids=input_ids,
                                    attention_mask=attention_mask,
                                    return_dict=return_dict,
                                    output_hidden_states=True,)

        token_embeddings = outputs['hidden_states'][-1]

        low_emb = self.get_node_embedding(token_embeddings, block_rules, boundary, root)
        # low_emb = mean_pooling(token_embeddings, root_mask)

        # low_emb = self.node_input_norm(low_emb)
        
        emb = low_emb

        if self.feat_shrink:
            emb = self.feat_shrink_layer(emb)
            
        logits = self.classifier(emb)

        loss = self.loss_func(logits, labels)

        # distribution_loss = F.mse_loss( 
        #     F.normalize(low_emb,  p=2, dim=-1),
        #     F.normalize(token_embeddings.mean(dim=1),  p=2, dim=-1)
        # )
        # loss = loss + 0.1 * distribution_loss  # 可调系数 

        hidden_states = (token_embeddings, emb, boundary, block_rules, root, sorted_sequence)
        
        return TokenClassifierOutput(loss=loss, logits=logits, hidden_states=hidden_states)

class Node_AH_BertClassifier(PreTrainedModel):
    def __init__(self, node_model, n_labels, low_embeddings, dropout=0.0, seed=0, cla_bias=True, feat_shrink='', use_cls=True):
        super().__init__(node_model.config)


        self._set_seed(seed)

        self.low_embeddings = low_embeddings
        self.node_encoder = node_model
        self.dropout = nn.Dropout(dropout)
        self.feat_shrink = feat_shrink
        self.use_cls = use_cls
        hidden_dim = node_model.config.hidden_size
        self.loss_func = nn.CrossEntropyLoss(
            label_smoothing=0.3, reduction='mean')

        # 节点内注意力机制 
        self.intra_node_attention  = nn.Sequential(
            nn.Linear(node_model.config.hidden_size,  128),
            nn.Tanh(),
            nn.Linear(128, 1, bias=False)
        )

        self.classifier = nn.Linear(hidden_dim, n_labels, bias=cla_bias)
        # init_random_state(seed)

        # self.fusion_weights  = nn.Parameter(torch.tensor([0.7,  0.3]))
        self.attention_co = [1, 1, 1, 1, 0, 0, 0]
        self.hidden_dim = hidden_dim

    def _set_seed(self, seed):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        np.random.seed(seed)
        random.seed(seed)

    def compute_node_attention_mask(self, boundary, block_rules, seq_length=40):
        batch_size = block_rules.size(0) 
        device = block_rules.device 

        node_attention_mask = torch.zeros(batch_size, seq_length, seq_length, device=device)
        for b in range(batch_size):
            true_seq_length = 0
            for index in boundary[b]:
                start, end = index[0].item(), index[1].item()
                if end == -1:
                    break
                true_seq_length += 1

            node_attention_mask[b, true_seq_length:, 0:true_seq_length] = 1
            
            for i in range(true_seq_length):
                for j in range(true_seq_length):
                    rule_idx = block_rules[b, i, j]
                    co_value = self.attention_co[rule_idx]
                    node_attention_mask[b, i, j] = co_value
                    # node_attention_mask[b, i, j] = 1
 
        return node_attention_mask

    def get_node_embedding(self, frozen_node_embeddings, token_embeddings, block_rules, boundary, root, sorted_sequence):
        batch_size = block_rules.size(0)
        device = block_rules.device

        all_node_embeddings = []
        for b in range(batch_size):
            node_embeddings = []
            for idx, item in enumerate(boundary[b]):
                start, end = item[0].item(), item[1].item()

                if idx == root[b].item():
                    node_embeddings.append(frozen_node_embeddings[b])
                    # node_embeddings.append(self.low_embeddings[sorted_sequence[b][idx].item()].to(device))

                elif start != -1:
                    # node_embeddings.append(self.low_embeddings[sorted_sequence[b][idx].item()].to(device))
                    node_tokens = token_embeddings[b, start:end+1, :]  # [node_len, dim]
                
                    # 计算节点内注意力权重
                    attn_weights = torch.softmax( 
                        self.intra_node_attention(node_tokens).squeeze(-1), 
                        dim=0 
                    )  # [node_len]
                    
                    # 加权聚合得到节点表示
                    node_embed = (node_tokens * attn_weights.unsqueeze(-1)).sum(dim=0)
                    node_embeddings.append(node_embed)

                else:
                    node_embeddings.append(torch.zeros(self.hidden_dim,
                                                        device=device))

            node_embeddings = torch.stack(node_embeddings).to(device)
            all_node_embeddings.append(node_embeddings)

        all_node_embeddings = torch.stack(all_node_embeddings).to(device)
        
        return all_node_embeddings

    def forward(self,
                frozen_node_embeddings=None,
                token_embeddings=None,
                block_rules=None,
                labels=None,
                return_dict=None,
                root=None,
                boundary=None,
                sorted_sequence=None):

        batch_size = block_rules.size(0) 


        all_node_embeddings = self.get_node_embedding(frozen_node_embeddings, token_embeddings, block_rules, boundary, root, sorted_sequence)
        all_node_attention_masks = self.compute_node_attention_mask(boundary, block_rules)
        
        # all_node_embeddings = self.node_input_norm(all_node_embeddings)

        node_outputs = self.node_encoder( 
            inputs_embeds=all_node_embeddings,   # [batch_size, num_nodes, dim]
            attention_mask=all_node_attention_masks, 
            output_hidden_states=True
        )
        node_hidden_states = node_outputs['hidden_states'][-1]

        low_emb = frozen_node_embeddings
        high_emb = []

        for b in range(batch_size):
            high_emb.append(node_hidden_states[b, root[b].item(), :])
        high_emb = torch.stack(high_emb)

        # weights = torch.softmax(self.fusion_weights,  dim=0)
        emb = 0.7 * high_emb  + 0.3 * low_emb
        # emb = high_emb
        # emb = weights[0] * high_emb  + weights[1] * low_emb

        emb = self.dropout(emb)
        
        if self.feat_shrink:
            emb = self.feat_shrink_layer(emb)
            
        logits = self.classifier(emb)

        loss = self.loss_func(logits, labels)

        # distribution_loss = F.mse_loss( 
        #     F.normalize(all_node_embeddings.mean(dim=1),  p=2, dim=-1),
        #     F.normalize(token_embeddings.mean(dim=1),  p=2, dim=-1)
        # )
        # loss = loss + 0.1 * distribution_loss  # 可调系数 
        
        return TokenClassifierOutput(loss=loss, logits=logits, hidden_states=emb)