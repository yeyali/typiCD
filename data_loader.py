import json
import random
import torch
import math


exer_n = 3162 

class TrainDataLoader(object):
    '''
    data loader for training
    '''
    def __init__(self):
        self.batch_size =256
        self.ptr = 0
        self.data = []

        data_file = '.../TypiCD/data/17_train_set.json'
        config_file = '.../TypiCD/config17.txt'
        with open(data_file, encoding='utf8') as i_f:
            self.data = json.load(i_f)
        with open(config_file) as i_f:
            i_f.readline()
            _, _, knowledge_n = i_f.readline().split(',')
        self.knowledge_dim = int(knowledge_n)

    def next_batch(self):
        if self.is_end():
            return None, None, None, None
        avescorelist=self.calculate_average_scores().tolist()
        input_stu_ids, input_exer_ids, input_knowedge_embs,input_knowledge_codes, ys ,input_prob_type,input_residual,avescore= [], [], [], [],[],[],[],[]
        for count in range(self.batch_size):
            log = self.data[self.ptr + count]
            knowledge_emb = [0.] * self.knowledge_dim
            for knowledge_code in log['knowledge_code']:
                knowledge_emb[knowledge_code - 1] = 1.0
                input_knowledge_codes.append(knowledge_code-1)
            y = log['score']
            input_stu_ids.append(log['user_id'] - 1)
            input_exer_ids.append(log['exer_id'] - 1)
            input_prob_type.append(log['prob_type'])
            input_residual.append(log['residual'])
            input_knowedge_embs.append(knowledge_emb)
            ys.append(y)
            avescore.append(avescorelist[log['exer_id'] - 1])

        self.ptr += self.batch_size
        return torch.LongTensor(input_stu_ids), torch.LongTensor(input_exer_ids), torch.Tensor(input_knowedge_embs),torch.LongTensor(input_knowledge_codes), torch.LongTensor(ys),torch.LongTensor(input_prob_type),torch.LongTensor(input_residual),torch.FloatTensor(avescore)

    def is_end(self):
        if self.ptr + self.batch_size > len(self.data):
            return True
        else:
            return False

    def reset(self):
        self.ptr = 0
        random.shuffle(self.data)

    def calculate_average_scores(self):
        exer_scores = {}
        exer_counts = {}
        for log in self.data:
            exer_id = log['exer_id'] - 1  
            score = log['score']

            if exer_id not in exer_scores:
                exer_scores[exer_id] = 0
                exer_counts[exer_id] = 0

            exer_scores[exer_id] += score
            exer_counts[exer_id] += 1

        average_scores = torch.zeros(exer_n,dtype=torch.float32) 

        for exer_id in exer_scores:
            average_scores[exer_id] = exer_scores[exer_id] / exer_counts[exer_id]

        return average_scores


class ValTestDataLoader(object):
    def __init__(self, d_type='validation'):
        self.ptr = 0
        self.data = []
        self.d_type = d_type

        if d_type == 'validation':
            data_file = '.../TypiCD/data/17_val_set.json'
        else:
            data_file = '.../TypiCD/data/17_val_set.json'
        config_file = '.../TypiCD/config17.txt'
        with open(data_file, encoding='utf8') as i_f:
            self.data = json.load(i_f)
        with open(config_file) as i_f:
            i_f.readline()
            _, _, knowledge_n = i_f.readline().split(',')
            self.knowledge_dim = int(knowledge_n)

    def next_batch(self):
        if self.is_end():
            return None, None, None, None
        logs = self.data[self.ptr]['logs']
        user_id = self.data[self.ptr]['user_id']
        input_stu_ids, input_exer_ids, input_knowledge_embs,input_knowledge_codes, ys,input_prob_type,input_residual = [], [], [], [],[],[],[]
        for log in logs:
            input_stu_ids.append(user_id - 1)
            input_exer_ids.append(log['exer_id'] - 1)
            knowledge_emb = [0.] * self.knowledge_dim
            for knowledge_code in log['knowledge_code']:
                knowledge_emb[knowledge_code - 1] = 1.0
                input_knowledge_codes.append(knowledge_code-1)

            input_knowledge_embs.append(knowledge_emb)
            y = log['score']
            ys.append(y)
            input_prob_type.append(log['prob_type'] )
            input_residual.append(log['residual'])
        self.ptr += 1
        return torch.LongTensor(input_stu_ids), torch.LongTensor(input_exer_ids), torch.Tensor(input_knowledge_embs),torch.LongTensor(input_knowledge_codes), torch.LongTensor(ys),torch.LongTensor(input_prob_type),torch.LongTensor(input_residual)

    def is_end(self):
        if self.ptr >= len(self.data):
            return True
        else:
            return False

    def reset(self):
        self.ptr = 0
