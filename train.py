import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from thop import profile
import random
from sklearn.metrics import roc_auc_score
from data_loader import TrainDataLoader, ValTestDataLoader
from model import Net
import argparse
import numpy as np

#17
exer_n = 3162
knowledge_n = 102
student_n = 1709

# can be changed according to command parameter
device = torch.device(('cuda:1') if torch.cuda.is_available() else 'cpu')
epoch_n = 50
bestauc=0

parser = argparse.ArgumentParser(description='Deep Knowledge tracing ModelFile')

parser.add_argument('-gpu', type=str, default='cuda:1', help='Use gpu')
parser.add_argument('-epochs', type=str, default='50', help='Number of epochs to train')

args = parser.parse_args()

def train():
    global bestauc
    data_loader = TrainDataLoader()
    net = Net(student_n, exer_n, knowledge_n)
    net = net.to(device)
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    print('training model...')
    nll_loss = nn.NLLLoss() 
    for epoch in range(epoch_n):
        data_loader.reset()
        running_loss, select_running_loss, m_running_loss = 0.0, 0.0, 0.0
        batch_count = 0
        while not data_loader.is_end():
            batch_count += 1
            input_stu_ids, input_exer_ids, input_knowledge_embs,input_knowledge_codes, labels,input_prob_type,input_integrity,avescore = data_loader.next_batch()
            input_stu_ids, input_exer_ids, input_knowledge_embs,input_knowledge_codes, labels,input_prob_type ,input_integrity,avescore = input_stu_ids.to(device), input_exer_ids.to(device), input_knowledge_embs.to(device),input_knowledge_codes.to(device), labels.to(device),input_prob_type.to(device),input_integrity.to(device),avescore.to(device)   
            optimizer.zero_grad()

            output_1,select_output_1,select_unobserved_output_1,ex_m,observed_effect_score,allbasis_m,output_o=net.forward(input_stu_ids, input_exer_ids, input_knowledge_embs,input_knowledge_codes,input_prob_type,input_integrity,epoch,batch_count,train_num=1)
           
            #compute loss
            select_pi=torch.cat([select_output_1,select_unobserved_output_1],dim=0)
            select_output_1, select_unobserved_output_1 = select_output_1.squeeze(), select_unobserved_output_1.squeeze()
            observed_loss = -torch.log(select_output_1 + 1e-8).mean()
            unobserved_loss = -torch.log(1 - select_unobserved_output_1 + 1e-8).mean()
            output_0 = torch.ones(output_1.size()).to(device) - output_1
            output = torch.cat((output_0, output_1), 1)         
            actual_loss=nll_loss(torch.log(output), labels)
            actual_loss = actual_loss.unsqueeze(0)
            addun_actual_loss=torch.cat([actual_loss,torch.zeros_like(actual_loss)],dim=0)
            addun_ex_m_loss=torch.cat([ex_m,torch.zeros_like(ex_m)],dim=0)
            effect_score=torch.cat([observed_effect_score,torch.ones_like(observed_effect_score)],dim=0)
            select_loss = (observed_loss + unobserved_loss) / 2
            
    
            alpha = 0.3 
            beta=0.2 
            
            # regularization
            regularization_term = torch.mean((observed_effect_score -1) ** 2)
            effect_loss = (
                ((observed_effect_score -(1+ alpha*( (1-labels)*(avescore-1)+labels *(1-avescore)))) ** 2).mean()
               +beta * regularization_term
            )
            T_loss= (1-(output_o.unsqueeze(1)/select_pi))*(allbasis_m)
            meta_loss= ((effect_score*addun_actual_loss-addun_ex_m_loss-T_loss)**2).mean()
                 
            #total loss
            loss =actual_loss+0.05*select_loss+0.8*meta_loss+0.5*effect_loss
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()
            net.apply_clipper()  
            running_loss += loss.item()
            select_running_loss += select_loss.item()
            m_running_loss+= meta_loss.item()
            if batch_count % 200 == 199:
                print('[%d, %5d] loss: %.3f，selectloss: %.3f,meta_loss:%.3f' % (epoch + 1, batch_count + 1, running_loss / 200,select_running_loss / 200,meta_loss))
                running_loss = 0.0
                select_running_loss = 0.0
                m_running_loss=0.0

        rmse= validate(net,epoch)
    
    return rmse


def validate(model,epoch):
    global bestauc
    data_loader = ValTestDataLoader('validation')
    net = Net(student_n, exer_n, knowledge_n)
    net = net.to(device)
    print('validating model...')
    data_loader.reset()
    # load model parameters
    net.load_state_dict(model.state_dict())
    net = net.to(device)
    net.eval()
    correct_count, exer_count = 0, 0
    select_correct_count, select_exer_count = 0, 0
    batch_count = 0
    pred_all, label_all = [], []
    select_pred_all, select_label_all = [], []
    while not data_loader.is_end():
        batch_count += 1
        input_stu_ids, input_exer_ids, input_knowledge_embs,input_knowledge_codes, labels,input_prob_type ,input_integrity= data_loader.next_batch()
        input_stu_ids, input_exer_ids, input_knowledge_embs,input_knowledge_codes, labels,input_prob_type ,input_integrity= input_stu_ids.to(device), input_exer_ids.to(device), input_knowledge_embs.to(device),input_knowledge_codes.to(device), labels.to(device),input_prob_type.to(device),input_integrity.to(device)
        output,select_output,select_unobserved_output,ex_m,observed_effect_score,allbasis_m,output_o= net.forward(input_stu_ids, input_exer_ids, input_knowledge_embs,input_knowledge_codes,input_prob_type,input_integrity,epoch,batch_count,train_num=0)
        output = output.view(-1)
        select_observed_labels=torch.ones(len(labels))
        select_unobserved_labels=torch.zeros(len(labels))
        select_labels=torch.cat([select_observed_labels,select_unobserved_labels],dim=0)
        select_output=select_output.view(-1)
        select_unobserved_output=select_unobserved_output.view(-1)
        # compute accuracy
        for i in range(len(labels)):
            if (labels[i] == 1 and output[i] > 0.5) or (labels[i] == 0 and output[i] < 0.5):
                correct_count += 1
            if(select_output[i]>0.5):
                select_correct_count+=1 
            if(select_unobserved_output[i]<=0.5):
                select_correct_count+=1   
        exer_count += len(labels)
        select_exer_count+=len(labels)*2
        pred_all += output.to(torch.device('cpu')).tolist()
        label_all += labels.to(torch.device('cpu')).tolist()
        select_pred_all += select_output.to(torch.device('cpu')).tolist()
        select_pred_all += select_unobserved_output.to(torch.device('cpu')).tolist()
        select_label_all += select_labels.to(torch.device('cpu')).tolist()

    pred_all = np.array(pred_all)
    label_all = np.array(label_all)
    # compute accuracy
    accuracy = correct_count / exer_count
    # compute RMSE
    rmse = np.sqrt(np.mean((label_all - pred_all)**2))
    auc = roc_auc_score(label_all, pred_all)

    select_pred_all = np.array(select_pred_all)
    select_label_all = np.array(select_label_all)
    # compute accuracy
    select_accuracy = select_correct_count / select_exer_count
    # compute RMSE
    select_rmse = np.sqrt(np.mean((select_label_all - select_pred_all)**2))
    select_auc = roc_auc_score(select_label_all, select_pred_all)

    print('epoch= %d, accuracy= %f, rmse= %f, auc= %f' % (epoch, accuracy, rmse, auc))
    print('epoch= %d, accuracy= %f, rmse= %f, auc= %f' % (epoch, select_accuracy, select_rmse, select_auc))
    
    with open('.../TypiCD//data/result/model_val.txt', 'a', encoding='utf8') as f:
        f.write('epoch= %d, accuracy= %f, rmse= %f, auc= %f\n' % (epoch, accuracy, rmse, auc))
    return rmse


def save_snapshot(model, filename):
    f = open(filename, 'wb')
    torch.save(model.state_dict(), f)
    f.close()



def set_seed(seed=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



if __name__ == '__main__':
    bestseed=-1
    if ( ('cuda:' not in args.gpu)):
        print('command:\n\tpython train.py {device} {epoch}\nexample:\n\tpython train.py cuda:0 70')
        exit(1)
    else:
        device = torch.device(args.gpu)
        epoch_n = int(args.epochs)
    
    with open('.../TypiCD/config17.txt') as i_f: 
        i_f.readline()
        set_seed(1)
        student_n, exer_n, knowledge_n = list(map(eval, i_f.readline().split(',')))
        rmse=train()
        with open('.../TypiCD/data/result/model_val.txt', 'a', encoding='utf8') as f:
            f.write('seed=1')








