import numpy as np
import time
import itertools
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from ResNet import ResNet18, ResNet34,PreActResNet18
from torch import nn
from torch.autograd import Variable
from Class_Prior_Estimated_module.MPE_estimator import MPE_ROC
from Class_Prior_Estimated_module.Re_MPE_estimator import Re_MPE
from Class_Prior_Estimated_module.BBE_estimator import BBE
from Class_Prior_Estimated_module.ReMPE_our_estimator import Re_MPE_our
from tqdm import tqdm
from data_help import Train_Dataset
from Confident_Example_Collection_module.Fine import fine
from Confident_Example_Collection_module.Small_loss import small_loss
from cleanlab.filter import find_label_issues


def class_prior_Estimated(U_sets,x_train_total,Pp,Pn,args):
    estimate_Pp_prior = []
    if args.Class_Prior_Estimated_module=='MPE':

        Pp = Pp.reshape(-1,np.prod(Pp.shape[1:])).astype('float64') / 255
        Pn = Pn.reshape(-1,np.prod(Pn.shape[1:])).astype('float64') / 255

        for U_set in tqdm(U_sets):
            tilde_value = x_train_total[U_set].reshape(-1, np.prod(x_train_total.shape[1:])).astype('float64') / 255
            prior_p = MPE_ROC(tilde_value, Pp)
            prior_n = MPE_ROC(tilde_value, Pn)
            prior_p = (prior_p+(1-prior_n))/2
            estimate_Pp_prior.append(prior_p)

    elif args.Class_Prior_Estimated_module=='Re_MPE':

        for U_set in U_sets:
            tilde_value = x_train_total[U_set]
            prior_p = Re_MPE(tilde_value, Pp, args)
            prior_n = Re_MPE(tilde_value, Pn, args)
            prior_p = (prior_p+(1-prior_n))/2
            estimate_Pp_prior.append(prior_p)    

    elif args.Class_Prior_Estimated_module=='Re_MPE_our':

        for U_set in tqdm(U_sets):
            tilde_value = x_train_total[U_set]
            prior_p = Re_MPE_our(tilde_value, Pp, Pn, args)
            prior_n = Re_MPE_our(tilde_value, Pn, Pp, args)
            prior_p = (prior_p+(1-prior_n))/2
            estimate_Pp_prior.append(prior_p)  


    elif args.Class_Prior_Estimated_module=='BBE':

        for U_set in U_sets:
            tilde_value = x_train_total[U_set]
            prior_p = BBE(tilde_value, Pp, args, epoch=20)
            prior_n = BBE(tilde_value, Pn, args, epoch=20)
            prior_p = (prior_p+(1-prior_n))/2
            estimate_Pp_prior.append(prior_p)          

    sorted_index = np.argsort(estimate_Pp_prior)
    pair_list = list(itertools.combinations(sorted_index,2))
    pair_ratio = []   
    for pa in pair_list:
        pair_ratio.append(estimate_Pp_prior[pa[1]]-estimate_Pp_prior[pa[0]])
        
    return estimate_Pp_prior,pair_list,pair_ratio        
    
def enhance_class_prior_Estimated(estimate_Pp_prior,pair_list,pair_ratio,args,U_sets,x_train,y_train):
    record_prior = np.array(estimate_Pp_prior)
    idx = np.argsort(pair_ratio)
    for i in range(args.ECCPE_pair_num):
        pair = pair_list[idx[-(i+1)]]
        print(pair)
        if pair == args.assumption_pair:
            continue
        else:
            
            Pp_tilde_index = U_sets[pair[1]]
            Pn_tilde_index = U_sets[pair[0]]
            Pp_tilde = x_train[Pp_tilde_index]
            Pn_tilde = x_train[Pn_tilde_index]
            Pp_tilde_true_label = y_train[Pp_tilde_index]
            Pn_tilde_true_label = y_train[Pn_tilde_index]
        
            Pp,Pn = select_confident_sample(Pp_tilde,Pn_tilde,Pp_tilde_true_label,Pn_tilde_true_label,args)

            estimate_Pp_prior_pair,_,_ = class_prior_Estimated(U_sets,x_train,Pp,Pn,args)

            print('Pp_prior_pair:',estimate_Pp_prior_pair)
            estimate_Pp_prior_pair_error = np.mean(abs(np.array(args.True_Pi)-np.array(estimate_Pp_prior_pair)))
            print('pair_error:',estimate_Pp_prior_pair_error)
            record_prior = np.vstack((record_prior,np.array(estimate_Pp_prior_pair)))

            estimate_Pp_prior = record_prior.sum(0)/record_prior.shape[0]
            estimate_Pp_prior_error = np.mean(abs(np.array(args.True_Pi)-np.array(estimate_Pp_prior)))
            print('estimate_Pp_prior:',estimate_Pp_prior)
            print('estimate_Pp_prior_error:',estimate_Pp_prior_error)

    return  estimate_Pp_prior,estimate_Pp_prior_error      

def enhance_class_prior_Estimated_without_confident(estimate_Pp_prior,pair_list,pair_ratio,args,U_sets,x_train,y_train):
    record_prior = np.array(estimate_Pp_prior)
    idx = np.argsort(pair_ratio)[::-1]
    for i in range(args.ECCPE_pair_num):
        pair = pair_list[idx[-(i+1)]]
        print(pair)
        if pair == args.assumption_pair:
            continue
        else:
            
            Pp_tilde_index = U_sets[pair[1]]
            Pn_tilde_index = U_sets[pair[0]]
            Pp_tilde = x_train[Pp_tilde_index]
            Pn_tilde = x_train[Pn_tilde_index]
            Pp_tilde_true_label = y_train[Pp_tilde_index]
            Pn_tilde_true_label = y_train[Pn_tilde_index]
        
            # Pp,Pn = select_confident_sample(Pp_tilde,Pn_tilde,Pp_tilde_true_label,Pn_tilde_true_label,args)
            Pp = Pp_tilde
            Pn = Pn_tilde

            estimate_Pp_prior_pair,_,_ = class_prior_Estimated(U_sets,x_train,Pp,Pn,args)

            print('Pp_prior_pair:',estimate_Pp_prior_pair)
            estimate_Pp_prior_pair_error = np.mean(abs(np.array(args.True_Pi)-np.array(estimate_Pp_prior_pair)))
            print('pair_error:',estimate_Pp_prior_pair_error)
            record_prior = np.vstack((record_prior,np.array(estimate_Pp_prior_pair)))

            estimate_Pp_prior = record_prior.sum(0)/record_prior.shape[0]
            estimate_Pp_prior_error = np.mean(abs(np.array(args.True_Pi)-np.array(estimate_Pp_prior)))
            print('estimate_Pp_prior:',estimate_Pp_prior)
            print('estimate_Pp_prior_error:',estimate_Pp_prior_error)

    return  estimate_Pp_prior,estimate_Pp_prior_error      

def select_confident_sample(Pp_tilde,Pn_tilde,Pp_tilde_true_label,Pn_tilde_true_label,args,batch_size=128,lr=0.01,weight_decay=1e-4,model='ResNet18'):
    
    train_data = np.vstack((Pp_tilde, Pn_tilde)).astype('uint8')
    train_seudo_labels = np.hstack((np.ones(Pp_tilde.shape[0]).astype(int), np.zeros(Pn_tilde.shape[0]).astype(int)))
    train_true_Labels = np.vstack((Pp_tilde_true_label, Pn_tilde_true_label)).reshape(-1,)
    perm = np.random.permutation(len(train_data))
    train_data=train_data[perm]
    train_seudo_labels=train_seudo_labels[perm]
    train_true_Labels=train_true_Labels[perm]
    train_dataset = Train_Dataset(train_data, train_seudo_labels, args.transform_train)
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True, drop_last=True)

    model = create_model(name=model,input_channel=args.input_channel)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    ceriation = nn.CrossEntropyLoss(reduction='none').cuda()
    train_ceriation = ceriation

    for epoch in tqdm(range(args.warmup)):
        losses,current_representation,pred_probs,current_labels = train(model, train_loader, optimizer, train_ceriation)
        # print('epoch',epoch,'loss:',str(losses.mean()))
    
    if args.Confident_Example_Collection_module == 'FINE':
        confident_indexs = fine(current_representation, current_labels, p_threshold=0.5)

    elif args.Confident_Example_Collection_module == 'Small_Loss':
        confident_indexs = small_loss(losses,current_labels,p_threshold=0.5)

    elif args.Confident_Example_Collection_module == 'Confident_Learning':
        ordered_label_issues = find_label_issues(labels=current_labels,pred_probs=pred_probs,return_indices_ranked_by='self_confidence',n_jobs=1)
        confident_indexs = np.delete(range(0,current_labels.shape[0]), ordered_label_issues)
 
    Pp_indexs = []
    Pn_indexs = []
    confident_correct_num = 0
    for i in confident_indexs:
        if train_seudo_labels[i] == 1:
            Pp_indexs.append(i)
            if train_true_Labels[i] == 1:
                confident_correct_num += 1
                
        elif train_seudo_labels[i] == 0:
            Pn_indexs.append(i)
            if train_true_Labels[i] == 0:
                confident_correct_num += 1
                
    Pp = train_data[Pp_indexs]   
    Pn = train_data[Pn_indexs]
    print("Finish! Collection Accuracy:", round(confident_correct_num / len(confident_indexs) * 100, 2), str(confident_correct_num) +'/'+str(len(confident_indexs)))

    return Pp,Pn

def create_model(name="ResNet18", input_channel=3, num_classes=2):
    if (name == "ResNet18"):
        model = ResNet18(num_classes,input_channel)
    elif (name == "PreActResNet18"):
        model = PreActResNet18(num_classes,input_channel)
    else:
        model = ResNet34(num_classes,input_channel)

    model.cuda()
    return model

def train(model, train_loader, optimizer, ceriation):

    model.train()
    representations=[]
    losses=[]
    current_label=[]
    probs = []

    for i, (images, labels) in enumerate(train_loader):

        images = Variable(images).cuda()
        labels = Variable(labels).cuda()
        representation,logist = model(images)
        
        # calulate confident probability
        pre_prob = torch.softmax(logist,1)

        # calulate loss value
        loss = ceriation(logist, labels.long())
        loss_mean = loss.mean()

        representations.append(representation.detach().cpu())
        current_label.append(labels.cpu())
        losses.append(loss.detach().cpu())
        probs.append(pre_prob.detach().cpu())

        optimizer.zero_grad()
        loss_mean.backward()
        optimizer.step()
    
    representations = torch.cat(representations, dim=0)
    current_label = torch.cat(current_label, dim=0)
    losses = torch.cat(losses, dim=0)
    probs = torch.cat(probs, dim=0)
    
    return losses.numpy(),representations.numpy(),probs.numpy(),current_label.numpy()  
