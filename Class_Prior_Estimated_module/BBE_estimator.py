import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from data_help import Train_Dataset
from torch.autograd import Variable
import time
from ResNet import ResNet18, ResNet34,PreActResNet18
import torch.optim as optim
from torch import nn
from tqdm import tqdm
import random

def BBE(Pu, Pp, args, epoch=50):

    Pp_valid, Pp_train  = split(Pp,shuffle=True,ratio=0.2)
    Pu_valid, Pu_train  = split(Pu,shuffle=True,ratio=0.2)

    model = train_BBE(Pu_train, Pp_train, args,batch_size=128,lr=0.01,weight_decay=1e-4,model='ResNet18',epoch=epoch)
    
    pdata_probs = probs_gen(model,Pp_valid,args)
    udata_probs = probs_gen(model,Pu_valid,args)
    mpe_estimate, lower_cfb, upper_cfb = bbe(pdata_probs, udata_probs)
    
    return mpe_estimate

def split(full_data,shuffle=False,ratio=0.2):
    index = np.array(range(0,full_data.shape[0]))
    n_total = full_data.shape[0]
    offset = int(n_total * ratio)
    if n_total==0 or offset<1:
        return [],full_data
    if shuffle:
        index = np.random.permutation(full_data.shape[0])

    sublist_1 = full_data[index][:offset]
    sublist_2 = full_data[index][offset:]
    return sublist_1,sublist_2


def train_BBE(Pu, Pp, args,batch_size=128,lr=0.01,weight_decay=1e-4,model='ResNet18',epoch=50):

    train_data = np.vstack((Pp, Pu)).astype('uint8')
    train_seudo_labels = np.hstack((np.ones(Pp.shape[0]).astype(int), np.zeros(Pu.shape[0]).astype(int)))
    
    perm = np.random.permutation(len(train_data))
    train_data=train_data[perm]
    train_seudo_labels=train_seudo_labels[perm]
    train_dataset = Train_Dataset(train_data, train_seudo_labels, args.transform_train)
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True, drop_last=True)
    model_Re_MPE = create_model(name=model,input_channel=args.input_channel)
    optimizer = optim.SGD(model_Re_MPE.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    ceriation = nn.CrossEntropyLoss().cuda()
    train_ceriation = ceriation

    for epoch in tqdm(range(1, epoch + 1)):
        _,current_representation,current_labels = train(model_Re_MPE, train_loader, optimizer, train_ceriation,epoch)

    return  model_Re_MPE    


def bbe(pdata_probs, udata_probs):

    p_indices = np.argsort(pdata_probs)
    sorted_p_probs = pdata_probs[p_indices]
    u_indices = np.argsort(udata_probs)
    sorted_u_probs = udata_probs[u_indices]
    # sorted_u_targets = udata_targets[u_indices]

    sorted_u_probs = sorted_u_probs[::-1]
    sorted_p_probs = sorted_p_probs[::-1]
    # sorted_u_targets = sorted_u_targets[::-1]
    num = len(sorted_u_probs)

    estimate_arr = []

    upper_cfb = []
    lower_cfb = []            

    i = 0
    j = 0
    num_u_samples = 0

    while (i < num):
        start_interval =  sorted_u_probs[i]   
        k = i 
        if (i<num-1 and start_interval> sorted_u_probs[i+1]): 
            pass
        else: 
            i += 1
            continue
        # if (sorted_u_targets[i]==1):
        #     num_u_samples += 1

        while ( j<len(sorted_p_probs) and sorted_p_probs[j] >= start_interval):
            j+= 1

        if j>1 and i > 1:
            t = (i)*1.0*len(sorted_p_probs)/j/len(sorted_u_probs)
            estimate, lower , upper = DKW_bound(i, j, t, len(sorted_u_probs), len(sorted_p_probs))
            estimate_arr.append(estimate)
            upper_cfb.append( upper)
            lower_cfb.append( lower)
        i+=1

    if (len(upper_cfb) != 0): 
        idx = np.argmin(upper_cfb)
        mpe_estimate = estimate_arr[idx]

        return mpe_estimate, lower_cfb, upper_cfb
    else: 
        return 0.0, 0.0, 0.0


def DKW_bound(x,y,t,m,n,delta=0.1, gamma= 0.01):

    temp = np.sqrt(np.log(1/delta)/2/n) + np.sqrt(np.log(1/delta)/2/m)
    bound = temp*(1+gamma)/(y/n)

    estimate = t

    return estimate, t - bound, t + bound        

def train(model, train_loader, optimizer, ceriation,epoch):
    batch_time = AverageMeter('Time', ':6.2f')
    data_time = AverageMeter('Data', ':6.2f')
    losses = AverageMeter('Loss', ':6.4f')
    progress = ProgressMeter(epoch,[batch_time, data_time, losses])

    model.train()

    end = time.time()
    
    feature=[]
    feature_current_label=[]

    for i, (images, labels) in enumerate(train_loader):
        # measure data loading time

        data_time.update(time.time() - end)

        images = Variable(images).cuda()
        labels = Variable(labels).cuda()

        representation,logist = model(images)
        
        feature.append(representation.detach().cpu())
        feature_current_label.append(labels.cpu())
        
        loss = ceriation(logist, labels.long())
        loss_mean = loss.mean()
        losses.update(loss.mean().item(), images[0].size(0))

        optimizer.zero_grad()
        loss_mean.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()
    
    feature = torch.cat(feature, dim=0)
    feature_current_label = torch.cat(feature_current_label, dim=0)    

    # progress.display(0)
    return losses.avg,feature,feature_current_label

def probs_gen(model,data,args):
    train_seudo_labels = np.zeros(data.shape[0]).astype(int)
    train_dataset = Train_Dataset(data, train_seudo_labels, args.transform_train)
    train_loader = DataLoader(dataset=train_dataset, batch_size=128, shuffle=True, pin_memory=True, drop_last=True)

    # swith model to to eval mode
    model.eval()

    p = []
    for i, (images, labels) in enumerate(train_loader):
        
        images = Variable(images).cuda()
        # get the posterior probabilites
        with torch.no_grad():
            _,logist = model(images)

        # oh_labels = one_hot_embedding(targets,2).numpy()
        probs = F.softmax(logist, dim=1).cpu().data.numpy()
        images = images.cpu().numpy()
        p += probs[:,1].tolist()

    return np.array(p)    


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {avg' + self.fmt + '}'
        return fmtstr.format(**self.__dict__)    

class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'     



def create_model(name="ResNet18", input_channel=3, num_classes=2):
    if (name == "ResNet18"):
        model = ResNet18(num_classes,input_channel)
    elif (name == "PreActResNet18"):
        model = PreActResNet18(num_classes,input_channel)
    else:
        model = ResNet34(num_classes,input_channel)

    model.cuda()
    return model                  