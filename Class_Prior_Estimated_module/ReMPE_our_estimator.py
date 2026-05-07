import numpy as np
import torch
from torch.utils.data import DataLoader
from data_help import Train_Dataset
import torch.optim as optim
from torch import nn
from tqdm import tqdm
from ResNet import ResNet18, ResNet34,PreActResNet18
import time
from torch.autograd import Variable
import torch.nn.functional as F
from Class_Prior_Estimated_module.MPE_estimator import MPE_ROC

def Re_MPE_our(Pu, Pp, Pn, args, relabel_frac=0.25):

    model_Re_MPE = train_Re_MPE(Pn, Pp, args,batch_size=128,lr=0.01,weight_decay=1e-4,model='ResNet18',epoch=20)
    min_f_idxs, max_f_idxs = generate_new_inputs(model_Re_MPE, Pn, relabel_frac, args)
    estimated_set_A = np.array([ Pu[idx] for idx in min_f_idxs ])
    Pp_Re = np.vstack((Pp,estimated_set_A))
    
    Pu = Pu.reshape(-1, np.prod(Pu.shape[1:])).astype('float64') / 255
    Pp_Re = Pp_Re.reshape(-1, np.prod(Pp_Re.shape[1:])).astype('float64') / 255
    prior = MPE_ROC(Pu, Pp_Re)
    
    return prior

def train_Re_MPE(Pu, Pp, args,batch_size=128,lr=0.01,weight_decay=1e-4,model='ResNet18',epoch=50):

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

    for epoch in range(1, epoch + 1):
        _,current_representation,current_labels = train(model_Re_MPE, train_loader, optimizer, train_ceriation,epoch)

    return  model_Re_MPE    

def train(model, train_loader, optimizer, ceriation,epoch):
    batch_time = AverageMeter('Time', ':6.2f')
    data_time = AverageMeter('Data', ':6.2f')
    losses = AverageMeter('Loss', ':6.4f')
    # progress = ProgressMeter(epoch,[batch_time, data_time, losses])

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

def generate_new_inputs(model, tr_unlabeled_sample, relabel_frac, args):
    
    train_seudo_labels = np.zeros(tr_unlabeled_sample.shape[0]).astype(int)
    train_dataset = Train_Dataset(tr_unlabeled_sample, train_seudo_labels, args.transform_train)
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
        # images = images.cpu().numpy()
        p += probs[:,0].tolist()

    s = cus_sort(p)
 
    return get_anchor_index(s,relabel_frac)

def cus_sort(l):
    d = {i:l[i] for i in range(len(l))}
    s = [(k,d[k]) for k in sorted(d, key=d.get, reverse=False)]
    return s

def get_anchor_index(index_p_list,relabel_frac):

    n = len(index_p_list)
    num_anchors = int(n*relabel_frac)
    min_p = index_p_list[0][1]
    max_p = index_p_list[-1][1]
    min_f_list = []
    max_f_list = []
    for (idx, p) in index_p_list:
        if(len(min_f_list)<num_anchors):
            min_f_list.append(idx)
        else:
            break
    for (idx, p) in reversed(index_p_list):
        if(len(max_f_list)<num_anchors):
            max_f_list.append(idx)
        else:
            break
    return min_f_list, max_f_list   



def create_model(name="ResNet18", input_channel=3, num_classes=2):
    if (name == "ResNet18"):
        model = ResNet18(num_classes,input_channel)
    elif (name == "PreActResNet18"):
        model = PreActResNet18(num_classes,input_channel)
    else:
        model = ResNet34(num_classes,input_channel)

    model.cuda()
    return model    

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