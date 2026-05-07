from __future__ import print_function
import os
import numpy as np
import random
import torchvision.transforms as transforms
from torch.utils.data import Dataset
import PIL.Image as Image


from torchvision.datasets import CIFAR10,MNIST,FashionMNIST,KMNIST


# Datasets are downloaded to MU_OPPO_DATA_DIR (or <repo>/data by default).
# Override via:  export MU_OPPO_DATA_DIR=/path/to/datasets
DEFAULT_DATA_DIR = os.environ.get(
    'MU_OPPO_DATA_DIR',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
)


def load_dataset(dataset_name, data_path=None):

    if data_path is None:
        data_path = DEFAULT_DATA_DIR
    os.makedirs(data_path, exist_ok=True)
    
    if dataset_name == 'MNIST':
        train_set = MNIST(root=data_path, train=True,download=True)
        test_set = MNIST(root=data_path, train=False, download=True)
        trainX = np.array(train_set.data)   #.reshape(60000, 784)
        testX = np.array(test_set.data)    #.reshape(10000, 784)
        # trainX = trainX  #.astype('float32')/255
        # testX = testX   #.astype('float32')/255
        trainY = train_set.targets.numpy()
        testY = test_set.targets.numpy()

        trainY, testY = binarize_mnist_class(trainY, testY)
        prior_test = (testY == 1).sum() / float(len(testY))
        
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
            ])
        input_channel = 1
        
    elif dataset_name == 'FashionMNIST':
        train_set = FashionMNIST(root=data_path, train=True,download=True)
        test_set = FashionMNIST(root=data_path, train=False, download=True)
        trainX = np.array(train_set.data)
        testX = np.array(test_set.data)
        trainY = train_set.targets.numpy()
        testY = test_set.targets.numpy()
        
        trainY, testY = binarize_fashionmnist_class(trainY, testY)
        prior_test = (testY == 1).sum() / float(len(testY))

        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        input_channel = 1


    elif dataset_name == 'KMNIST':
        train_set = KMNIST(root=data_path, train=True,download=True)
        test_set = KMNIST(root=data_path, train=False, download=True)
        trainX = np.array(train_set.data)
        testX = np.array(test_set.data)
        trainY = train_set.targets.numpy()
        testY = test_set.targets.numpy()
        
        trainY, testY = binarize_kmnist_class(trainY, testY)
        prior_test = (testY == 1).sum() / float(len(testY))

        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])

        input_channel = 1

    elif dataset_name == 'CIFAR10':
        train_set = CIFAR10(root=data_path, train=True,download=True)
        test_set = CIFAR10(root=data_path, train=False, download=True)
        trainX = np.array(train_set.data)
        testX = np.array(test_set.data)
        trainY = np.array(train_set.targets)
        testY = np.array(test_set.targets)
        
        trainY, testY = binarize_cifar_class(trainY, testY)
        prior_test = (testY == 1).sum() / float(len(testY))

        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

        input_channel = 3
            
    return trainX, trainY, testX, testY, prior_test, transform_train, input_channel

def binarize_mnist_class(_trainY, _testY):
    trainY = np.ones(len(_trainY), dtype=np.int32).reshape(len(_trainY), 1)
    trainY[_trainY % 2 == 1] = 0
    testY = np.ones(len(_testY), dtype=np.int32).reshape(len(_testY), 1)
    testY[_testY % 2 == 1] = 0
    return trainY, testY

def binarize_cifar_class(_trainY, _testY):

    negative_class = {'automobile':1,'ship':8,'truck':9}
    #negative_class =  {'airplane':0, 'bird':2, 'deer':3, 'dog':4, 'frog':5, 'cat':6, 'horse':7}
    trainY = np.ones(len(_trainY), dtype=np.int32).reshape(len(_trainY), 1)

    for key in negative_class:
        trainY[_trainY ==  negative_class[key]] = 0

    testY = np.ones(len(_testY), dtype=np.int32).reshape(len(_testY), 1)

    for key in negative_class:
        testY[_testY ==  negative_class[key]] = 0

    return trainY, testY


def binarize_fashionmnist_class(_trainY, _testY):
    negative_class = {'Coat':4,'Sandal':5}
    trainY = np.ones(len(_trainY), dtype=np.int32).reshape(len(_trainY), 1)

    for key in negative_class:
        trainY[_trainY ==  negative_class[key]] = 0

    testY = np.ones(len(_testY), dtype=np.int32).reshape(len(_testY), 1)

    for key in negative_class:
        testY[_testY ==  negative_class[key]] = 0

    return trainY, testY

def binarize_kmnist_class(_trainY, _testY):
    negative_class = {'o':0,'su':2,'tsu':3,'na':4,'ha':5,'ma':6,'ya':7}
    trainY = np.ones(len(_trainY), dtype=np.int32).reshape(len(_trainY), 1)

    for key in negative_class:
        trainY[_trainY ==  negative_class[key]] = 0

    testY = np.ones(len(_testY), dtype=np.int32).reshape(len(_testY), 1)

    for key in negative_class:
        testY[_testY ==  negative_class[key]] = 0

    return trainY, testY    


def get_U_sets(sets_number, y_train, thetas, sets_sizes_generation,tau):
    
    set_size = len(y_train) // sets_number
    sets_size = np.ones(sets_number) * set_size
    pos_idx = [i for i, x in enumerate(y_train) if x == 1]
    neg_idx = [i for i, x in enumerate(y_train) if x == 0]
    U_sets = ()
    total_size = sum(sets_size)

    if sets_sizes_generation == 'uniform':

        priors_corr = [bag_size / sum(sets_size) for bag_size in sets_size]
        for i in range(sets_number):
            np.random.shuffle(pos_idx)
            np.random.shuffle(neg_idx)
            n_pos = int(sets_size[i] * thetas[i])
            n_neg = int(sets_size[i] - n_pos)
            cur_set = np.concatenate((pos_idx[:n_pos], neg_idx[:n_neg])).astype(int)
            np.random.shuffle(cur_set)
            U_sets = U_sets + (cur_set,)
        
        thetas_corr=thetas    

    elif sets_sizes_generation == 'random_1':
        
        for i in range(sets_number):
            np.random.shuffle(pos_idx)
            np.random.shuffle(neg_idx)
            n_pos = int(sets_size[i] * thetas[i])
            n_neg = int(sets_size[i] - n_pos)
            cur_set = np.concatenate((pos_idx[:n_pos], neg_idx[:n_neg])).astype(int)
            np.random.shuffle(cur_set)
            U_sets = U_sets + (cur_set,)
        
        new_U_sets=()
        thetas_corr=[]
        select_idx = random.sample(range(sets_number), int(sets_number/2))
        for idx,_ in enumerate(U_sets):
            if idx in select_idx:
                cur_set = np.array(random.sample(list(U_sets[idx]), int(sets_size[idx]*tau)))
                sets_size[idx] = cur_set.shape[0]
                num_postive = len(set(pos_idx) & set(cur_set))

                _thetas = num_postive/sets_size[idx]
                thetas_corr.append(_thetas)
            else:
                cur_set = U_sets[idx]
                thetas_corr.append(thetas[idx])
            
            new_U_sets=new_U_sets+(cur_set,)
            priors_corr = [bag_size / sum(sets_size) for bag_size in sets_size]
    
    elif sets_sizes_generation == 'random_2':
        sets_size = allocation_amount(sets_number, total_size)
        
        assert sum(sets_size) == total_size
        priors_corr = [bag_size / sum(sets_size) for bag_size in sets_size]
        for i in range(sets_number):
            np.random.shuffle(pos_idx)
            np.random.shuffle(neg_idx)
            n_pos = int(sets_size[i] * thetas[i])
            n_neg = int(sets_size[i] - n_pos)
            cur_set = np.concatenate((pos_idx[:n_pos], neg_idx[:n_neg])).astype(int)
            np.random.shuffle(cur_set)
            U_sets = U_sets + (cur_set,)
       
        thetas_corr=thetas        

    return sets_size, U_sets, priors_corr, np.array(thetas_corr)


def allocation_amount(num_people, amount):
    # # 生成小数随机数
    # a = [np.random.uniform(0, amount) for i in range(num_people-1)]
    # 生成整数随机数
    a = [np.random.randint(0, amount) for i in range(num_people-1)]
    a.append(0)
    a.append(amount)
    a.sort()
    b = [a[i+1]-a[i] for i in range(num_people)]  # 列表推导式，计算列表中每两个数之间的间隔
    b = np.array(b)
    return b





class Train_Dataset(Dataset):
    def __init__(self, data, labels, transform=None, target_transform=None):
        self.train_data = np.array(data)
        self.train_labels = np.array(labels)
        self.length = len(self.train_labels)
        self.target_transform = target_transform

        if transform is None:
            self.transform = transforms.ToTensor()
        else:
            self.transform = transform

    def __getitem__(self, index):
        img, target = self.train_data[index], self.train_labels[index]

        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return self.length

    def getData(self):
        return self.train_data, self.train_labels
    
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


