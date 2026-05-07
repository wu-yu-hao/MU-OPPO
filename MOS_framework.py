import time
import argparse
import numpy as np
from data_help import load_dataset, get_U_sets
from tools import select_confident_sample,class_prior_Estimated,enhance_class_prior_Estimated
from Binary_Classifier_Training_module.train import binary_classifier
import os

def get_args():
    parser = argparse.ArgumentParser(description='',formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--write_log', type=bool, default=True)
    parser.add_argument('--use_true_prior', type=bool, default=False)
    parser.add_argument('--sets_number', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--sets_sizes_generation', type=str, default="uniform", choices=['uniform','random_1','random_2'])
    parser.add_argument('--tau', default=0.2, type=float,help='the argument of random 1 bag generation')
    parser.add_argument('--dataset', type=str, default='MNIST', choices=['MNIST','FashionMNIST','KMNIST','CIFAR10'])
    parser.add_argument('--Framework', type=str, default='ECCPE',choices=['ECCPE','CCPE'])
    parser.add_argument('--ECCPE_pair_num', type=int, default=4)
    parser.add_argument('--Confident_Example_Collection_module', type=str, default='Small_Loss',choices=['FINE','Small_Loss','Confident_Learning'])
    parser.add_argument('--Class_Prior_Estimated_module', type=str, default='Re_MPE_our',choices=['MPE','Re_MPE','BBE','Re_MPE_our'])
    parser.add_argument('--Binary_Classifier_Training_module', type=str, default='MMC_uu_nn',choices=['Um_SSC','MMC_uu_nn', 'MMC_uu','MMC_BER'])

    # warm-up classifier args
    parser.add_argument('--warmup', default=10, type=int, help='warmup epochs, default is 10')
    args = parser.parse_args()
    return args
    

def exp(args):

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id

    # Seed every RNG that affects U-set sampling, warm-up training, MPE
    # inner randomness, GMM init, and TF graph init. Without this --seed
    # was effectively a no-op.
    import random as _py_random
    _py_random.seed(args.seed)
    np.random.seed(args.seed)
    try:
        import torch as _torch
        _torch.manual_seed(args.seed)
        if _torch.cuda.is_available():
            _torch.cuda.manual_seed_all(args.seed)
    except ImportError:
        pass
    try:
        import tensorflow as _tf
        _tf.random.set_seed(args.seed)
    except ImportError:
        pass

    #Get Image Data, the Y label just to check the accuracy of confident sample selection
    x_train, y_train, x_test, y_test, args.prior_test, transform_train, input_channel = load_dataset(args.dataset)
    args.input_channel = input_channel
    args.transform_train = transform_train

    #uniform Generate True Priors Pi
    args.True_Pi = np.linspace(0.1, 0.9, num=args.sets_number)

    #Set generation 
    args.sets_size, U_sets, priors_corr, args.True_Pi  = get_U_sets(args.sets_number, y_train, args.True_Pi, args.sets_sizes_generation, args.tau)
    
    if args.use_true_prior == False:
        #assumed pair and numerical order
        args.assumption_pair = (args.True_Pi.argmin(),args.True_Pi.argmax())
        args.assumption_condition = {'larger_Pi':args.assumption_pair[1],'littler_Pi':args.assumption_pair[0]}

        print('Data prepared!')
        print("Set number: {}".format(args.sets_number))
        print("Set sizes: {}".format(args.sets_size))
        print("True class priors: {}".format(args.True_Pi))
        print("True test class prior: {}".format(args.prior_test))
        print("Assumed pairwise comparison: Pi_{} > Pi_{}".format(args.assumption_pair[1],args.assumption_pair[0]))

        #----------------------------------------------------- pseudo label assignment -----------------------------------------------------#
        Pp_tilde_index = U_sets[args.assumption_condition['larger_Pi']]
        Pn_tilde_index = U_sets[args.assumption_condition['littler_Pi']]
        Pp_tilde = x_train[Pp_tilde_index]
        Pn_tilde = x_train[Pn_tilde_index]
        Pp_tilde_true_label = y_train[Pp_tilde_index]
        Pn_tilde_true_label = y_train[Pn_tilde_index]
        print('Pseudo-Label Assigned')

        #----------------------------------------------------- confident example collection -----------------------------------------------------#
        print('Confident-Example collecting:',args.Confident_Example_Collection_module)
        Pp,Pn = select_confident_sample(Pp_tilde,Pn_tilde,Pp_tilde_true_label,Pn_tilde_true_label,args)

        #----------------------------------------------------- class prior estimation -----------------------------------------------------#
        print('Class-Prior Estimating:',args.Class_Prior_Estimated_module)
        estimate_Pp_prior,pair_list,pair_ratio = class_prior_Estimated(U_sets,x_train,Pp,Pn,args)
        estimate_Pp_prior_error = np.mean(abs(args.True_Pi-np.array(estimate_Pp_prior)))
        print('Estimated class priors:',estimate_Pp_prior)
        print('Estimated error:',estimate_Pp_prior_error)
        
        if args.Framework == 'ECCPE':
            print('Enhanced Class-Prior Estimating')
            estimate_Pp_prior,estimate_Pp_prior_error = enhance_class_prior_Estimated(estimate_Pp_prior,pair_list,pair_ratio,args,U_sets,x_train,y_train)
            print('Enhanced Estimated class priors:',estimate_Pp_prior)
            print('Enhanced Estimated error:',estimate_Pp_prior_error)
    
    elif args.use_true_prior == True:
        estimate_Pp_prior = args.True_Pi
        estimate_Pp_prior_error = 0.0
        print('using True class prior:', estimate_Pp_prior)
    #----------------------------------------------------- classifier training with estimated class priors -----------------------------------------------------#
    print('Training binary classification:',args.Binary_Classifier_Training_module)
    Test_accuracy = binary_classifier(args.Binary_Classifier_Training_module,estimate_Pp_prior,args,priors_corr,U_sets,x_train,x_test,y_test)
    return estimate_Pp_prior_error,Test_accuracy


if __name__ == '__main__':
    args = get_args()
    
    print("Dataset: {}".format(args.dataset))
    t = time.time()
    estimate_Pp_prior_error,Test_accuracy = exp(args)
    print('Estimation error:',estimate_Pp_prior_error,'Test accuracy:',Test_accuracy)
    print("Elapsed time is",str(time.time() - t),"seconds")   