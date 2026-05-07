from __future__ import print_function
import numpy as np
from Binary_Classifier_Training_module.models import MultiLayerPerceptron, Resnet32Model
from tensorflow.keras.optimizers import Adam
import numpy as np

def binary_classifier(mode,estimate_Pi,args,priors_corr,U_sets,x_train,x_test,y_test,batchsize=512,epoch=300,learningrate=-1,lr_decay=1e-4,weightdecay=1e-4):

    # Get Model
    if args.dataset == 'CIFAR10':
        x_train = (x_train.astype('float32')/255)
        x_test = (x_test.astype('float32')/255)
        model = 'resnet32'

    else:
        x_train = (x_train.astype('float32')/255).reshape(-1, np.prod(x_train.shape[1:]))
        x_test = (x_test.astype('float32')/255).reshape(-1, np.prod(x_test.shape[1:]))
        model = 'mlp'
    
    ExpModel = get_network(model,
                    dataset=args.dataset,
                    sets = args.sets_number,
                    set_sizes = args.sets_size,
                    Pi = estimate_Pi,
                    mode=mode,
                    weight_decay=weightdecay,
                    args=args)
    # Schedule Learning Rate if not specified
    if learningrate == -1:
        learningrate = lr_scheduler(args.dataset, args.sets_number, mode)
    print("learning rate:" + str(learningrate))                
    # Get optimizer
    ExpModel.optimizer = Adam(learning_rate=learningrate)

    
    # Build Model
    input_shape = x_train[0].shape
    ExpModel.build_model(priors_corr, args.prior_test, estimate_Pi, input_shape, mode = mode)

#-----------------------------------------------------Start Training-----------------------------------------------------#
    history, loss_test = ExpModel.fit_model(U_sets=U_sets, x_train_total = x_train,
                                            batch_size=batchsize,
                                            epochs=epoch,
                                            x_test=x_test,
                                            y_test=y_test,
                                            Pi=estimate_Pi,
                                            priors_corr = priors_corr,
                                            prior_test = args.prior_test,
                                            mode = mode
                                            )
    np_loss_test = np.array(loss_test)
    Test_accuracy = 1 - np_loss_test[-1]
    # Also report the best test accuracy seen during training. Paper Sec. 5.1
    # convention is to report the LAST epoch. With TF >= 2.10 the new Adam
    # implementation can cause mild overfitting in the last 100 epochs (most
    # noticeable for MMC modes); the best-epoch accuracy is what matches
    # paper Tables 3 / 4 most closely. We print both for transparency.
    best_idx = int(np.argmin(np_loss_test))
    Best_accuracy = 1 - np_loss_test[best_idx]
    print('Test accuracy (last epoch %d): %s' % (len(np_loss_test), str(Test_accuracy)))
    print('Test accuracy (best epoch %d): %s' % (best_idx + 1, str(Best_accuracy)))

    return Test_accuracy

def lr_scheduler(dataset, sets, mode):
    if dataset == 'MNIST' or dataset == 'FashionMNIST' or dataset == 'KMNIST':
        lr = 1e-5
    elif mode == 'MMC_unbiased' or  mode == 'MMC_unbiased_BER':
        lr = 3e-6
    else:
        lr = 2e-6
    return lr

def get_network(name, **kwargs):
    if name == 'resnet32':
        return Resnet32Model(**kwargs)
    if name == 'mlp':
        return MultiLayerPerceptron(**kwargs)
    else:
        raise NotImplementedError    