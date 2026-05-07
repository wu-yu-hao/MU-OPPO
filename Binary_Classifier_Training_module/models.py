import numpy as np
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Activation, Input, GlobalAveragePooling2D, Lambda
from tensorflow.keras.layers import Dropout, Conv2D, add
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras import regularizers, initializers
from tensorflow.keras.callbacks import Callback
from Binary_Classifier_Training_module.loss import get_mmc_loss
from tensorflow.keras.utils import to_categorical

class BaseModel():
    def compile_model(self, model, base_model, Pi, priors_corr, prior_test, mode, args):
        if mode == 'Um_SSC':
            model.compile(loss='categorical_crossentropy', optimizer=self.optimizer)
        elif mode == 'MMC_BER':
            training_loss = get_mmc_loss('logistic', Pi, prior=0.5, correct_mode='unbiased')
            model.compile(loss=training_loss, optimizer=self.optimizer)
        elif mode == 'MMC_uu':
            training_loss = get_mmc_loss('logistic', Pi, prior=prior_test, correct_mode='unbiased')
            model.compile(loss=training_loss, optimizer=self.optimizer)
        elif mode == 'MMC_uu_nn':
            training_loss = get_mmc_loss('logistic', Pi, prior=prior_test, correct_mode='nn', LReLU = 0)
            model.compile(loss=training_loss, optimizer=self.optimizer)
        else:
            raise NotImplementedError
        self.model = model
        self.base_model = base_model

    def fit_model(self, U_sets, x_train_total, batch_size, epochs, x_test, y_test, Pi, priors_corr, prior_test, mode):
        test_loss = TestLoss(self.base_model, x_test, y_test, mode)
        X_train = x_train_total[U_sets[0],:]
        Y_train = np.zeros(len(X_train), dtype=np.int32).reshape(len(X_train), 1)
        for i in range(1, len(Pi)):
            X_train = np.concatenate((X_train, x_train_total[U_sets[i]]))
            Y_train = np.concatenate((Y_train, i * np.ones((len(U_sets[i]), 1))))
        print(X_train.shape)
        perm = np.random.permutation(len(Y_train))
        X_train, Y_train = X_train[perm], Y_train[perm]
        if mode == 'Um_SSC':
            Y_train = to_categorical(Y_train)
        h = self.model.fit(X_train,
                  Y_train,
                  batch_size=batch_size,
                  epochs=epochs,
                  verbose=1,
                  callbacks=[test_loss])
        loss_test = test_loss.test_losses
        return h.history, loss_test


class MultiLayerPerceptron(BaseModel):
    def __init__(self, dataset, sets, set_sizes, Pi, mode,args,
                 weight_decay=1e-4):
        self.sets = sets
        self.set_sizes = set_sizes
        self.Pi = Pi
        self.mode = mode
        self.weight_decay = weight_decay
        self.dataset = dataset
        self.optimizer = None
        self.args=args

    def adaption_layer(self, g):
        c = 0
        d = 0
        output = []
        sets = len(self.Pi)
        for i in range(sets):
            c += self.priors_corr[i] * (self.Pi[i] - self.prior_test)
            d += (1 - self.Pi[i]) * self.priors_corr[i] * self.prior_test
        for i in range(sets):
            a = self.priors_corr[i] * (self.Pi[i] - self.prior_test)
            b = (1 - self.Pi[i]) * self.prior_test * self.priors_corr[i]
            output.append((a * g + b) / (c * g + d))
        res = K.concatenate(output, axis = 1)
        return res

    def build_model(self, priors_corr, prior_test, Pi, input_shape, mode):
        self.prior_test = prior_test
        self.priors_corr = priors_corr
        self.Pi = Pi
        input = Input(shape=input_shape)

        x = Dropout(0.2, input_shape = input_shape)(input)
        x = Dense(300, use_bias=False, input_shape=input_shape,
                  kernel_initializer=initializers.lecun_normal(seed=1),
                  kernel_regularizer=regularizers.l2(self.weight_decay))(input)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = Dropout(0.2)(x)
        x = Dense(300, use_bias=False,
                  kernel_initializer=initializers.lecun_normal(seed=1),
                  kernel_regularizer=regularizers.l2(self.weight_decay))(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = Dropout(0.2)(x)
        x = Dense(300, use_bias=False,
                  kernel_initializer=initializers.lecun_normal(seed=1),
                  kernel_regularizer=regularizers.l2(self.weight_decay))(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = Dropout(0.2)(x)
        x = Dense(300, use_bias=False,
                  kernel_initializer=initializers.lecun_normal(seed=1),
                  kernel_regularizer=regularizers.l2(self.weight_decay))(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        
        if mode == 'Um_SSC':
            g = Dense(1, use_bias=True,
                  kernel_initializer=initializers.lecun_normal(seed=1),
                  activation = 'sigmoid',
                  name = "base_model")(x)
            base_model = Model(inputs=input, outputs=g)
            g_bar = Lambda(self.adaption_layer, name = "last_layer")(g)
            model = Model(inputs=input, outputs=g_bar)
        else:
            output = Dense(1, use_bias=True,
                   kernel_initializer=initializers.lecun_normal(seed=1))(x)
            model = Model(inputs=input, outputs=output)
            base_model = model
        
        self.compile_model(model=model,
                  base_model=base_model,
                  Pi=self.Pi,
                  priors_corr = priors_corr,
                  prior_test = prior_test,
                  mode=self.mode,
                  args=self.args
                  )
        
class Resnet32Model(BaseModel):
    def __init__(self, dataset, sets, set_sizes, Pi, mode,args,
                 weight_decay=1e-4):
        self.sets = sets
        self.set_sizes = set_sizes
        self.Pi = Pi
        self.mode = mode
        self.weight_decay = weight_decay
        self.dataset = dataset
        self.optimizer = None
        self.args=args
        
    def adaption_layer(self, g):
        c = 0
        d = 0
        output = []
        sets = len(self.Pi)
        for i in range(sets):
            c += self.priors_corr[i] * (self.Pi[i] - self.prior_test)
            d += (1 - self.Pi[i]) * self.priors_corr[i] * self.prior_test
        for i in range(sets):
            a = self.priors_corr[i] * (self.Pi[i] - self.prior_test)
            b = (1 - self.Pi[i]) * self.prior_test * self.priors_corr[i]
            output.append((a * g + b) / (c * g + d))
        res = K.concatenate(output, axis = 1)
        return res

    def build_model(self, priors_corr, prior_test, Pi, input_shape, mode):
        self.prior_test = prior_test
        self.priors_corr = priors_corr
        self.Pi = Pi
        def residual_network(img_input, classes_num=1, stack_n=5, mode="Um_SSC"):
            def residual_block(x, o_filters, increase=False):
                stride = (1, 1)
                if increase:
                    stride = (2, 2)

                o1 = Activation('relu')(BatchNormalization(momentum=0.9, epsilon=1e-5)(x))
                conv_1 = Conv2D(o_filters, kernel_size=(3, 3), strides=stride, padding='same',
                                kernel_initializer=initializers.he_normal(seed=1),
                                kernel_regularizer=regularizers.l2(self.weight_decay))(o1)
                o2 = Activation('relu')(BatchNormalization(momentum=0.9, epsilon=1e-5)(conv_1))
                conv_2 = Conv2D(o_filters, kernel_size=(3, 3), strides=(1, 1), padding='same',
                                kernel_initializer=initializers.he_normal(seed=1),
                                kernel_regularizer=regularizers.l2(self.weight_decay))(o2)
                if increase:
                    projection = Conv2D(o_filters, kernel_size=(1, 1), strides=(2, 2), padding='same',
                                        kernel_initializer=initializers.he_normal(seed=1),
                                        kernel_regularizer=regularizers.l2(self.weight_decay))(o1)
                    block = add([conv_2, projection])
                else:
                    block = add([conv_2, x])
                return block

            # build model ( total layers = stack_n * 3 * 2 + 2 )
            # stack_n = 5 by default, total layers = 32
            # input: 32x32x3 output: 32x32x16
            x = Conv2D(filters=16, kernel_size=(3, 3), strides=(1, 1), padding='same',
                       kernel_initializer=initializers.he_normal(seed=1),
                       kernel_regularizer=regularizers.l2(self.weight_decay))(img_input)

            # input: 32x32x16 output: 32x32x16
            for _ in range(stack_n):
                x = residual_block(x, 16, False)

            # input: 32x32x16 output: 16x16x32
            x = residual_block(x, 32, True)
            for _ in range(1, stack_n):
                x = residual_block(x, 32, False)

            # input: 16x16x32 output: 8x8x64
            x = residual_block(x, 64, True)
            for _ in range(1, stack_n):
                x = residual_block(x, 64, False)

            x = BatchNormalization(momentum=0.9, epsilon=1e-5)(x)
            x = Activation('relu')(x)
            x = GlobalAveragePooling2D()(x)

            # input: 64 output: 1
            if mode == "Um_SSC":
                x = Dense(classes_num, activation = 'sigmoid', 
                          kernel_initializer=initializers.he_normal(seed=1), 
                          name = "base_model")(x)
            else:
                x = Dense(classes_num, 
                          kernel_initializer=initializers.he_normal(seed=1), 
                          name = "base_model")(x)
            return x
        
        

        if mode == "Um_SSC":
            img_input = Input(shape=input_shape)
            g = residual_network(img_input, classes_num=1, stack_n=5, mode = mode)
            base_model = Model(inputs=img_input, outputs=g)
            g_bar = Lambda(self.adaption_layer, name = "last_layer")(g)
            model = Model(inputs=img_input, outputs=g_bar)
        else :
            img_input = Input(shape=input_shape)
            g = residual_network(img_input, classes_num=1, stack_n=5, mode = mode)
            model = Model(inputs=img_input, outputs=g)
            base_model = model

        self.compile_model(model=model,
                  base_model=base_model,
                  Pi=self.Pi,
                  priors_corr = priors_corr,
                  prior_test = prior_test,
                  mode=self.mode,
                  args=self.args
                  )
# Test risk by 01-loss
class TestLoss(Callback):
    def __init__(self, base_model, x_test, y_test, mode):
        self.base_model = base_model
        self.x_test = x_test
        self.y_test = y_test
        self.mode = mode

    def on_train_begin(self, logs={}):
        self.test_losses = []

    def on_epoch_end(self, epoch, logs={}):
        perm = np.random.permutation(len(self.x_test))
        self.x_test, self.y_test = self.x_test[perm], self.y_test[perm]
        nb_y_test = np.size(self.y_test)
        y_test_pred_base = self.base_model.predict(self.x_test, batch_size=1000)
        if self.mode == 'Um_SSC':
            y_test_pred = (y_test_pred_base >= 1/2) + 0
        else:
            y_test_pred = (y_test_pred_base >= 0) + 0
        test_loss = np.sum(np.not_equal(y_test_pred, self.y_test).astype(np.int32)) / nb_y_test
        self.test_losses.append(test_loss)

        print("\n Test loss: %f" % (test_loss))
        print("============================================================================")