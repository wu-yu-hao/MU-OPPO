import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K

def get_mmc_loss(loss_type, Pi, prior, correct_mode = "unbiased", LReLU = 0):
    def sigmoid_loss(x):
        condition = tf.less_equal(x, 0)
        loss_val = tf.where(condition,
                            1. / (1. + tf.exp(x)),
                            tf.exp(-x) / (1. + tf.exp(-x)))
        return loss_val

    def log_loss(x):
        return tf.nn.softplus(-x)

    def make_loss(loss_name, y):
        if loss_name == 'sigmoid':
            return sigmoid_loss(y)
        elif loss_name == 'logistic':
            return log_loss(y)
        else:
            ValueError("Loss name {} is unknown.".format(loss_name))

    #Pair All Sets
    n = len(Pi)
    idx = sorted([[p, i] for i, p in enumerate(Pi)])
    weights_pos = np.ones(n)
    weights_neg = np.ones(n)
    weights_comb = np.ones(n)

    for i in range(n // 2):
        Pi1 = idx[i][0]
        Pi2 = idx[n - 1 - i][0]
        
        p = idx[i][1]
        q = idx[n - 1 - i][1]
        weights_pos[p] = tf.cast((prior * (1. - Pi2)) / (Pi1 - Pi2), tf.float64)
        weights_neg[p] = tf.cast((Pi2 * (1. - prior)) / (Pi1 - Pi2), tf.float64)
        weights_pos[q] = tf.cast((prior * (1. - Pi1)) / (Pi1 - Pi2), tf.float64)
        weights_neg[q] = tf.cast((Pi1 * (1. - prior)) / (Pi1 - Pi2), tf.float64)
        weights_comb[p] = 1 - (1 - Pi2) - Pi1
        weights_comb[q] = 1 - (1 - Pi2) - Pi1
    weights_comb /= sum(weights_comb)

    def surrogate_loss(y_true, y_pred):
        loss_pos = make_loss(loss_type, tf.cast(y_pred, tf.float64))
        loss_neg = make_loss(loss_type, tf.cast(-1. * y_pred, tf.float64))
        objective = 0

        for i in range(n // 2):
            p = idx[i][1]
            q = idx[n - 1 - i][1]
            idx_p = tf.cast(tf.equal(y_true, p * tf.ones_like(y_true)), tf.float64)
            idx_q = tf.cast(tf.equal(y_true, q * tf.ones_like(y_true)), tf.float64)
            num_p = tf.maximum(tf.cast(1, tf.float64), tf.reduce_sum(idx_p))
            num_q = tf.maximum(tf.cast(1, tf.float64), tf.reduce_sum(idx_q))
            
            loss_pos_sum_p = tf.cast(tf.reduce_sum(tf.multiply(loss_pos, idx_p)), tf.float64)
            loss_neg_sum_p = tf.cast(tf.reduce_sum(tf.multiply(loss_neg, idx_p)), tf.float64)
            loss_pos_sum_q = tf.cast(tf.reduce_sum(tf.multiply(loss_pos, idx_q )), tf.float64)
            loss_neg_sum_q = tf.cast(tf.reduce_sum(tf.multiply(loss_neg, idx_q)), tf.float64)
            if correct_mode == "unbiased":
                objective += (weights_pos[p] * loss_pos_sum_p - weights_neg[p] * loss_neg_sum_p)* weights_comb[p] / num_p
                objective += (-weights_pos[q] * loss_pos_sum_q + weights_neg[q] * loss_neg_sum_q) * weights_comb[q] / num_q 
            elif correct_mode == "nn":
                objective += tf.maximum(tf.cast(LReLU, tf.float64), (weights_pos[p] * loss_pos_sum_p - weights_neg[p] * loss_neg_sum_p)* weights_comb[p]) / num_p
                objective += tf.maximum(tf.cast(LReLU, tf.float64), (-weights_pos[q] * loss_pos_sum_q + weights_neg[q] * loss_neg_sum_q) * weights_comb[q]) / num_q 
            else:
                objective += tf.abs((weights_pos[p] * loss_pos_sum_p - weights_neg[p] * loss_neg_sum_p)* weights_comb[p]) / num_p
                objective += tf.abs((-weights_pos[q] * loss_pos_sum_q + weights_neg[q] * loss_neg_sum_q) * weights_comb[q]) / num_q 
        return tf.cast(objective, tf.float32)

    return surrogate_loss