from scipy.stats import binom
import scipy.sparse as sps
import numpy as np
from scipy.spatial import distance
from sklearn.model_selection import KFold
from liblinear.liblinearutil import train
from liblinear.liblinearutil import predict

def MPE_ROC(P_tilde,P):

    # keep the balance of data
    if len(P) < len(P_tilde):
        P_re = P.repeat((len(P_tilde)/len(P)+1),axis=0)
        pe = np.random.permutation(len(P_re))
        P_extend=P_re[pe[:len(P_tilde)-len(P)]]
        P = np.concatenate((P,P_extend),axis=0)

    Pis=[]
    for i in range(1):
        # kappahat(sample1 | sample0): estimated mixture proportion(CPE method)
        Pi_value = mpe(P_tilde, P)
        Pis.append(Pi_value)

    Pi = np.median(Pis)
    return Pi

def bininv(m,e,c):
    plo = 0
    phi = 1
    p = 0.5
    max_iter = 20
    tol = c * 0.001

    # bisection search
    iter = 0
    while iter <= max_iter:
        iter = iter + 1
        bintail = binom.cdf(e, m, p)
        if abs(bintail - c) <= tol:
            return p

        if bintail < c:
            phi = p
        else:
            plo = p

        p=(phi + plo)/2

    return p

def kappahat(posteriors, Y, n1, n2):
    nauc = 200 # number of sections when calculating AUC
    a, fp, tp = auc(posteriors, Y, nauc)
    ind = np.where((0<np.array(fp)) & (np.array(fp)<1))
    false_positive_rates = np.array(fp)[ind]
    true_positive_rates = np.array(tp)[ind]
    n_roc = false_positive_rates.shape[0]

    # Estimate slopes using binomail tail inversion
    numer=[]
    denom = []
    delta = 0.1
    for i in range(n_roc):
        numer.append(bininv(n2, n2 * (1-true_positive_rates[i]),delta))
        denom.append(1 - bininv(n1, n1 * false_positive_rates[i], delta))

    slopes = np.divide(numer,denom)
    s = np.min(slopes)

    return s


def mpe(sample1,sample0):

    eta, y, nvec, best_params = cpe(sample1, sample0, 0.2)

    # khat10 = kappahat(sample1 | sample0): estimated mixture proportion(CPE method)
    khat10 = kappahat(eta, y, nvec[3], nvec[2])
    #khat01 = kappahat(1 - eta, -y, nvec[2], nvec[3])

    return khat10

def auc( eta, Y, res=20 ):
    n_pos = np.sum(Y == 1)
    n_neg = np.sum(Y == -1)
    alpha = []
    beta = []
    thresh = np.linspace(1,0,res)

    for i in range(res):
        t = thresh[i]
        alpha.append(np.sum(np.multiply((eta > t).reshape(-1,1), (Y == -1)))/n_neg)
        beta.append(np.sum(np.multiply((eta > t).reshape(-1, 1), (Y == 1))) / n_pos)

    area= np.trapz(beta,alpha)
    return area, alpha, beta


def transformFeatures( X, Omega, beta ):
    # TRANSFORMFEATURES Transforms data to the random Fourier feature space
    D = Omega.shape[1]
    Z = np.cos(X.dot(Omega)+beta)*np.sqrt(2/D)

    return Z

def cpe(sample1, sample0,train_frac):
    p = sample1.shape[1]  # dimension
    n1 = sample1.shape[0]
    n0 = sample0.shape[0]
    n = n1 + n0
    X = np.concatenate((sample0,sample1),axis=0)
    Y = np.concatenate((-np.ones([n0,1]),np.ones([n1,1])),axis=0)
    perm = np.arange(n)
    np.random.shuffle(perm)
    X = X[perm,:]
    Y = Y[perm,:]

    # set up data for hold out estimation
    a_idx = np.arange(int(train_frac * n))
    b_idx = np.arange(int(train_frac * n),n)
    Xa = X[a_idx,:]
    Xb = X[b_idx,:]
    na = Xa.shape[0]
    nb = Xb.shape[0]
    Ya = Y[a_idx]
    n0a = np.sum(Ya == -1)
    n1a = np.sum(Ya == 1)
    Yb = Y[b_idx]
    n0b = np.sum(Yb == -1)
    n1b = np.sum(Yb == 1)
    nvec = [n0a,n1a,n0b,n1b]

    # jaakkola heuristic for Gaussian kernel bandwidth
    dist_mat = distance.cdist(Xa[(Ya == -1).reshape(-1, ), :], Xa[(Ya == 1).reshape(-1, ), :], metric='euclidean')
    jaakk_heur = np.median(dist_mat)

    # sample random Fourier directions and angles
    D = 500 # RFF dimension
    Omega = np.random.normal(size=(p,D)) # RVs defining RFF transform
    beta = np.random.uniform(size=(1,D))* 2 * np.pi
    nauc = 20 # number of sections when calculating AUC

    # Select parameters using cross - validation, maximizing AUC
    best_auc = 0
    sigma = jaakk_heur * 2 ** np.linspace(-3, 1, 5) # kernel bandwidth

    for sigmai in sigma:
        Z = transformFeatures(Xa / sigmai, Omega, beta) #calculate RFFs
        lambd= 10 ** np.linspace(-2, 2, 5)
        for lambdi in lambd:
            kf = KFold(n_splits=5,shuffle=True)
            cv_auc = []
            for train_index, test_index in kf.split(Z):
                Y_train, Y_test = Ya[train_index], Ya[test_index]
                Z_train, Z_test = Z[train_index], Z[test_index]

                try:
                    model = train(Y_train.reshape(-1,), sps.csr_matrix(Z_train), '-q -s 0 -c ' + str(1/lambdi))
                except:
                    model = train(Y_train.reshape(-1, ), sps.csr_matrix(Z_train), '-q -s 0 -c ' + str(1 / lambdi))

                eta = np.array(predict(Y_test.reshape(-1,), sps.csr_matrix(Z_test), model, '-q -b 1')[2])
                cv_auc.append(auc(eta[:,0],Y_test)[0])

            mean_auc=np.mean(cv_auc)

            if mean_auc > best_auc:
                best_auc = mean_auc
                best_params = [lambdi,sigmai]

    lambd = best_params[0]
    sigma = best_params[1]
    Za = transformFeatures(Xa / sigma, Omega, beta)
    model = train(Ya.reshape(-1, ), sps.csr_matrix(Za), '-q -s 0 -c ' + str(1 / lambd))

    Zb = transformFeatures(Xb / sigma, Omega, beta)
    pred = np.array(predict(Yb.reshape(-1, ), sps.csr_matrix(Zb), model, '-q -b 1')[2])
    eta = pred[:,0]
    labels = Yb

    return eta,labels,nvec,best_params


