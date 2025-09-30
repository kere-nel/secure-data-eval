from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss
from functools import partial
import numpy as np
import pandas as pd
import os 
import argparse
import sys
from pathlib import Path
import torch 
import torch.nn as nn
import crypten 
from crypten import CrypTensor
from jaxtyping import Int, Float
crypten.init()
from crypten.config import cfg

cfg.encoder.precision_bits = 22 #18
torch.manual_seed(42)
torch.set_num_threads(1)
import optuna
import timeit
import time 
from multiprocessing import Pool
class BaseLogisticRegression:    
    def __init__(self, feature_dim, tol=0.0001, max_iter=400,  eta0=0.03, momentum=.85,dampening=0.01, weight_decay=0, patience = 4):
        super().__init__()
        self.feature_dim = feature_dim
        self.tol = tol
        self.learning_rate = eta0
        self.patience= patience
        self.max_iter = max_iter
        self.momentum = momentum
        self.dampening = dampening
        self.weight_decay = weight_decay
        
        self.model = self.init_model()
        self.criterion = self.init_loss()
        self.optimizer = self.init_optimizer()

    def init_model(self): raise NotImplementedError

    def init_loss(self): raise NotImplementedError

    def init_optimizer(self): raise NotImplementedError

    def to_plain(self, x): return x

    def forward(self, x):
        return self.model(x).sigmoid()
    
    def shuffle_data(self, X, y): 
        permutation = torch.randperm(X.shape[0]) 
        return X[permutation], y[permutation] 

    def fit(self, X, y): 
        prev_loss = float('inf')
        patience, lr = self.patience, self.learning_rate
        split =int(X.shape[0] * .9 )
        for epoch in range(self.max_iter): 
            self.optimizer.zero_grad()
            output = self.forward(X[:split])
            loss = self.criterion(output.squeeze(), y[:split])
            loss.backward()
            self.optimizer.step()
            with torch.no_grad(): 
                val_out = self.forward(X[split:])
                val_loss = self.criterion(val_out.squeeze(), y[split:])
                val_loss_plain = self.to_plain(val_loss)
                if (abs(prev_loss - val_loss_plain) < self.tol) or (lr < 1e-6):
                    break
                if val_loss_plain > prev_loss:
                    patience -= 1
                    if patience <= 0:
                        lr /= 5
                        #self.set_lr(lr)
                        patience = self.patience

                prev_loss = val_loss_plain

                if epoch != 0 and epoch % 20 == 0:
                    print(f"epoch {epoch} val loss: {val_loss_plain}")

            X, y = self.shuffle_data(X, y)
    def set_lr(self, lr):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    
class PlaintextLogisticRegression(BaseLogisticRegression, nn.Module):
    def init_model(self):
        return torch.nn.Linear(self.feature_dim, 1, dtype=torch.float64)

    def init_loss(self):
        return torch.nn.BCELoss()

    def init_optimizer(self):
        return torch.optim.SGD(self.model.parameters(), self.learning_rate, momentum=self.momentum,
                               dampening=self.dampening, weight_decay=self.weight_decay)

class EncryptedLogisticRegression(BaseLogisticRegression, crypten.nn.Module):

    def init_model(self):
        return crypten.nn.Linear(self.feature_dim, 1)

    def init_loss(self):
        return crypten.nn.BCELoss()

    def init_optimizer(self):
        return crypten.optim.SGD(self.model.parameters(), self.learning_rate, momentum=self.momentum,
                                 dampening=self.dampening, weight_decay=self.weight_decay) #grad_threshold=100.0

    def to_plain(self, x):
        return x.get_plain_text()

class StandardScaler(): 
    ## (x- mean)/std 
    def fit(self, x):
        n_samples = x.shape[0]
        self.mean = x.mean(dim=0) ## samples, features
        var = (x.sub(self.mean)).pow(2).sum(dim=0).div(n_samples)
        self.std = var.sqrt()
    def transform(self, x):
        return (x.sub(self.mean)).div(self.std + 1e-7)

def subsample_data(x, y, xy, sample_ratio=1, max_samples=None, rand_seed=42):
    if sample_ratio < 1: 
        rng = np.random.default_rng(rand_seed)
        ind = rng.choice(len(x), size=int(len(x)*sample_ratio), replace=False)
        return x[ind], y[ind], xy[ind]
    elif max_samples is not None: 
        if len(x) > max_samples: 
            rng = np.random.default_rng(rand_seed)
            ind = rng.choice(len(x), size=int(max_samples), replace=False)
            return x[ind], y[ind], xy[ind]
        else: 
            return x, y, xy
    else: 
        return x, y, xy
def get_hospital(hid, data_path, split='train', max_samples=None, sample_ratio=1, rand_seed=42): 
    file_name = f'{data_path}/train{hid}-test{hid}/data.npz'
    hos = np.load(os.path.join(file_name), allow_pickle=True)
    x = hos[split].item()['features']
    y = hos[split].item()['labels']
    xy = np.concatenate((x, y.reshape(-1, 1)), axis=1)
    return subsample_data(x, y, xy, sample_ratio, max_samples, rand_seed)
 
def get_breast_data(id, data_path, split='train',max_samples=None, sample_ratio=1, rand_seed=42):
    file_name = f'{data_path}/bcwd.npz'
    data = np.load(os.path.join(file_name), allow_pickle=True)
    x = data[split].item()['features']
    y = data[split].item()['labels']
    if split == 'train': 
        feat_label = "perturbed" if id != 'orig' else id
        x = x[feat_label]
        y = y[id]
    xy = np.concatenate((x, y.reshape(-1, 1)), axis=1)
    return subsample_data(x, y, xy, sample_ratio, max_samples, rand_seed)

def get_folktables_data(id, data_path, split='train',max_samples=None, sample_ratio=1, rand_seed=42):
    file_name = f'{data_path}/folktables_pca.npz'
    year = '2014'
    data = np.load(os.path.join(file_name), allow_pickle=True)
    x = data[split].item()[id][year]['features']
    y = data[split].item()[id][year]['labels']
    xy = np.concatenate((x, y.reshape(-1, 1)), axis=1)
    return subsample_data(x, y, xy, sample_ratio, max_samples, rand_seed)

def run_model(scaler, model, fea1 , fea2, perm): 
    X_train = torch.cat([fea1, fea2], dim=0)
    Y_train = torch.from_numpy(np.concatenate((np.ones(len(fea1)), np.zeros(len(fea2))), axis=0)).double()
    X_train, Y_train = X_train[perm], Y_train[perm]
    if scaler: 
        scaler.fit(X_train)
        X_train = scaler.transform(X_train)
    model.fit(X_train, Y_train)
    return scaler, model

def run_encrypted_model(scaler, model, encrypted_fea1 : Float[CrypTensor, "n_samples features"], encrypted_fea2 :  Float[CrypTensor, "n_samples features"], perm): 
    enc_X_train = crypten.cat([encrypted_fea1, encrypted_fea2], dim=0)
    enc_Y_train = crypten.cryptensor(torch.Tensor(np.concatenate((np.ones(len(encrypted_fea1)), np.zeros(len(encrypted_fea2))), axis=0)))
    enc_X_train, enc_Y_train = enc_X_train[perm], enc_Y_train[perm]
    if scaler: 
        scaler.fit(enc_X_train.get_plain_text())
        enc_X_train = crypten.cryptensor(torch.Tensor(scaler.transform(enc_X_train.get_plain_text())))
    model.fit(enc_X_train, enc_Y_train)
    return scaler, model

def get_prediction(model, scaler, features): 
    if scaler: 
        features = scaler.transform(features)
    return model(features) #model(enc_scaled_X_test)

def get_encrypted_prediction(model, scaler, encrypted_features): 
    if scaler:
        encrypted_features = crypten.cryptensor(torch.Tensor(scaler.transform(encrypted_features.get_plain_text())))
    return model(encrypted_features)


def run_pipeline(scaler, model, x1, x2, permutation):
    x1 = torch.tensor(x1)
    x2 = torch.tensor(x2)
    return run_model(scaler, model, x1, x2, permutation)
    
def run_encrypted_pipeline(scaler, model, x1, x2, permutation):
    encrypted_x1 = crypten.cryptensor(torch.tensor(x1))
    encrypted_x2 = crypten.cryptensor(torch.tensor(x2))
    return run_encrypted_model(scaler, model, encrypted_x1, encrypted_x2, permutation)

def get_data(dataset, id, data_path, split='train', max_samples=1500):
    if dataset == 'bcwd': 
        x, y, xy = get_breast_data(id, data_path, split, max_samples)
    elif dataset == 'folktables':
        x, y, xy = get_folktables_data(id, data_path, split, max_samples)
    else:
        x, y, xy = get_hospital(id, data_path, split, max_samples)
    return x, y, xy

def get_ids(dataset, small_set=False): 
    if dataset == 'eicu': 
        hospital_file = '../YAIB-cohorts/data/mortality24/eicu/above2000.txt'
        if not os.path.exists(hospital_file):
            raise ValueError(f"The file {hospital_file} does not exist. Clone the our YAIB-cohorts repo (see readme)")

        df = pd.read_csv(hospital_file, header=None)
        n = 12
        hospital_ids = df[0].values[:n]   
        return hospital_ids
    elif dataset == 'bcwd':
        RUNS = 5
        p_perturbations = [0, .1, .2, .3, .4, .5, .6, .7]
        ids = ['orig']
        for i in p_perturbations:
            for run in range(RUNS):
                ids.append(f"perturbed_{i}_{run}")
        return ids
    else: 
        if small_set: return ['AL', 'AZ', 'AR', 'CA', 'CO', 'CT', 'FL']
        return ['AL', 'AZ', 'AR', 'CA', 'CO', 'CT', 'FL', 'GA', 'IL', 'IN', 'IA', 'KS', 'KY', 'LA', 'MD', 'MA', 'MI', 'MN', 'MS', 'MO', 'NE', 'NV', 'NJ', 'NY', 'NC', 'OH', 'OK', 'OR', 'PA', 'SC', 'TN', 'TX', 'UT', 'VA', 'WA', 'WI']

def compute_pair_score(args):
    source_i, other_i, source_id, test_hos, dataset, data_path, hps, num_samples, compute_encrypted, scale = args
    if source_id == test_hos:
        return None

    x, _, xy = get_data(dataset, source_id, data_path, 'train', max_samples=num_samples)
    x2, _, xy2 = get_data(dataset, test_hos, data_path, 'train', max_samples=num_samples)
    x_val, _, xy_val = get_data(dataset, source_id, data_path, 'test')
    permutation = torch.randperm(x.shape[0] + x2.shape[0])
    scaler = StandardScaler() if scale else None

    max_iter = hps['max_iter']
    if not compute_encrypted:
        model = PlaintextLogisticRegression(x.shape[1], max_iter=max_iter, eta0=hps['eta0'], weight_decay=hps['weight_decay'], 
                                            momentum=hps['momentum'], dampening=hps['damp'], patience=hps['patience'], tol=hps['tol'])
        scaler, model = run_pipeline(scaler, model, x, x2, permutation)
        px = get_prediction(model, scaler, torch.from_numpy(x_val).double()).mean().item()

        model = PlaintextLogisticRegression(xy.shape[1], max_iter=max_iter, eta0=hps['eta0'], weight_decay=hps['weight_decay'], 
                                            momentum=hps['momentum'], dampening=hps['damp'], patience=hps['patience'], tol=hps['tol'])
        scaler, model = run_pipeline(scaler, model, xy, xy2, permutation)
        pxy = get_prediction(model, scaler, torch.from_numpy(xy_val).double()).mean().item()

        return (source_i, other_i, px, pxy)
    else:
        model = EncryptedLogisticRegression(x.shape[1], max_iter=max_iter, eta0=hps['eta0'], weight_decay=hps['weight_decay'], 
                                            momentum=hps['momentum'], dampening=hps['damp'], patience=hps['patience'], tol=hps['tol']).encrypt()
        scaler, model = run_encrypted_pipeline(scaler, model, x, x2, permutation)
        px = get_encrypted_prediction(model, scaler, crypten.cryptensor(torch.tensor(x_val))).mean().get_plain_text().item()

        model = EncryptedLogisticRegression(xy.shape[1], max_iter=max_iter, eta0=hps['eta0'], weight_decay=hps['weight_decay'], 
                                            momentum=hps['momentum'], dampening=hps['damp'], patience=hps['patience'], tol=hps['tol']).encrypt()
        scaler, model = run_encrypted_pipeline(scaler, model, xy, xy2, permutation)
        pxy = get_encrypted_prediction(model, scaler, crypten.cryptensor(torch.tensor(xy_val))).mean().get_plain_text().item()

        return (source_i, other_i, px, pxy)

def compute_score(dataset: str, data_path: str, save_dir: str, hps: dict, num_samples: int=1000, compute_encrypted=True, debug = False, only_source=None, scale=None):
    ids = get_ids(dataset)
    results_x = np.zeros((len(ids), len(ids)))
    results_xy = np.zeros((len(ids), len(ids)))
    encrypted_results_x = np.zeros((len(ids), len(ids)))
    encrypted_results_xy = np.zeros((len(ids), len(ids)))
    max_iter= 50 if debug else hps['max_iter']
    args_list = []
    for other_i, otherid in enumerate(ids):
        for source_i, sourceid in enumerate(ids):
            if only_source and only_source != sourceid:
                continue
            args_list.append((source_i, other_i, sourceid, otherid, dataset, data_path, hps, num_samples, compute_encrypted, scale))

    with Pool(processes=8) as pool: 
        for result in pool.imap_unordered(compute_pair_score, args_list):
            if result is None:
                continue
            source_i, other_i, px, pxy = result
            if compute_encrypted:
                encrypted_results_x[source_i, other_i] = px
                encrypted_results_xy[source_i, other_i] = pxy
            else:
                results_x[source_i, other_i] = px
                results_xy[source_i, other_i] = pxy
    # from scipy.stats import pearsonr
    # arr= encrypted_results_xy.flatten()
    # arr = arr[arr != 0]
    # print(pearsonr(CA_AUC, arr))
    # arr= encrypted_results_x.flatten()
    # arr = arr[arr != 0]
    # print(pearsonr(CA_AUC, arr))
    # return 
    path = f"{save_dir}/{dataset}/max_it{max_iter}_eta0{hps['eta0']}_alpha{hps['weight_decay']}_tol{hps['tol']}_pat{hps['patience']}_mom{hps['momentum']}_damp{hps['damp']}_n{num_samples}"
    save_dir = Path(path)
    print(f"Saving in {save_dir}")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    if not compute_encrypted: 
        with open(save_dir / 'score-xy.npy', 'wb') as f:
            np.save(f, results_xy)
        with open(save_dir / 'score-x.npy', 'wb') as f:
            np.save(f, results_x)
    if compute_encrypted: 
        with open(save_dir / 'encrypted-score-xy.npy', 'wb') as f:
            np.save(f, encrypted_results_xy)
        with open(save_dir / 'encrypted-score-x.npy', 'wb') as f:
            np.save(f, encrypted_results_x)


def compute_pair_hps(args):
    source_id, other_id, dataset, data_path, hps, num_samples, compute_encrypted = args
    if source_id == other_id:
        return None

    x, _, xy1 = get_data(dataset, source_id, data_path, 'train', max_samples=num_samples)
    x2, _, xy2 = get_data(dataset, other_id, data_path, 'train', max_samples=num_samples)
    permutation = torch.randperm(x.shape[0] + x2.shape[0])
    scaler = StandardScaler()

    lr = EncryptedLogisticRegression if compute_encrypted else PlaintextLogisticRegression

    model = lr(xy1.shape[1], max_iter=hps['max_iter'], eta0=hps['eta0'], weight_decay=hps['weight_decay'], 
                                            momentum=hps['momentum'], dampening=hps['damp'], patience=hps['patience'], tol=hps['tol'])
    if compute_encrypted: model.encrypt()
    permutation = torch.randperm(xy1.shape[0]+ xy2.shape[0]) 
    x_val, _, xy_val_source = get_data(dataset, source_id, data_path, 'test')
    x_val, _, xy_val_other= get_data(dataset, other_id, data_path, 'test')
    X_test = np.concatenate((xy_val_source, xy_val_other), axis=0)
    y_test = np.concatenate((np.ones(len(xy_val_source)), np.zeros(len(xy_val_other))), axis=0)
    if compute_encrypted:
        scaler, model = run_encrypted_pipeline(scaler, model, xy1, xy2, permutation)
        predictions = get_encrypted_prediction(model, scaler, crypten.cryptensor(torch.tensor(X_test))).get_plain_text()
    else: 
        scaler, model = run_pipeline(scaler, model, xy1, xy2, permutation)
        predictions = get_prediction(model, scaler, torch.from_numpy(X_test).double()).detach().numpy()
    return y_test, predictions
def objective_hps(trial, data_path, dataset, encrypted=False, only_source=None, max_samples=500, scale=None):
    scores = []
    ids = get_ids(dataset, small_set=True)
    args_list = []
    for other_hospital in ids:
        for source_id in ids: 
            if only_source and only_source != source_id:
                continue
            hps = {
                'eta0': trial.suggest_float('eta0', 1e-5, 1e-1),  # learning rate
                'max_iter': trial.suggest_int('max_iter', 1, 2000),
                'patience': trial.suggest_int('patience', 1, 5),
                'tol': trial.suggest_float('tol', 0.0001, 0.01, log=True),
                'momentum': trial.suggest_float('momentum', 0.0, 0.99),
                'weight_decay': trial.suggest_float('weight_decay', 1e-10, 1e-3, log=True),
                'damp': trial.suggest_float('damp', 0, 0.1)
            }
            args_list.append((source_id, other_hospital, dataset, data_path, hps, max_samples, encrypted, scale))


    with Pool(processes=4) as pool: 
        for result in pool.imap_unordered(compute_pair_hps, args_list):
            if result is None:
                continue
            y_test, preds = result
            score = brier_score_loss(y_test, preds)
            scores.append(score)
    return np.mean(scores)

def main(my_args=tuple(sys.argv[1:])):
    parser = argparse.ArgumentParser(description="Run KL Check")

    parser.add_argument('--n_samples', type=int, default=3000,
                        help='Number of samples.')
    parser.add_argument('--output_dir', type=str, default='../YAIB/results/distances/')
    parser.add_argument('--dataset', type=str, default='bcwd')
    parser.add_argument('--data_path', type=str, default='../yaib_logs/eicu/Mortality24/LogisticRegression')
    parser.add_argument('--score', action='store_true', default=False)
    parser.add_argument('--kl', action='store_true', default=False)
    parser.add_argument('--hp_search',action='store_true',default=False)
    parser.add_argument('--encrypted',action='store_true',default=False)
    parser.add_argument('--plaintext',action='store_true', default=False)
    parser.add_argument('--debug',action='store_true', default=False)
    parser.add_argument('--eta0',type=float, default=0.003)
    parser.add_argument('--max_iter',type=int, default=1000)
    parser.add_argument('--patience',type=int, default=5)
    parser.add_argument('--tol',type=float, default=0.0001)
    parser.add_argument('--momentum',type=float, default=0.0)
    parser.add_argument('--weight_decay',type=float, default=0.0)
    parser.add_argument('--damp',type=float, default=0.0)
    parser.add_argument('--only_source',type=str, default=None)
    parser.add_argument('--scale',action='store_true', default=False)
    # Parse the arguments
    args, _ = parser.parse_known_args(my_args)

    ## For perturbation experiments, we only compute scores with source data
    #only_source = 'orig' if args.dataset == 'bcwd' else None
    encrypted = True if args.encrypted else False
    if args.hp_search:
        study = optuna.create_study(direction='minimize')
        objective = partial(objective_hps, data_path=args.data_path, dataset=args.dataset, encrypted=encrypted, only_source=args.only_source, scale=args.scale) 
        study.optimize(objective, n_trials=10)
        hps = study.best_params
    else: 
        hps = {'eta0': args.eta0, 'max_iter': args.max_iter, 'patience': args.patience, 'tol': args.tol, 'momentum': args.momentum, 'weight_decay': args.weight_decay, 'damp': args.damp } 
    
    if encrypted: 
        print("Computing scores on encrypted data")
    else: 
        print("Computing scores on plaintext data")
    if args.score:
        start_time = time.time()
        compute_score(dataset=args.dataset,
                      data_path=args.data_path,
                      save_dir=args.output_dir,
                      hps=hps,
                      num_samples=args.n_samples,
                      compute_encrypted=args.encrypted, 
                      debug=args.debug, 
                      only_source=args.only_source, 
                      scale=args.scale)
        end_time = time.time()
        print(f"Execution Time: {end_time - start_time} secs")

if __name__ == "__main__":
    main()
