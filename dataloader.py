import torch.utils.data as data
import torch.utils.data as dataloader
from param_parser import args
import numpy as np
import pickle
import scipy.sparse as sp
import torch


class Loader:
    def __init__(self):
        self.trnfile = args.train_file
        self.tstfile = args.test_file
        self.LoadData()

    def loadOneFile(self, filename):
        with open(filename, 'rb') as fs:
            ret = (pickle.load(fs) != 0).astype(np.float32)
        if type(ret) != sp.coo_matrix:
            ret = sp.coo_matrix(ret)
        return ret

    def normalizeAdj(self, mat):
        degree = np.array(mat.sum(axis=-1))
        dInvSqrt = np.reshape(np.power(degree, -0.5), [-1])
        dInvSqrt[np.isinf(dInvSqrt)] = 0.0
        dInvSqrtMat = sp.diags(dInvSqrt)
        return mat.dot(dInvSqrtMat).transpose().dot(dInvSqrtMat).tocoo()

    def makeTorchAdj(self, mat):
        # make ui adj
        a = sp.csr_matrix((args.user, args.user))
        b = sp.csr_matrix((args.item, args.item))
        bipartite_adj = sp.vstack([sp.hstack([a, mat]), sp.hstack([mat.transpose(), b])])
        mat = (bipartite_adj != 0) * 1.0

        # mat_user_user = (mat[:args.user, args.user:] @ mat[:args.user, args.user:].T > 10) * 0.3
        # mat_item_item = (mat[:args.user, args.user:].T @ mat[:args.user, args.user:] > 10) * 0.3
        
        # mat = mat + sp.vstack([
        #     sp.hstack([mat_user_user, sp.csr_matrix((args.user, args.item))]),
        #     sp.hstack([sp.csr_matrix((args.item, args.user)), mat_item_item])
        # ])
        mat = (mat + sp.eye(mat.shape[0])) * 1.0
        mat = self.normalizeAdj(mat)

        # make cuda tensor
        indices = torch.from_numpy(np.vstack([mat.row, mat.col]).astype(np.int64))
        values = torch.from_numpy(mat.data.astype(np.float32))
        shape = torch.Size(mat.shape)
        return torch.sparse_coo_tensor(indices=indices, values=values, size=shape, dtype=torch.float32, device='cuda')


    def scipy_sparse_mat_to_torch_sparse_tensor(self, sparse_mx):
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(
            np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse_coo_tensor(indices=indices, values=values, size=shape, dtype=torch.float32, device='cuda')

    def makeadj_norm(self, filename):
        with open(filename, 'rb') as fs:
            train = pickle.load(fs)
        rowD = np.array(train.sum(1)).squeeze()
        colD = np.array(train.sum(0)).squeeze()
        for i in range(len(train.data)):
            train.data[i] = train.data[i] / pow(rowD[train.row[i]]*colD[train.col[i]], 0.5)
        train = train.tocoo()
        adj_norm = self.scipy_sparse_mat_to_torch_sparse_tensor(train).coalesce().cuda()
        return adj_norm
    

    def LoadData(self):
        trnMat = self.loadOneFile(self.trnfile)
        tstMat = self.loadOneFile(self.tstfile)
        args.user, args.item = trnMat.shape
        # perform svd reconstruction
        self.adj_norm = self.makeadj_norm(self.trnfile)
        self.svd_u,s,self.svd_v = torch.svd_lowrank(self.adj_norm, q=args.q)
        self.u_mul_s = self.svd_u @ (torch.diag(s))
        self.v_mul_s = self.svd_v @ (torch.diag(s))
        del s
 
        self.torchBiAdj = self.makeTorchAdj(trnMat)
       
        trnData = TrnData(trnMat)
        self.trnLoader = dataloader.DataLoader(trnData, batch_size=args.batch, shuffle=True, num_workers=0)
        tstData = TstData(tstMat, trnMat)
        self.tstLoader = dataloader.DataLoader(tstData, batch_size=args.tstBat, shuffle=False, num_workers=0)

    
class TrnData(data.Dataset):
    def __init__(self, coomat):
        self.rows = coomat.row
        self.cols = coomat.col
        self.dokmat = coomat.todok()
        self.negs = np.zeros(len(self.rows)).astype(np.int32)

    def negSampling(self):
        for i in range(len(self.rows)):
            u = self.rows[i]
            while True:
                iNeg = np.random.randint(args.item)
                if (u, iNeg) not in self.dokmat:
                    break
            self.negs[i] = iNeg

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx], self.cols[idx], self.negs[idx]

class TstData(data.Dataset):
    def __init__(self, coomat, trnMat):
        self.csrmat = (trnMat.tocsr() != 0) * 1.0

        tstLocs = [None] * coomat.shape[0]
        tstUsrs = set()
        for i in range(len(coomat.data)):
            row = coomat.row[i]
            col = coomat.col[i]
            if tstLocs[row] is None:
                tstLocs[row] = list()
            tstLocs[row].append(col)
            tstUsrs.add(row)
        tstUsrs = np.array(list(tstUsrs))
        self.tstUsrs = tstUsrs
        self.tstLocs = tstLocs

    def __len__(self):
        return len(self.tstUsrs)

    def __getitem__(self, idx):
        return self.tstUsrs[idx], np.reshape(self.csrmat[self.tstUsrs[idx]].toarray(), [-1])
    