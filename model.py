import torch
from math import sqrt
from param_parser import args
from torch import nn
from utils import pairPredict
from utils import contrastLoss, contrastive_loss

init = nn.init.xavier_uniform_

class Model(torch.nn.Module):
    def __init__(self, dataset):
        super(Model, self).__init__()
        self.dataset = dataset
        self.__init_weight()

    def __init_weight(self):
        self.embedding_user = torch.nn.Embedding(
            num_embeddings=args.user, embedding_dim=args.embedding_size)
        self.embedding_item = torch.nn.Embedding(
            num_embeddings=args.item, embedding_dim=args.embedding_size)
        torch.nn.init.normal_(self.embedding_user.weight, std=0.1)
        torch.nn.init.normal_(self.embedding_item.weight, std=0.1)

        self.uEmbeds = self.embedding_user.weight
        self.iEmbeds = self.embedding_item.weight
        self.uHyper = nn.Parameter(init(torch.empty(args.hyperNum, args.embedding_size)))
        self.iHyper = nn.Parameter(init(torch.empty(args.hyperNum, args.embedding_size)))
        self.gcnLayers = nn.Sequential(*[GCNLayer() for _ in range(args.layer)])
        # self.attention_user = Mutual_Attention(args.embedding_size, args.dim_qk, args.dim_v)
        # self.attention_item = Mutual_Attention(args.embedding_size, args.dim_qk, args.dim_v)

    def hgnnLayer(self, embeds, hyper):
        # HGNN can also be seen as learning a transformation in hidden space, with args.hyperNum hidden units (hyperedges)
        return embeds @ (hyper.T @ hyper)# @ (embeds.T @ embeds)
    
    def forward(self):
        iniEmbeds = torch.concat([self.uEmbeds, self.iEmbeds], axis=0)

        embedsLst = [iniEmbeds]
        for gcn in self.gcnLayers:
            embeds = gcn(self.dataset.torchBiAdj, iniEmbeds)
            embedsLst.append(embeds)
        # selected_embeds = torch.stack([embedsLst[0], embedsLst[-2], embedsLst[-1]], dim=1) # size ：(n, 3, 64)
        # selected_u_embeds = selected_embeds[:args.user]
        # selected_i_embeds = selected_embeds[args.user:]
        # attended_u_embeds = self.attention_user(selected_u_embeds, selected_u_embeds, selected_u_embeds)
        # attended_i_embeds = self.attention_user(selected_i_embeds, selected_i_embeds, selected_i_embeds)
        # attended_embeds = torch.cat([attended_u_embeds, attended_i_embeds], dim=0)
        # embedsLst[0] = attended_embeds[:, 0, :]
        # embedsLst[-2] = attended_embeds[:, 1, :]
        # embedsLst[-1] = attended_embeds[:, 2, :]
        mainEmbeds = sum(embedsLst)
        hyperUEmbeds = self.hgnnLayer(mainEmbeds[:args.user].detach(), self.uHyper)
        hyperIEmbeds = self.hgnnLayer(mainEmbeds[args.user:].detach(), self.iHyper)

        User_E = [self.uEmbeds]
        Item_E = [self.iEmbeds]
        SVD_User_E = [self.uEmbeds]
        SVD_Item_E = [self.iEmbeds]
        for i in range(args.layer):
            # GNN propagation
            u_e = torch.spmm(self.dataset.adj_norm, Item_E[i])
            i_e = torch.spmm(self.dataset.adj_norm.transpose(0,1), User_E[i])           
            # svd_adj propagation            
            svd_u_e = self.dataset.u_mul_s @ (self.dataset.svd_v.T @ Item_E[i])
            SVD_User_E.append(svd_u_e)
            svd_i_e = self.dataset.v_mul_s @ (self.dataset.svd_u.T @ User_E[i])
            SVD_Item_E.append(svd_i_e)
            User_E.append(u_e)
            Item_E.append(i_e)
        UEmbeds = sum(User_E)
        IEmbeds = sum(Item_E)
        SVD_UEmbeds = sum(SVD_User_E)
        SVD_IEmbeds = sum(SVD_Item_E)
        return mainEmbeds, hyperUEmbeds, hyperIEmbeds, UEmbeds, IEmbeds, SVD_UEmbeds, SVD_IEmbeds
    
    def pickRandomEdges(self):
        edgeNum = self.dataset.torchBiAdj._indices().shape[1]
        edgeSampNum = int(args.edgeSampRate * edgeNum)
        if edgeSampNum % 2 == 1:
            edgeSampNum += 1
        rows = torch.randint(args.user, [edgeSampNum])
        cols = torch.randint(args.item, [edgeSampNum])
        return rows, cols    

    def bprLoss(self, uEmbeds, iEmbeds, ancs, poss, negs):
        ancEmbeds = uEmbeds[ancs]
        posEmbeds = iEmbeds[poss]
        negEmbeds = iEmbeds[negs]
        scoreDiff = pairPredict(ancEmbeds, posEmbeds, negEmbeds)
        bprLoss = - ((scoreDiff).sigmoid() + 1e-6).log().mean()
        return bprLoss
    
    def calcLosses(self, ancs, poss, negs):
        embeds1, hyperU, hyperI, uE, iE, svd_uembeds, svd_iembeds= self.forward()
        uEmbeds, iEmbeds = embeds1[:args.user], embeds1[args.user:]
        embeds2 = torch.concat([hyperU, hyperI], axis=0)
        embeds3 = torch.concat([svd_uembeds, svd_iembeds], axis=0)


        bprLoss = self.bprLoss(uEmbeds, iEmbeds, ancs, poss, negs) + self.bprLoss(hyperU, hyperI, ancs, poss, negs) + self.bprLoss(svd_uembeds, svd_iembeds, ancs, poss, negs)
        gclLoss = ((contrastLoss(embeds2[:args.user], embeds3[:args.user], ancs, args.temp) + contrastLoss(embeds2[args.user:], embeds3[args.user:], poss, args.temp)) + \
        (contrastLoss(embeds1[:args.user], embeds3[:args.user], ancs, args.temp) + contrastLoss(embeds1[args.user:], embeds3[args.user:], poss, args.temp)) + \
        (contrastLoss(embeds1[:args.user], embeds2[:args.user], ancs, args.temp) + contrastLoss(embeds1[args.user:], embeds2[args.user:], poss, args.temp)))
        if args.ssl1_reg != 0 or args.ssl2_reg != 0:
            # the sample generation can be further generalized as this
            pckUsrs, pckItms = self.pickRandomEdges()
            # we can simply apply a symmetric manner for prediction align, without the cumbersome meta network
            _scores1 = (hyperU[pckUsrs] * hyperI[pckItms]).sum(-1)
            _scores2 = (uEmbeds[pckUsrs] * iEmbeds[pckItms]).sum(-1)
            halfNum = _scores1.shape[0] // 2
            fstScores1 = _scores1[:halfNum]
            scdScores1 = _scores1[halfNum:]
            fstScores2 = _scores2[:halfNum]
            scdScores2 = _scores2[halfNum:]
            scores1 = ((fstScores1 - scdScores1) / args.temp).sigmoid()
            scores2 = ((fstScores2 - scdScores2) / args.temp).sigmoid()
            # prediction alignment in a BPR-like scheme
            sslLoss1 = -(scores2.detach() * (scores1 + 1e-8).log() + (1 - scores2.detach()) * (1 - scores1 + 1e-8).log()).mean() * args.ssl1_reg
            sslLoss2 = -(scores1.detach() * (scores2 + 1e-8).log() + (1 - scores1.detach()) * (1 - scores2 + 1e-8).log()).mean() * args.ssl2_reg
            sslLoss = sslLoss1 + sslLoss2
        else:
            sslLoss = 0
        return bprLoss, sslLoss, gclLoss
    
    def predict(self):
        _, hyperU, hyperI, _, _, _, _ = self.forward()
        return hyperU, hyperI


class GCNLayer(nn.Module):
    def __init__(self):
        super(GCNLayer, self).__init__()

    def forward(self, adj, embeds, flag=True):
        if (flag):
            return torch.spmm(adj, embeds)
        else:
            return torch.sparse.mm(adj, embeds)
        

class Mutual_Attention(nn.Module):
    def __init__(self, input_dim, dim_qk, dim_v):
        super().__init__()
        self.proj_q = nn.Linear(input_dim, dim_qk)
        self.proj_k = nn.Linear(input_dim, dim_qk)
        self.proj_v = nn.Linear(input_dim, dim_v)
        self._norm_fact = 1 / sqrt(dim_qk)
    def forward(self, q_token, k_token, v_token):
        q, k, v = self.proj_q(q_token), self.proj_k(k_token), self.proj_v(v_token)
        att = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self._norm_fact, dim=-1)
        return torch.matmul(att, v)