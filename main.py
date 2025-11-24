from dataloader import Loader
import utils
import numpy as np
from TimeLogger import log
from utils import cprint, tab_printer, calcRegLoss
import torch
import time
from tqdm import tqdm
from os.path import join
from param_parser import args
from tensorboardX import SummaryWriter
from model import Model



class Coach:
    def __init__(self):
        tab_printer(args)
        utils.set_seed(args.seed)
        print(">>SEED:", args.seed)
        # ==============================
        GPU = torch.cuda.is_available()
        self.device = torch.device('cuda' if GPU else "cpu")
        # ==============================
        self.dataset = Loader()
        self.model = Model(self.dataset).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=args.lr, weight_decay=0)
        self.metrics = dict()
        mets = ['Loss', 'preLoss', 'Recall', 'NDCG']
        for met in mets:
            self.metrics['Train' + met] = list()
            self.metrics['Test' + met] = list()        

        if args.tensorboard:
            self.w : SummaryWriter = SummaryWriter(
                                            join('./runs', time.strftime("%m-%d-%Hh%Mm%Ss-") + "-" + args.comment + "-" + args.dataset + "-" + args.topks)
                                            )
        else:
            self.w = None
            cprint("not enable tensorflowboard")


    def makePrint(self, name, ep, reses, save):
        results = 'epochs %d/%d, %s: ' % (ep, args.epochs, name)
        for metric in reses:
            val = reses[metric]
            results += '%s = %.4f, ' % (metric, val)
            tem = name + metric
            if save and tem in self.metrics:
                self.metrics[tem].append(val)
        results = results[:-2] + '  '
        return results


    def run(self):
        try:          
            stloc = 0 
            for epochs in tqdm(range(stloc, args.epochs), desc="Epochs: ", leave=True):
                tstFlag = (epochs % 1 == 0)
                results = self.trainEpoch(epochs)
                log(self.makePrint('Train', epochs, results, tstFlag))
                if tstFlag:
                    results = self.Test(epochs)
                    log(self.makePrint('Test', epochs, results, tstFlag))
                print()        
        finally:
            if args.tensorboard:
                self.w.close()        


    def trainEpoch(self, epochs):
        trnLoader = self.dataset.trnLoader
        trnLoader.dataset.negSampling()
        epLoss, epPreLoss = 0, 0
        steps = trnLoader.dataset.__len__() // args.batch
        for i, tem in enumerate(trnLoader):
            ancs, poss, negs = tem
            ancs = ancs.long().to(self.device)
            poss = poss.long().to(self.device)
            negs = negs.long().to(self.device)
            
            bprLoss, sslLoss, gclLoss = self.model.calcLosses(ancs, poss, negs)
            regLoss = calcRegLoss(self.model) * args.reg

            loss = bprLoss + regLoss + sslLoss + gclLoss
            epLoss += loss.item()
            epPreLoss += bprLoss.item()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            log('Step %d/%d: loss = %.3f, regLoss = %.3f         ' % (i, steps, loss, regLoss), save=False, oneline=True)
        results = dict()
        results['Loss'] = epLoss / steps
        results['preLoss'] = epPreLoss / steps           
        if args.tensorboard:
            self.w.add_scalars("Loss", results, epochs)
        return results

    def Test(self, epochs):
        tstLoader = self.dataset.tstLoader
        epRecall, epNdcg = [0] * 2
        i = 0
        max_K = max(eval(args.topks))
        num = tstLoader.dataset.__len__()
        steps = num // args.tstBat

        for usr, trnMask in tstLoader:
            i += 1
            usr = usr.long().cuda()
            trnMask = trnMask.cuda()
            usrEmbeds, itmEmbeds = self.model.predict()

            allPreds = torch.mm(usrEmbeds[usr], torch.transpose(itmEmbeds, 1, 0)) * (1 - trnMask) - trnMask * 1e8
            _, topLocs = torch.topk(allPreds, max_K)
            recall, ndcg = self.calcRes(topLocs.cpu().numpy(), self.dataset.tstLoader.dataset.tstLocs, usr)
            epRecall += recall
            epNdcg += ndcg
            log('Steps %d/%d: recall = %.2f, ndcg = %.2f          ' % (i, steps, recall, ndcg), save=False, oneline=True)
        results = dict()
        results['Recall'] = epRecall / num
        results['NDCG'] = epNdcg / num
        if args.tensorboard:
            self.w.add_scalar(f'Test/Recall@{eval(args.topks)}', results['Recall'], epochs)
            self.w.add_scalar(f'Test/NDCG@{eval(args.topks)}', results['NDCG'], epochs)

        return results
    def calcRes(self, topLocs, tstLocs, batIds):
        max_K = max(eval(args.topks))
        assert topLocs.shape[0] == len(batIds)
        allRecall = allNdcg = 0
        for i in range(len(batIds)):
            temTopLocs = list(topLocs[i])
            temTstLocs = tstLocs[batIds[i]]
            tstNum = len(temTstLocs)
            maxDcg = np.sum([np.reciprocal(np.log2(loc + 2)) for loc in range(min(tstNum, max_K))])
            recall = dcg = 0
            for val in temTstLocs:
                if val in temTopLocs:
                    recall += 1
                    dcg += np.reciprocal(np.log2(temTopLocs.index(val) + 2))
            recall = recall / tstNum
            ndcg = dcg / maxDcg
            allRecall += recall
            allNdcg += ndcg
        return allRecall, allNdcg

if __name__ == "__main__":
    coach = Coach()
    coach.run()
