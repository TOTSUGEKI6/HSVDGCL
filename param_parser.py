import argparse

def parameter_parser():
    parser = argparse.ArgumentParser(description=" ")
    # 数据参数
    parser.add_argument("--train-file", type=str, default="./data/tmall/trnMat.pkl")
    parser.add_argument("--test-file", type=str, default="./data/tmall/tstMat.pkl")
    parser.add_argument('--comment', type=str,default="sht")   
    parser.add_argument('--dataset', type=str,default='tmall',
                        help="available datasets: [cancer]")    
    # 实验参数
    parser.add_argument('--topks', nargs='?',default="[20]",
                        help="@k test list")
    parser.add_argument('--seed', type=int, default=2025, help='random seed')
    parser.add_argument('--tensorboard', type=int,default=1,
                        help="enable tensorboard")
    # 参数
    parser.add_argument('--epochs', type=int, default=80, help='number of epochs')
    parser.add_argument('--batch', type=int, default=4096,
                        help="the batch size for bpr loss training procedure")
    parser.add_argument('--tstBat', type=int, default=64,
                        help="the batch size of users for testing")
    parser.add_argument('--embedding_size', type=int, default=64,
                        help="the embedding size of Node")
    parser.add_argument('--dim_qk', type=int, default=64,
                        help="the embedding size of qk in Mutual_Attention")
    parser.add_argument('--dim_v', type=int, default=64,
                        help="the embedding size of v in Mutual_Attention")    
    parser.add_argument('--hyperNum', default=128, type=int, help='number of hyperedges')
    parser.add_argument('--layer', type=int, default=2,
                        help="the layer num of GCN_lay")
    parser.add_argument('--reg', default=1e-5, type=float, 
                        help='weight decay regularizer')
    parser.add_argument('--ssl1_reg', default=0, type=float, help='weight for ssl loss')
    parser.add_argument('--ssl2_reg', default=0, type=float, help='weight for ssl loss')
    parser.add_argument('--lr', type=float,default=0.0005,
                        help="the learning rate")
    parser.add_argument('--temp', default=0.3, type=float, help='temperature in contrastive learning')
    parser.add_argument('--edgeSampRate', default=0.1, type=float, help='Ratio of sampled edges')
    parser.add_argument('--q', default=5, type=int, help='rank')

    return parser.parse_args()

args = parameter_parser()
	