import torch.nn as nn
from model import LucaDownstreamSequenceRegressor
from dataset import LucaDownstreamFileDataset
from torch.utils.data import DataLoader

def evaluate(eval_dataloader:DataLoader, model:LucaDownstreamSequenceRegressor):
    pass


def train(train_dataloader:DataLoader, model:LucaDownstreamSequenceRegressor, epoch:int,lr:float):

    pass

def main():

    pass

if __name__ == '__main__':
    main()