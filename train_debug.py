import os
import time
import argparse

import torch
import torch.nn as nn

from utils import AverageMeter
from dataset.loader import Real, Syn
from model.cbdnet import Network, fixed_loss

parser = argparse.ArgumentParser(description='CBDNet Debug Trainer')
parser.add_argument('--bs', default=4, type=int)
parser.add_argument('--ps', default=128, type=int)
parser.add_argument('--lr', default=2e-4, type=float)
parser.add_argument('--epochs', default=10, type=int)
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train_debug(train_loader, model, criterion, optimizer):
    losses = AverageMeter()
    model.train()

    for it, (noise_img, clean_img, sigma_img, flag) in enumerate(train_loader):
        noise_img = noise_img.to(device)
        clean_img = clean_img.to(device)
        sigma_img = sigma_img.to(device)
        flag = flag.to(device)

        est_sigma, out = model(noise_img)

        loss, dbg = criterion(
            noise_img,
            out,
            clean_img,
            est_sigma,
            sigma_img,
            flag,
            debug=True
        )

        losses.update(loss.item())

        optimizer.zero_grad()
        loss.backward()

        # ---- gradient explosion check ----
        grad_norm = 0
        for p in model.parameters():
            if p.grad is not None:
                grad_norm += p.grad.data.norm(2).item()

        optimizer.step()

        # ---- Print every 10 iters ----
        if it % 10 == 0:
            print(
                f"iter {it:04d} | "
                f"loss={loss.item():.4f} | "
                f"nll={dbg['nll']:.4f} | "
                f"recon={dbg['recon']:.4f} | "
                f"asym={dbg['asym']:.4f} | "
                f"tv={dbg['tv']:.4f} | "
                f"sigma=[{dbg['sigma_min']:.4f},{dbg['sigma_max']:.4f}] | "
                f"res={dbg['residual_mean']:.4f} | "
                f"grad={grad_norm:.3f}"
            )

    return losses.avg


if __name__ == "__main__":
    model = Network().to(device)
    criterion = fixed_loss().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_dataset = Real('./data/SIDD_train/', 320, args.ps) + \
                    Syn('./data/Syn_train/', 100, args.ps)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.bs,
        shuffle=True,
        num_workers=8,
        pin_memory=(device.type == 'cuda'),
        drop_last=True
    )

    for ep in range(1, args.epochs + 1):
        avg_loss = train_debug(train_loader, model, criterion, optimizer)
        print(f"[Epoch {ep}] avg_loss = {avg_loss:.4f}")
