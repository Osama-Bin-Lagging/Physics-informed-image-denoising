import os
import argparse

import torch
import torch.nn as nn

from utils import AverageMeter
from dataset.loader import Real, Syn
from model.cbdnet import Network, fixed_loss


parser = argparse.ArgumentParser(description='Train')
parser.add_argument('--bs', default=32, type=int, help='batch size')
parser.add_argument('--ps', default=128, type=int, help='patch size')
parser.add_argument('--lr', default=2e-4, type=float, help='learning rate')
parser.add_argument('--epochs', default=2000, type=int, help='sum of epochs')
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def get_model_module(model: nn.Module) -> nn.Module:
    """
    Return the underlying module, unwrapping DataParallel if needed.
    """
    return model.module if isinstance(model, nn.DataParallel) else model


def train(train_loader, model, criterion, optimizer, max_grad_norm_fcn=1.0, max_grad_norm_unet=5.0):
    """
    One epoch of training.

    Returns:
        avg_loss: scalar
        avg_tv:   average TV(sigma) over all batches (for AL update)
    """
    losses = AverageMeter()
    tv_meter = AverageMeter()

    model.train()

    for (noise_img, clean_img, sigma_img, flag) in train_loader:
        input_var = noise_img.to(device)
        target_var = clean_img.to(device)
        sigma_var = sigma_img.to(device)
        flag_var = flag.to(device)

        noise_level_est, output = model(input_var)

        # Use debug=True so we also get tv statistics
        loss, dbg = criterion(
            input_var,
            output,
            target_var,
            noise_level_est,
            sigma_var,
            flag_var,
            debug=True
        )

        if not torch.isfinite(loss):
            print("Non-finite loss detected.")
            print("dbg:", dbg)
            raise RuntimeError("Stopping due to NaN/inf loss.")

        losses.update(loss.item())
        tv_meter.update(dbg["tv"].item())

        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping for stability (separate for FCN and UNet)
        core = get_model_module(model)
        torch.nn.utils.clip_grad_norm_(core.fcn.parameters(), max_grad_norm_fcn)
        torch.nn.utils.clip_grad_norm_(core.unet.parameters(), max_grad_norm_unet)

        optimizer.step()

    return losses.avg, tv_meter.avg


if __name__ == '__main__':
    save_dir = './save_model/'

    model = Network().to(device)
    print('Device:', device)

    if device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    # Create criterion (with Augmented Lagrangian on TV)
    criterion = fixed_loss().to(device)

    core = get_model_module(model)

    # Optimizer with different LR for UNet and FCN
    optimizer = torch.optim.Adam(
        [
            {"params": core.unet.parameters(), "lr": args.lr},
            {"params": core.fcn.parameters(), "lr": args.lr * 0.1},
        ]
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs
    )

    cur_epoch = 0

    # Optionally load checkpoint
    ckpt_path = os.path.join(save_dir, 'checkpoint.pth.tar')
    if os.path.exists(ckpt_path):
        model_info = torch.load(ckpt_path, map_location=device)
        print('==> loading existing model:', ckpt_path)

        model.load_state_dict(model_info['state_dict'])
        optimizer.load_state_dict(model_info['optimizer'])
        scheduler.load_state_dict(model_info['scheduler'])

        if 'lambda_tv' in model_info:
            criterion.lambda_tv = float(model_info['lambda_tv'])
            print(f"Restored lambda_tv = {criterion.lambda_tv:.6f}")

        cur_epoch = model_info['epoch']

    # Dataset / dataloader
    train_dataset = (
        Real('./data/SIDD_train/', 320, args.ps) +
        Syn('./data/Syn_train/', 100, args.ps)
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.bs,
        shuffle=True,
        num_workers=8,
        pin_memory=(device.type == 'cuda'),
        drop_last=True
    )

    if not os.path.isdir(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    for epoch in range(cur_epoch, args.epochs + 1):
        avg_loss, avg_tv = train(train_loader, model, criterion, optimizer)
        scheduler.step()

        # -------- Augmented Lagrangian update for TV constraint --------
        tv_violation = max(0.0, avg_tv - criterion.epsilon)
        old_lambda = criterion.lambda_tv
        criterion.lambda_tv = criterion.lambda_tv + criterion.rho * tv_violation

        # Save checkpoint every 50 epochs
        if epoch % 50 == 0:
            torch.save(
                {
                    'epoch': epoch + 1,
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'lambda_tv': criterion.lambda_tv,
                },
                ckpt_path
            )

        print(
            'Epoch [{0}]\t'
            'lr: {lr:.6f}\t'
            'Loss: {loss:.5f}\t'
            'TV: {tv:.6f}\t'
            'lambda_tv: {lam:.6f} (Δ={dlam:+.6f})'.format(
                epoch,
                lr=optimizer.param_groups[-1]['lr'],
                loss=avg_loss,
                tv=avg_tv,
                lam=criterion.lambda_tv,
                dlam=criterion.lambda_tv - old_lambda
            )
        )
