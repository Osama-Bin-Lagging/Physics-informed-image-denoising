import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Numerical constants
EPS = 1e-6
# Minimal sigma for stability; for SIDD (8-bit to [0,1]), 1/255 is reasonable.
SIGMA_MIN = 1.0 / 255.0          # ≈ 0.00392
SIGMA_MAX = 50.0 / 255.0         # ≈ 0.19608  (max plausible noise level)


class single_conv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(single_conv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class up(nn.Module):
    def __init__(self, in_ch):
        super(up, self).__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        # input is CHW
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]

        x1 = F.pad(
            x1,
            (diff_x // 2, diff_x - diff_x // 2,
             diff_y // 2, diff_y - diff_y // 2)
        )

        x = x2 + x1
        return x


class outconv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(outconv, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        x = self.conv(x)
        return x


class FCN(nn.Module):
    """
    Noise-level estimator that predicts log-sigma per channel:
      - outputs 3 channels: log_sigma_r, log_sigma_g, log_sigma_b
    """
    def __init__(self):
        super(FCN, self).__init__()
        self.fcn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            # final conv outputs 3 channels: log_sigma_raw (RGB)
            nn.Conv2d(32, 3, 3, padding=1),
        )

        # initialize bias so that sigma starts around 0.1
        # log(0.1) ≈ -2.302585
        try:
            nn.init.constant_(self.fcn[-1].bias, math.log(0.1))
        except Exception:
            pass

    def forward(self, x):
        """
        Returns raw log-sigma map, shape (B,3,H,W)
        """
        log_sigma = self.fcn(x)  # (B,3,H,W)
        return log_sigma


class UNet(nn.Module):
    """
    U-Net denoiser, FiLM-modulated by the predicted noise std map at several levels.
    """
    def __init__(self):
        super(UNet, self).__init__()

        # Input block: noisy RGB (3) + noise map (3) = 6 channels
        self.inc = nn.Sequential(
            single_conv(6, 64),
            single_conv(64, 64)
        )

        self.down1 = nn.AvgPool2d(2)
        self.conv1 = nn.Sequential(
            single_conv(64, 128),
            single_conv(128, 128),
            single_conv(128, 128)
        )

        self.down2 = nn.AvgPool2d(2)
        self.conv2 = nn.Sequential(
            single_conv(128, 256),
            single_conv(256, 256),
            single_conv(256, 256),
            single_conv(256, 256),
            single_conv(256, 256),
            single_conv(256, 256)
        )

        self.up1 = up(256)
        self.conv3 = nn.Sequential(
            single_conv(128, 128),
            single_conv(128, 128),
            single_conv(128, 128)
        )

        self.up2 = up(128)
        self.conv4 = nn.Sequential(
            single_conv(64, 64),
            single_conv(64, 64)
        )

        self.outc = outconv(64, 3)

        # FiLM layers: map 3-channel sigma map to (gamma, beta)
        self.film_in = nn.Conv2d(3, 64 * 2, kernel_size=3, padding=1)
        self.film_1 = nn.Conv2d(3, 128 * 2, kernel_size=3, padding=1)
        self.film_2 = nn.Conv2d(3, 256 * 2, kernel_size=3, padding=1)
        self.film_3 = nn.Conv2d(3, 128 * 2, kernel_size=3, padding=1)
        self.film_4 = nn.Conv2d(3, 64 * 2, kernel_size=3, padding=1)

    def _apply_film(self, feat, sigma_map, film_layer):
        """
        FiLM-modulate feature map 'feat' with gamma/beta derived from sigma_map.
        """
        # Resize sigma map to feature resolution
        sigma_resized = F.interpolate(
            sigma_map,
            size=feat.shape[-2:],
            mode="bilinear",
            align_corners=False
        )
        gb = film_layer(sigma_resized)
        c = feat.size(1)
        gamma_raw, beta_raw = torch.split(gb, c, dim=1)

        # Keep modulation near identity at init
        gamma = 1.0 + 0.1 * torch.tanh(gamma_raw)
        beta = 0.1 * torch.tanh(beta_raw)

        return gamma * feat + beta

    def forward(self, x, sigma_map):
        """
        x: noisy RGB image, shape (B,3,H,W)
        sigma_map: predicted noise std map, shape (B,3,H,W)
        """
        # Concatenate noise map at input as in original CBDNet
        concat = torch.cat([x, sigma_map], dim=1)

        # Encoder
        inx = self.inc(concat)
        inx = self._apply_film(inx, sigma_map, self.film_in)

        down1 = self.down1(inx)
        conv1 = self.conv1(down1)
        conv1 = self._apply_film(conv1, sigma_map, self.film_1)

        down2 = self.down2(conv1)
        conv2 = self.conv2(down2)
        conv2 = self._apply_film(conv2, sigma_map, self.film_2)

        # Decoder
        up1 = self.up1(conv2, conv1)
        conv3 = self.conv3(up1)
        conv3 = self._apply_film(conv3, sigma_map, self.film_3)

        up2 = self.up2(conv3, inx)
        conv4 = self.conv4(up2)
        conv4 = self._apply_film(conv4, sigma_map, self.film_4)

        out = self.outc(conv4)
        return out


class Network(nn.Module):
    """
    Wrapper: FCN noise estimator (predicts log-sigma) + FiLM-modulated UNet denoiser.
    The Network returns (sigma_map, denoised_out).
    """
    def __init__(self):
        super(Network, self).__init__()
        self.fcn = FCN()
        self.unet = UNet()

    def forward(self, x):
        """
        x: noisy RGB image, (B,3,H,W)
        returns: (noise_level_est (sigma_map), denoised_out)
        """
        # Predict log-sigma
        log_sigma = self.fcn(x)  # (B,3,H,W)

        # Convert to sigma and clamp for stability
        sigma = torch.exp(log_sigma)
        sigma = sigma.clamp(SIGMA_MIN, SIGMA_MAX)

        # Safety re-clamp before leaving the network
        sigma_map = sigma.clamp(SIGMA_MIN, SIGMA_MAX)

        # Denoiser predicts residual, then add noisy input
        out = self.unet(x, sigma_map) + x
        # UNet residual output
        residual = self.unet(x, sigma_map)

        # Clean NaNs from UNet before adding to input
        residual = torch.nan_to_num(residual, nan=0.0, posinf=0.0, neginf=0.0)

        # Clamp residual magnitude to avoid explosions
        residual = residual.clamp(-1.0, 1.0)

        # Final output (still safe)
        out = x + residual

        # Clamp output to valid range
        out = out.clamp(0.0, 1.0)

        return sigma_map, out



class fixed_loss(nn.Module):
    """
    Augmented Lagrangian loss:

    L = λ_nll   * NLL(noisy, out, sigma)
      + λ_recon * MSE(out, gt)
      + λ_asym  * asymmetric noise-map loss (overestimation only)
      + [ λ_tv * max(0, TV(sigma) - ε) + (ρ/2) * max(0, TV(sigma) - ε)^2 ]

    est_noise is expected to be the sigma_map (std) from Network.forward.

    The Lagrange multiplier λ_tv is updated outside this class in the training
    loop using:
        λ_tv ← λ_tv + ρ * max(0, avg_TV - ε)
    """
    def __init__(self,
                 lambda_nll: float = 0.015,
                 lambda_recon: float = 5.0,
                 lambda_asym: float = 0.5,
                 epsilon: float = 0.2,
                 rho: float = 0.01,
                 lambda_tv_init: float = 0.0):
        super().__init__()

        # weights
        self.lambda_nll = lambda_nll
        self.lambda_recon = lambda_recon
        self.lambda_asym = lambda_asym

        # Augmented Lagrangian parameters for TV
        self.epsilon = epsilon            # TV target
        self.rho = rho                    # penalty parameter
        self.lambda_tv = lambda_tv_init   # Lagrange multiplier (updated per epoch)

    def forward(
        self,
        noisy_image,
        out_image,
        gt_image,
        est_noise,
        gt_noise,
        if_asym,
        debug: bool = False
    ):
        # ---------------------------------------------------------
        # 1. Safe sigma: clamp to [SIGMA_MIN, SIGMA_MAX]
        # ---------------------------------------------------------
        est_noise = torch.nan_to_num(est_noise, nan=SIGMA_MIN,
                              posinf=SIGMA_MAX,
                              neginf=SIGMA_MIN)

        est_noise = est_noise.clamp(SIGMA_MIN, SIGMA_MAX)

        sigma2 = est_noise * est_noise

        # ---------------------------------------------------------
        # 2. Clamp images to [0,1] and compute residual
        # ---------------------------------------------------------
        noisy_clamped = noisy_image.clamp(0.0, 1.0)
        out_clamped = out_image.clamp(0.0, 1.0)
        gt_clamped = gt_image.clamp(0.0, 1.0)
        residual = noisy_clamped - out_clamped
        residual2 = residual ** 2

        # ---------------------------------------------------------
        # 3. NLL loss (Gaussian heteroscedastic)
        #     0.5 * ((y-µ)² / σ²  + log(σ²))
        # ---------------------------------------------------------
        nll_map = 0.5 * (residual2 / sigma2 + torch.log(sigma2 + EPS))
        nll_loss = torch.mean(nll_map)

        # ---------------------------------------------------------
        # 4. Reconstruction (MSE to clean GT)
        # ---------------------------------------------------------
        recon_loss = F.mse_loss(out_clamped, gt_clamped)

        # ---------------------------------------------------------
        # 5. Asymmetric noise penalty (overestimation only)
        # ---------------------------------------------------------
        gt_noise_safe = gt_noise.clamp(SIGMA_MIN, SIGMA_MAX)
        over = torch.clamp(est_noise - gt_noise_safe, min=0.0)
        asym_loss = torch.mean(if_asym * over * over)

        # ---------------------------------------------------------
        # 6. TV smoothness on sigma
        # ---------------------------------------------------------
        h_x = est_noise.size(2)
        w_x = est_noise.size(3)
        count_h = self._tensor_size(est_noise[:, :, 1:, :])
        count_w = self._tensor_size(est_noise[:, :, :, 1:])

        h_tv = ((est_noise[:, :, 1:, :] - est_noise[:, :, :h_x - 1, :]) ** 2).sum()
        w_tv = ((est_noise[:, :, :, 1:] - est_noise[:, :, :, :w_x - 1]) ** 2).sum()
        tvloss = h_tv / count_h + w_tv / count_w  # TV(sigma)

        # ---------------------------------------------------------
        # 7. Augmented Lagrangian TV penalty
        # ---------------------------------------------------------
        tv_violation = torch.clamp(tvloss - self.epsilon, min=0.0)
        tv_penalty = self.lambda_tv * tv_violation + 0.5 * self.rho * (tv_violation ** 2)

        # ---------------------------------------------------------
        # 8. Final weighted loss
        # ---------------------------------------------------------
        loss = (
            self.lambda_nll * nll_loss
            + self.lambda_recon * recon_loss
            + self.lambda_asym * asym_loss
            + tv_penalty
        )

        if not torch.isfinite(loss):
            # Optional: debug print here if you want
            pass

        if not debug:
            return loss

        return loss, {
            "nll": nll_loss.detach(),
            "recon": recon_loss.detach(),
            "asym": asym_loss.detach(),
            "tv": tvloss.detach(),
            "sigma_min": est_noise.min().item(),
            "sigma_max": est_noise.max().item(),
            "residual_mean": residual.abs().mean().item(),
        }

    def _tensor_size(self, t):
        return t.size(1) * t.size(2) * t.size(3)
