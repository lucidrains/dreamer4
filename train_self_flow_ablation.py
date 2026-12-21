# /// script
# dependencies = [
#   "einops",
#   "fire",
#   "torch",
#   "torchvision",
#   "dreamer4",
# ]
# [tool.uv.sources]
# dreamer4 = { path = "." }
# ///
"""
Self-Flow verification & A/B ablation on unconditional Fashion-MNIST (zero labels),
mirroring `rectified-flow-pytorch/train_self_flow_ablation.py` on `DynamicsWorldModel`.

The only difference between the two runs is two kwargs on `SelfFlow`:
  - baseline_fm: SelfFlow(model, mask_ratio = 0.0,  repr_loss_weight = 0.0)
  - self_flow:   SelfFlow(model, mask_ratio = 0.25, repr_loss_weight = 0.8)

Usage:
  python train_self_flow_ablation.py
"""

from __future__ import annotations

import time
from collections import namedtuple
from pathlib import Path

import fire
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from einops import rearrange, repeat
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor
from torchvision.utils import save_image

from dreamer4 import DynamicsWorldModel, SelfFlow, logit_normal_schedule
from dreamer4.dreamer4 import extract_flow_tokens

# constants

NORM_MEAN = 0.2860
NORM_STD = 0.3530

EvalData = namedtuple('EvalData', (
    'train_latents',
    'train_labels',
    'test_latents',
    'test_images',
    'test_labels',
    'real_feats',
    'val_signal_levels',
    'val_noise'
))

# helpers

def exists(v):
    return v is not None

def images_to_latents(images: Tensor) -> Tensor:
    normed = (images - NORM_MEAN) / NORM_STD
    return rearrange(normed, 'b 1 (h p1) (w p2) -> b 1 (h w) (p1 p2)', p1 = 4, p2 = 4)

def latents_to_images(latents: Tensor) -> Tensor:
    if latents.ndim == 5:
        latents = latents[:, :, 0]

    images = rearrange(latents, 'b 1 (h w) (p1 p2) -> b 1 (h p1) (w p2)', h = 7, w = 7, p1 = 4, p2 = 4)
    return images * NORM_STD + NORM_MEAN

# part 1: structural & mathematical parity checks against rectified-flow-pytorch

def verify_invariants():
    print('=== Part 1: Self-Flow Invariant & Parity Checks ===', flush = True)
    torch.manual_seed(0)

    # align layer ratios (0.3D, 0.7D)

    for depth, expected in ((2, (0, 1)), (6, (1, 3)), (12, (3, 7)), (28, (7, 19))):
        model = DynamicsWorldModel(
            dim = 16,
            dim_latent = 8,
            num_latent_tokens = 4,
            num_spatial_tokens = 4,
            depth = depth,
            attn_heads = 2,
            attn_dim_head = 8
        )

        self_flow = SelfFlow(model)
        assert (self_flow.student_align_layer, self_flow.teacher_align_layer) == expected

    # logit-normal schedule (0 = noise, 1 = data)

    times = logit_normal_schedule((100_000,))
    assert abs(times.mean().item() - 0.5) < 0.01
    assert abs(times.std().item() - 0.208) < 0.01
    assert logit_normal_schedule((100_000,), loc = 1.0).mean().item() < 0.35

    # dual-timestep scheduling, shared noise, eval teacher, shortcut forcing & flow-token slicing

    model = DynamicsWorldModel(
        dim = 32,
        dim_latent = 8,
        num_latent_tokens = 16,
        num_spatial_tokens = 16,
        num_register_tokens = 8,
        depth = 6,
        attn_heads = 4,
        attn_dim_head = 8,
        prob_shortcut_train = 0.5,
        use_loss_normalization = True
    )

    self_flow = SelfFlow(model, mask_ratio = 0.25, repr_loss_weight = 0.8)
    ema_teacher = self_flow.teacher_model.ema_model

    assert not any('online_model' in k for k in self_flow.state_dict().keys())

    captured = {}

    def spy(module, on_call):
        orig_forward = module.forward

        def wrapped(*args, **kwargs):
            on_call(*args, **kwargs)
            return orig_forward(*args, **kwargs)

        module.forward = wrapped

    spy(model, lambda **kw: captured.update(
        student_levels = kw['signal_levels'].clone(),
        student_noise = kw['noise'].clone()
    ))

    spy(ema_teacher, lambda **kw: captured.update(
        teacher_levels = kw['signal_levels'].clone(),
        teacher_noise = kw['noise'].clone(),
        teacher_training = ema_teacher.training,
        teacher_pred_only = kw.get('return_pred_only')
    ))

    spy(self_flow.projector, lambda tokens: captured.update(projector_shape = tuple(tokens.shape)))

    teacher_norm_before = ema_teacher.flow_loss_normalizer.exp_avg_sq.clone()
    self_flow.train()
    ema_teacher.train()

    loss, breakdown = self_flow(
        latents = torch.randn(64, 4, 16, 8),
        step_sizes_log2 = 0,
        return_loss_breakdown = True
    )
    loss.backward()

    student_levels = captured['student_levels']
    teacher_levels = captured['teacher_levels']
    teacher_levels_expanded = rearrange(teacher_levels, 'b t -> b t 1 1')
    projector_shape = captured['projector_shape']

    assert student_levels.shape == (64, 4, 1, 16)
    assert teacher_levels.shape == (64, 4)
    assert (student_levels <= teacher_levels_expanded).all()

    cleaner_frac = (student_levels < teacher_levels_expanded).float().mean().item()
    expected_mean = (model.max_steps - 1) / 2.0
    actual_mean = student_levels.float().mean().item()

    assert 0.35 < cleaner_frac < 0.65
    assert abs(actual_mean - expected_mean) < 3.0
    assert torch.equal(captured['student_noise'], captured['teacher_noise'])
    assert captured['teacher_training'] is False
    assert captured['teacher_pred_only'] is True
    assert all(not exists(p.grad) for p in ema_teacher.parameters())
    assert torch.equal(ema_teacher.flow_loss_normalizer.exp_avg_sq, teacher_norm_before)
    assert model.training
    assert projector_shape == (64, 4, 16, 32)
    assert torch.allclose(loss, breakdown.model_loss + breakdown.repr_loss * self_flow.repr_loss_weight)

    # shortcut forcing step with dual-timestep scheduling

    shortcut_loss, shortcut_losses, shortcut_repr = self_flow(
        latents = torch.randn(4, 3, 16, 8),
        step_sizes_log2 = 2,
        return_all_losses = True
    )
    assert torch.isfinite(shortcut_loss) and shortcut_losses.shortcut.item() > 0. and torch.isfinite(shortcut_repr)

    print(
        f'  [OK] align layers, logit-normal, dual-timestep marginal (mean={actual_mean:.1f} vs {expected_mean:.1f}), '
        f'strictly_cleaner={cleaner_frac:.1%}, shared noise, eval teacher, shortcut forcing, flow tokens {projector_shape}',
        flush = True
    )

# reference evaluator cnn for ffd (mini-fid) & inpainting class preservation

class EvalCNN(nn.Module):
    def __init__(self, feat_dim = 128, num_classes = 10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding = 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride = 2, padding = 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride = 2, padding = 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, feat_dim, 3, padding = 1), nn.BatchNorm2d(feat_dim), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        self.head = nn.Linear(feat_dim, num_classes)

    def features(self, x: Tensor) -> Tensor:
        return self.conv(x)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.conv(x))

def load_or_train_eval_cnn(data_dir: Path, ckpt_path: Path, device: torch.device) -> EvalCNN:
    cnn = EvalCNN().to(device)

    if ckpt_path.exists():
        cnn.load_state_dict(torch.load(ckpt_path, map_location = device, weights_only = True))
        return cnn.eval()

    torch.manual_seed(0)
    dataset = FashionMNIST(str(data_dir), train = True, download = True, transform = ToTensor())
    optim = AdamW(cnn.parameters(), lr = 2e-3, weight_decay = 1e-4)

    for _ in range(4):
        for images, labels in DataLoader(dataset, batch_size = 256, shuffle = True):
            optim.zero_grad()
            F.cross_entropy(cnn(images.to(device)), labels.to(device)).backward()
            optim.step()

    ckpt_path.parent.mkdir(parents = True, exist_ok = True)
    torch.save(cnn.state_dict(), ckpt_path)
    return cnn.eval()

# metrics & sampling

def frechet_distance(real: Tensor, generated: Tensor) -> float:
    real, generated = real.double().cpu(), generated.double().cpu()
    mu_r, mu_g = real.mean(0), generated.mean(0)
    eye = 1e-6 * torch.eye(real.shape[1], dtype = torch.float64)

    cov_r = (real - mu_r).T.cov() + eye
    cov_g = (generated - mu_g).T.cov() + eye

    eigvals_r, eigvecs_r = torch.linalg.eigh(cov_r)
    sqrt_r = eigvecs_r @ torch.diag(eigvals_r.clamp_min(0.).sqrt()) @ eigvecs_r.T

    mid = sqrt_r @ cov_g @ sqrt_r
    mid_eigvals = torch.linalg.eigvalsh(0.5 * (mid + mid.T)).clamp_min(0.)

    dist = (mu_r - mu_g).square().sum() + cov_r.trace() + cov_g.trace() - 2. * mid_eigvals.sqrt().sum()
    return float(dist.clamp_min(0.))

def linear_probe(
    train_x: Tensor,
    train_y: Tensor,
    test_x: Tensor,
    test_y: Tensor,
    ridge = 1e-1
) -> float:
    train_x, test_x = train_x.float().cpu(), test_x.float().cpu()
    mean = train_x.mean(0, keepdim = True)
    std = train_x.std(0, keepdim = True).clamp_min(1e-5)

    def add_bias(x):
        return torch.cat(((x - mean) / std, torch.ones(x.shape[0], 1)), dim = 1)

    train_x, test_x = add_bias(train_x), add_bias(test_x)

    reg = ridge * torch.eye(train_x.shape[1])
    reg[-1, -1] = 0.

    targets = F.one_hot(train_y.cpu(), 10).float()
    weights = torch.linalg.solve(train_x.T @ train_x + reg, train_x.T @ targets)

    return float(((test_x @ weights).argmax(-1) == test_y.cpu()).float().mean() * 100.)

@torch.no_grad()
def euler_sample(
    ema: DynamicsWorldModel,
    batch_size: int,
    steps: int = 16,
    known_latents: Tensor | None = None,
    known_mask: Tensor | None = None,
    device: torch.device = torch.device('cpu')
) -> Tensor:
    is_inpaint = exists(known_latents)

    if is_inpaint:
        batch_size = known_latents.shape[0]
        known = rearrange(known_latents.to(device), 'b t n d -> b t 1 n d')
        mask = repeat(known_mask.to(device = device, dtype = torch.bool), 'n -> b 1 1 n', b = batch_size)
        mask_latent = rearrange(mask, '... -> ... 1')
        x = torch.where(mask_latent, known, torch.randn_like(known))
    else:
        x = torch.randn((batch_size, 1, 1, ema.num_latent_tokens, ema.dim_latent), device = device)

    step_size = ema.max_steps // steps
    step_sizes_log2 = torch.zeros(batch_size, dtype = torch.long, device = device)

    for step_idx in range(steps):
        level = min(step_idx * step_size, ema.max_steps - 1)

        if is_inpaint:
            signal_levels = torch.where(mask, ema.max_steps - 1, level)
        else:
            signal_levels = torch.full((batch_size, 1), level, dtype = torch.long, device = device)

        times = ema.get_times_from_signal_level(signal_levels, x)

        pred = ema(
            latents = x,
            signal_levels = signal_levels,
            step_sizes_log2 = step_sizes_log2,
            latent_is_noised = True,
            latent_has_view_dim = True,
            return_pred_only = True
        ).flow

        flow = (pred - x) / (1. - times).clamp(min = 1e-5) if ema.pred_orig_latent else pred

        if is_inpaint:
            flow = flow.masked_fill(mask_latent, 0.)

        x = x + flow * (step_size / ema.max_steps)

    return latents_to_images(x).clamp(0., 1.)

@torch.no_grad()
def evaluate(
    self_flow: SelfFlow,
    cnn: EvalCNN,
    data: EvalData,
    device: torch.device,
    save_prefix: Path | None = None
) -> dict:
    ema = self_flow.teacher_model.ema_model.eval()
    zero_step = torch.zeros(data.val_signal_levels.shape[0], dtype = torch.long, device = device)

    # 1. held-out uniform-t prediction mse

    val_latents = data.test_latents[:256].to(device)
    val_noise = rearrange(data.val_noise.to(device), 'b t n d -> b t 1 n d')

    pred = ema(
        latents = val_latents,
        signal_levels = data.val_signal_levels.to(device),
        step_sizes_log2 = zero_step,
        noise = val_noise,
        return_pred_only = True
    )

    val_latents_5d = rearrange(val_latents, 'b t n d -> b t 1 n d')
    target = val_latents_5d if ema.pred_orig_latent else (val_latents_5d - val_noise)
    val_mse = float(F.mse_loss(pred.flow, target))

    # 2. label-free intermediate representation probe at mid-noise (t = 0.5)

    mid_signal_level = ema.max_steps // 2

    def extract_reps(latents: Tensor):
        student_reps, teacher_reps = [], []
        gen = torch.Generator().manual_seed(123)

        for chunk in latents.split(250):
            x = chunk.to(device)
            batch = x.shape[0]
            noise = rearrange(torch.randn(x.shape, generator = gen).to(device), 'b t n d -> b t 1 n d')
            signal_levels = torch.full((batch, 1), mid_signal_level, dtype = torch.long, device = device)
            step_sizes_log2 = torch.zeros(batch, dtype = torch.long, device = device)

            _, (_, intermediates) = ema(
                latents = x,
                signal_levels = signal_levels,
                step_sizes_log2 = step_sizes_log2,
                noise = noise,
                return_pred_only = True,
                return_intermediates = True
            )

            student_tokens = extract_flow_tokens(intermediates.main.layer_hiddens[self_flow.student_align_layer], intermediates.packed_tokens_shape)
            teacher_tokens = extract_flow_tokens(intermediates.main.layer_hiddens[self_flow.teacher_align_layer], intermediates.packed_tokens_shape)

            student_reps.append(student_tokens.mean(dim = (1, 2)).cpu())
            teacher_reps.append(teacher_tokens.mean(dim = (1, 2)).cpu())

        return torch.cat(student_reps), torch.cat(teacher_reps)

    train_student, train_teacher = extract_reps(data.train_latents[:1000])
    test_student, test_teacher = extract_reps(data.test_latents[:1000])

    probe_student = linear_probe(train_student, data.train_labels[:1000], test_student, data.test_labels[:1000])
    probe_teacher = linear_probe(train_teacher, data.train_labels[:1000], test_teacher, data.test_labels[:1000])

    # 3. unconditional generation ffd (mini-fid)

    torch.manual_seed(999)
    generated = euler_sample(ema, batch_size = 256, steps = 16, device = device)
    ffd = frechet_distance(data.real_feats, cnn.features(generated).cpu())

    # 4. zero-shot top-half -> bottom-half inpainting via per-token signal_levels

    torch.manual_seed(777)
    known_mask = torch.zeros(7, 7, dtype = torch.bool)
    known_mask[:3, :] = True

    inpaint_images = data.test_images[256:384].to(device)
    inpaint_labels = data.test_labels[256:384].to(device)

    inpaint_out = euler_sample(
        ema,
        batch_size = inpaint_images.shape[0],
        steps = 16,
        known_latents = data.test_latents[256:384],
        known_mask = rearrange(known_mask, 'h w -> (h w)'),
        device = device
    )

    inpaint_mse = float(F.mse_loss(inpaint_out[:, :, 12:, :], inpaint_images[:, :, 12:, :]))
    inpaint_acc = float((cnn(inpaint_out).argmax(-1) == inpaint_labels).float().mean() * 100.)

    if exists(save_prefix):
        save_prefix.parent.mkdir(parents = True, exist_ok = True)
        save_image(generated[:64].cpu(), f'{save_prefix}_samples.png', nrow = 8)

        masked = inpaint_images[:16].cpu().clone()
        masked[:, :, 12:, :] = 0.5
        save_image(torch.cat((inpaint_images[:16].cpu(), masked, inpaint_out[:16].cpu())), f'{save_prefix}_inpaint.png', nrow = 16)

    return dict(
        val_mse = val_mse,
        probe_student = probe_student,
        probe_teacher = probe_teacher,
        ffd = ffd,
        inpaint_mse = inpaint_mse,
        inpaint_acc = inpaint_acc
    )

# main

def train(
    steps = 800,
    eval_every = 400,
    batch_size = 64,
    lr = 1.5e-3,
    dim = 128,
    depth = 6,
    heads = 4,
    pred_orig_latent = True,
    mask_ratio = 0.25,
    repr_loss_weight = 0.8,
    seed = 42,
    data_dir = './data/fashion_mnist',
    out_dir = './results_self_flow_ablation'
):
    verify_invariants()

    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    data_path, out_path = Path(data_dir), Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)

    cnn = load_or_train_eval_cnn(data_path, out_path / 'eval_cnn.pt', device)

    train_ds = FashionMNIST(str(data_path), train = True, download = True)
    test_ds = FashionMNIST(str(data_path), train = False, download = True)

    train_images = rearrange(train_ds.data.float() / 255., 'b h w -> b 1 h w')
    test_images = rearrange(test_ds.data.float() / 255., 'b h w -> b 1 h w')
    train_labels, test_labels = train_ds.targets.long(), test_ds.targets.long()

    train_latents = images_to_latents(train_images)
    test_latents = images_to_latents(test_images)

    with torch.no_grad():
        real_feats = torch.cat([cnn.features(chunk.to(device)).cpu() for chunk in test_images[:2000].split(256)])

    batch_gen = torch.Generator().manual_seed(seed)
    batches = [torch.randint(0, len(train_ds), (batch_size,), generator = batch_gen) for _ in range(steps)]

    max_steps = 64

    eval_data = EvalData(
        train_latents = train_latents,
        train_labels = train_labels,
        test_latents = test_latents,
        test_images = test_images,
        test_labels = test_labels,
        real_feats = real_feats,
        val_signal_levels = rearrange(torch.linspace(5, max_steps - 5, 256).long(), 'b -> b 1'),
        val_noise = torch.randn((256, 1, 49, 16), generator = torch.Generator().manual_seed(2026))
    )

    runs = (
        ('baseline_fm', dict(mask_ratio = 0.0,        repr_loss_weight = 0.0)),
        ('self_flow',   dict(mask_ratio = mask_ratio, repr_loss_weight = repr_loss_weight))
    )

    finals = {}
    space = 'x-space' if pred_orig_latent else 'v-space'
    print(f'\n=== Part 2: Dreamer4 Self-Flow A/B (Fashion-MNIST, DynamicsWorldModel {space} dim={dim} depth={depth}, steps={steps}, dev={device}) ===', flush = True)

    for name, sf_kwargs in runs:
        torch.manual_seed(seed)

        model = DynamicsWorldModel(
            dim = dim,
            dim_latent = 16,
            num_latent_tokens = 49,
            num_spatial_tokens = 49,
            num_register_tokens = 0,
            depth = depth,
            time_block_every = 100,
            attn_heads = heads,
            attn_dim_head = dim // heads,
            max_steps = max_steps,
            pred_orig_latent = pred_orig_latent,
            loss_weight_fn = None,
            prob_shortcut_train = 0.0,
            predict_terminals = False,
            transformer_kwargs = dict(use_attn_pool = False)
        ).to(device)

        self_flow = SelfFlow(
            model = model,
            ema_kwargs = dict(beta = 0.99, update_after_step = 0, update_every = 1),
            **sf_kwargs
        ).to(device)

        optim = AdamW(self_flow.parameters(), lr = lr, weight_decay = 1e-4)
        scheduler = CosineAnnealingLR(optim, T_max = steps, eta_min = 5e-5)

        start_time = time.perf_counter()
        print(f'\n--- {name} ({sf_kwargs}) ---', flush = True)

        for step in range(1, steps + 1):
            self_flow.train()
            optim.zero_grad()

            self_flow(latents = train_latents[batches[step - 1]].to(device)).backward()
            nn.utils.clip_grad_norm_(self_flow.parameters(), 1.0)

            optim.step()
            scheduler.step()
            self_flow.post_training_step_update()

            if step % eval_every == 0 or step == steps:
                save_prefix = out_path / name if step == steps else None
                metrics = evaluate(self_flow, cnn, eval_data, device, save_prefix = save_prefix)

                print(
                    f'step {step:4d} ({time.perf_counter() - start_time:5.1f}s) | '
                    f'val_mse={metrics["val_mse"]:.4f} | '
                    f'probe(L{self_flow.student_align_layer + 1}={metrics["probe_student"]:4.1f}% '
                    f'L{self_flow.teacher_align_layer + 1}={metrics["probe_teacher"]:4.1f}%) | '
                    f'FFD={metrics["ffd"]:5.2f} | '
                    f'inpaint={metrics["inpaint_mse"]:.4f} ({metrics["inpaint_acc"]:4.1f}%)',
                    flush = True
                )

                finals[name] = metrics

    baseline, self_flow_metrics = finals['baseline_fm'], finals['self_flow']

    rows = (
        ('Val Pred MSE (↓)',                                  baseline['val_mse'],       self_flow_metrics['val_mse'],       '.4f', ''),
        (f'Linear Probe L{self_flow.student_align_layer + 1} (↑)', baseline['probe_student'], self_flow_metrics['probe_student'], '.1f', '%'),
        (f'Linear Probe L{self_flow.teacher_align_layer + 1} (↑)', baseline['probe_teacher'], self_flow_metrics['probe_teacher'], '.1f', '%'),
        ('Uncond FFD / FID (↓)',                              baseline['ffd'],           self_flow_metrics['ffd'],           '.2f', ''),
        ('Zero-Shot Inpaint (↓)',                             baseline['inpaint_mse'],   self_flow_metrics['inpaint_mse'],   '.4f', ''),
        ('Inpaint Class Acc (↑)',                             baseline['inpaint_acc'],   self_flow_metrics['inpaint_acc'],   '.1f', '%')
    )

    print(f'\n{"metric":24s} | {"baseline":>10s} | {"self_flow":>10s} | {"delta":>10s}')
    print('-' * 63)

    for label, base_val, sf_val, fmt, suffix in rows:
        width = 10 - len(suffix)
        print(f'{label:24s} | {base_val:>{width}{fmt}}{suffix} | {sf_val:>{width}{fmt}}{suffix} | {sf_val - base_val:>+{width}{fmt}}{suffix}')

if __name__ == '__main__':
    fire.Fire(train)
