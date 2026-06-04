"""GSOv3c — ВСЁ одним вектором. 
Momentum хранится как один flat-вектор на всю модель.
SoftSignum = tanh(τ * mom) применяется одним вызовом.
Никаких per-param циклов кроме финального split для p.data.
"""
import torch, time, json
from torch.optim import Optimizer
import torch.nn as nn, torch.nn.functional as F
import torchvision, torchvision.transforms as transforms


class GSOv3c(Optimizer):
    def __init__(self, params, lr=1e-3, lgi_lambda=2.0, tau=10.0,
                 beta=0.9, eps=1e-8, weight_decay=0.01):
        defaults = dict(lr=lr, lgi_lambda=lgi_lambda, tau=tau, beta=beta,
                        eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr, lam, tau = group['lr'], group['lgi_lambda'], group['tau']
            beta, eps, wd = group['beta'], group['eps'], group['weight_decay']

            params_with_grad = [p for p in group['params'] if p.grad is not None]
            if not params_with_grad:
                continue

            device, dtype = params_with_grad[0].device, params_with_grad[0].dtype

            # ── 1. Все градиенты → один вектор ──────────────────────────
            shapes_n = [(p.shape, p.numel()) for p in params_with_grad]
            grads = []
            for p, (_, _) in zip(params_with_grad, shapes_n):
                g = p.grad.data
                if wd != 0:
                    g = g.add(p.data, alpha=wd)
                grads.append(g.flatten())
            flat_g = torch.cat(grads)  # [total_params]

            # ── 2. LGI probe: глобальная дисперсия → damping ────────────
            gs = self.state.setdefault('__global__', {})
            if 'v1' not in gs:
                gs['v1'] = torch.zeros_like(flat_g)
                gs['v2'] = torch.zeros_like(flat_g)
            gs['v1'].mul_(0.9).add_(flat_g, alpha=0.1)
            gs['v2'].mul_(0.999).addcmul_(flat_g, flat_g, value=0.001)
            rho = (gs['v2'] - gs['v1'].pow(2)).clamp(min=0).mean()
            damping = float(torch.exp(-lam * rho).clamp(0.1, 1.0))

            # ── 3. ОДИН momentum-вектор на всю модель ────────────────────
            if 'mom' not in gs:
                gs['mom'] = torch.zeros_like(flat_g)
            gs['mom'].mul_(beta).add_(flat_g, alpha=1 - beta)
            # SoftSignum — ОДНИМ вызовом
            direction = torch.tanh(tau * gs['mom'])

            # ── 4. ОДИН шаг: direction * lr * damping, применяем per-param ──
            offset = 0
            for p, (shape, n) in zip(params_with_grad, shapes_n):
                p.data.add_(direction[offset:offset + n].reshape(shape),
                           alpha=-lr * damping)
                offset += n

        return None


class QuickNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256*4*4, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def make_loaders(batch=128):
    tr = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
    ])
    te = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
    ])
    train = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=tr)
    test = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=te)
    train = torch.utils.data.Subset(train, torch.randperm(len(train))[:10000])
    return (torch.utils.data.DataLoader(train, batch, shuffle=True, num_workers=2),
            torch.utils.data.DataLoader(test, 256, shuffle=False, num_workers=2))


def run(name, opt_fn, tr, te, device, epochs=5):
    torch.manual_seed(42)
    model = QuickNet().to(device)
    opt = opt_fn(model.parameters())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    print(f"\n▶  {name}")
    t0_total = time.time()
    for ep in range(1, epochs+1):
        t0 = time.time()
        model.train()
        correct = total = 0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            correct += model(x).argmax(1).eq(y).sum().item()
            total += y.size(0)
        model.eval()
        tc = tt = 0
        with torch.no_grad():
            for x, y in te:
                x, y = x.to(device), y.to(device)
                tc += model(x).argmax(1).eq(y).sum().item()
                tt += y.size(0)
        sched.step()
        ep_t = time.time() - t0
        print(f"  Ep {ep}: train={100*correct/total:.1f}% test={100*tc/tt:.1f}% {ep_t:.1f}s")

    total_t = round(time.time() - t0_total, 1)
    print(f"  → {total_t}s")
    return total_t


if __name__ == '__main__':
    device = torch.device('cuda')
    tr, te = make_loaders()

    # Сравниваем: AdamW vs GSOv3c с разными tau
    for name, fn in [
        ('AdamW', lambda p: torch.optim.AdamW(p, lr=1e-3, weight_decay=0.01)),
        ('GSOv3c τ=5', lambda p: GSOv3c(p, lr=1e-3, tau=5.0)),
        ('GSOv3c τ=10', lambda p: GSOv3c(p, lr=1e-3, tau=10.0)),
        ('GSOv3c τ=20', lambda p: GSOv3c(p, lr=1e-3, tau=20.0)),
    ]:
        t = run(name, fn, tr, te, device, epochs=5)
