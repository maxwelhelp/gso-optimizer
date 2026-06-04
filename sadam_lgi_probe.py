"""S-ADAM LGI PROBE — обнаружение сингулярностей ReLU.
Гипотеза: ρ_t=Var(∂f/∂v) выше на изломах чем на гладких участках."""
import torch, torch.nn as nn, numpy as np, json

device = 'cuda'
torch.manual_seed(42)

def lgi_variance(fn, x, n_dir=50):
    x = x.clone().requires_grad_(True)
    y = fn(x).sum(); y.backward(); g0 = x.grad.clone()
    diffs = []
    for _ in range(n_dir):
        d = torch.randn_like(x); d /= d.norm()
        x2 = (x + 0.01*d).detach().requires_grad_(True)
        fn(x2).sum().backward()
        diffs.append((x2.grad - g0).norm().item())
    return np.var(diffs), np.mean(diffs)

zones = {'at_kink': torch.randn(256,device=device)*0.1, 'away': torch.randn(256,device=device)*3.0}
results = {}

print(f"{'Activation':12} {'at_kink':>10} {'away':>10} {'ratio':>8}")
for name, fn in [('ReLU',nn.ReLU()),('GELU',nn.GELU()),('SiLU',nn.SiLU()),('Tanh',nn.Tanh())]:
    v_kink, _ = lgi_variance(fn, zones['at_kink'])
    v_away, _ = lgi_variance(fn, zones['away'])
    ratio = v_kink/max(v_away,1e-9)
    results[name] = {'kink': round(v_kink,6), 'away': round(v_away,6), 'ratio': round(ratio,1)}
    print(f"{name:12} {v_kink:10.6f} {v_away:10.6f} {ratio:7.1f}x")

relu_r = results['ReLU']['ratio']
ok = relu_r > 2.0
print(f"\n{'✅' if ok else '❌'} S-Adam: ReLU kink/away = {relu_r:.1f}x (нужно > 2x)")

# Damping demo
if ok:
    rho = results['ReLU']['kink']
    print(f"Damping exp(-λ·{rho:.4f}):")
    for lam in [0.5,1,2,5]:
        print(f"  λ={lam:.1f} → {np.exp(-lam*rho)*100:.0f}% шага")

with open('test_results.json','w') as f: json.dump({'passed':ok,'results':results},f,indent=2)
