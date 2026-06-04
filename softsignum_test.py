"""SOFTSIGNUM TEST — tanh(τ·m) vs sign(m) на синтетическом SGD.
Гипотеза: мягкий знак сходится стабильнее жёсткого."""
import torch, json

torch.manual_seed(42)
device = 'cuda'
d, iters = 100, 500

def sign_opt(w, g, m, lr=0.1, beta=0.9):
    m = beta*m + (1-beta)*g
    return w - lr*torch.sign(m), m

def soft_opt(w, g, m, lr=0.1, beta=0.9, tau=1.0):
    m = beta*m + (1-beta)*g
    return w - lr*torch.tanh(tau*m), m

results = {}
for name, opt in [('sign', sign_opt), ('soft', soft_opt)]:
    w = torch.randn(d, device=device)
    m = torch.zeros(d, device=device)
    mse_hist = []
    for _ in range(iters):
        g = torch.randn(d, device=device)  # шумовой градиент
        w, m = opt(w, g, m)
        mse_hist.append(w.pow(2).mean().item())
    
    # Метрики: финальное MSE, std окна, колебания
    final_mse = mse_hist[-1]
    tail = mse_hist[-100:]
    results[name] = {
        'final_mse': round(final_mse, 4),
        'tail_mean': round(sum(tail)/len(tail), 4),
        'tail_std': round((sum((x-sum(tail)/len(tail))**2 for x in tail)/len(tail))**0.5, 4),
        'oscillation': round(max(tail)-min(tail), 4),
    }
    print(f"[{name:5s}] final MSE={final_mse:.4f} | tail mean={results[name]['tail_mean']:.4f} | osc={results[name]['oscillation']:.4f}")

ok = results['soft']['tail_std'] < results['sign']['tail_std']
print(f"\n{'✅' if ok else '❌'} SoftSignum: стабильнее sign ({results['soft']['tail_std']:.4f} vs {results['sign']['tail_std']:.4f})")
with open('test_results.json','w') as f: json.dump({'passed':ok,'results':results},f,indent=2)
