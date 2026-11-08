import time
import torch
import numpy as np
from sklearn.datasets import make_moons
from engine import Value

np.random.seed(42)
torch.manual_seed(42)

# --- Task 4: Verify against PyTorch autograd and numerical gradients ---
def verify_gradients():
    print("=== Task 4: Gradient Verification ===")
    a_val, b_val, c_val = 2.0, -3.0, 4.0
    eps = 1e-6

  
    a = Value(a_val)
    b = Value(b_val)
    c = Value(c_val)
    f_custom = ((a * b + c) ** 2).relu()
    f_custom.backward()

    # PyTorch Autograd
    ta = torch.tensor(a_val, requires_grad=True)
    tb = torch.tensor(b_val, requires_grad=True)
    tc = torch.tensor(c_val, requires_grad=True)
    f_torch = ((ta * tb + tc) ** 2).relu().sum()
    f_torch.backward()

    # Numerical Estimates
    def eval_fn(va, vb, vc):
        return max(0.0, (va * vb + vc) ** 2)

    num_a = (eval_fn(a_val + eps, b_val, c_val) - eval_fn(a_val - eps, b_val, c_val)) / (2 * eps)
    num_b = (eval_fn(a_val, b_val + eps, c_val) - eval_fn(a_val, b_val - eps, c_val)) / (2 * eps)
    num_c = (eval_fn(a_val, b_val, c_val + eps) - eval_fn(a_val, b_val, c_val - eps)) / (2 * eps)

    diffs = [
        abs(a.grad - ta.grad.item()), abs(b.grad - tb.grad.item()), abs(c.grad - tc.grad.item()),
        abs(a.grad - num_a), abs(b.grad - num_b), abs(c.grad - num_c)
    ]
    max_diff = max(diffs)
    print(f"Max Absolute Difference: {max_diff:.8e}")
    assert max_diff < 1e-6, "Verification failed: difference exceeds 1e-6."
    print("Verification PASSED (< 1e-6).\n")

# --- Task 5: Train tiny model on make_moons (2->8->1, sigmoid, BCE) ---
class TinyCustomMLP:
    def __init__(self):
        self.w1 = [[Value(np.random.randn() * 0.1) for _ in range(2)] for _ in range(8)]
        self.b1 = [Value(0.0) for _ in range(8)]
        self.w2 = [Value(np.random.randn() * 0.1) for _ in range(8)]
        self.b2 = Value(0.0)

    def parameters(self):
        return [p for row in self.w1 for p in row] + self.b1 + self.w2 + [self.b2]

    def forward(self, x1, x2):
        x1_v, x2_v = Value(x1), Value(x2)
        hidden = []
        for i in range(8):
            act = x1_v * self.w1[i][0] + x2_v * self.w1[i][1] + self.b1[i]
            hidden.append(act.relu())
        out = self.b2
        for i in range(8):
            out = out + hidden[i] * self.w2[i]
        return out.sigmoid()

def train_custom(X, y, epochs=5):
    model = TinyCustomMLP()
    lr = 0.1
    for _ in range(epochs):
        for i in range(len(X)):
            pred = model.forward(X[i][0], X[i][1])
            loss = (Value(-y[i]) * pred.log()) + (Value(-(1 - y[i])) * (Value(1.0) + Value(-1.0) * pred).log())
            for p in model.parameters():
                p.grad = 0.0
            loss.backward()
            for p in model.parameters():
                p.data -= lr * p.grad

def train_torch(X_t, y_t, epochs=5):
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 1),
        torch.nn.Sigmoid()
    )
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_t).squeeze(), y_t)
        loss.backward()
        optimizer.step()

def benchmark_moons():
    print("=== Task 5: Moons Training Speed Comparison (Median of 5 runs) ===")
    X, y = make_moons(n_samples=200, noise=0.1, random_state=42) # Smaller subset for custom engine speed
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)

    # Custom Engine Timing
    train_custom(X, y, epochs=1) # Warmup
    custom_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        train_custom(X, y, epochs=2)
        custom_times.append(time.perf_counter() - t0)

    # PyTorch Timing
    train_torch(X_t, y_t, epochs=1) # Warmup
    torch_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        train_torch(X_t, y_t, epochs=2)
        torch_times.append(time.perf_counter() - t0)

    med_custom = float(np.median(custom_times))
    med_torch = float(np.median(torch_times))
    print(f"Custom Engine Median Time:  {med_custom:.4f} s")
    print(f"PyTorch Engine Median Time: {med_torch:.4f} s")
    print(f"PyTorch Speedup Factor:     {med_custom / med_torch:.2f}x\n")

if __name__ == "__main__":
    verify_gradients()
    benchmark_moons()