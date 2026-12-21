"""Lesson 5.0: training a tiny 2-number model, to see how training works.

The model must discover the hidden rule y = 2*x + 1 from examples alone.
Qwen is trained with exactly the same loop, just with 1.7 billion numbers.
"""
import torch

# ---------- the flashcards: questions (x) and correct answers (y) ----------
x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
y = torch.tensor([3.0, 5.0, 7.0, 9.0, 11.0])

# ---------- the model's weights: start knowing nothing ----------
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

# ---------- the optimizer: the thing that nudges the weights ----------
optimizer = torch.optim.SGD([w, b], lr=0.02)

# ---------- the training loop ----------
for step in range(1, 501):
    prediction = w * x + b                     # 1. model makes its guesses
    loss = ((prediction - y) ** 2).mean()      # 2. how wrong? (one number)

    optimizer.zero_grad()                      # 3a. clear old nudge directions
    loss.backward()                            # 3b. work out which way to nudge w and b
    optimizer.step()                           # 4. nudge them a little

    if step in (1, 2, 3, 10, 50, 100, 200, 500):
        print(f"step {step:3d} | loss {loss.item():8.4f} | w = {w.item():.3f}, b = {b.item():.3f}")

print(f"\nLearned rule: y = {w.item():.2f} * x + {b.item():.2f}")
print(f"Prediction for x = 10: {(w * 10 + b).item():.2f}   (true answer: 21)")