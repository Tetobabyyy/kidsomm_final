# -*- coding: utf-8 -*-
"""
Created on Sat Mar 14 12:52:06 2026

@author: Theop
"""

def train_model(model, train_loader, val_loader, device, pos_weight):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device)
    )

    train_iter = iter(train_loader)
    val_iter = iter(val_loader)

    for step in range(1, 2001):
        X, y = next(train_iter)
        X = X.to(device)
        y = y.to(device).unsqueeze(-1)

        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            with torch.no_grad():
                Xv, yv = next(val_iter)
                Xv = Xv.to(device)
                yv = yv.to(device).unsqueeze(-1)
                vloss = criterion(model(Xv), yv).item()

            print(f"step {step:4d} | train {loss.item():.4f} | val {vloss:.4f}")
