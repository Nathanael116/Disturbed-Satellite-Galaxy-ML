import torch
import torch.optim as optim

def train(model, train_loader, val_loader, device, epochs=1000):
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=5e-4)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20, min_lr=1e-7
    )

    best_val_loss = float("inf")

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        train_loss = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()
            pred = model(X).squeeze(-1)

            loss = torch.mean(torch.abs(pred - y.squeeze(-1)))
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * X.size(0)

        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)

        # ---- validation ----
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                pred = model(X).squeeze(-1)

                loss = torch.mean(torch.abs(pred - y.squeeze(-1)))
                val_loss += loss.item() * X.size(0)

        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "outputs/best_model.pth")

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1} | Train {train_loss:.4f} | Val {val_loss:.4f}")

    return train_losses, val_losses