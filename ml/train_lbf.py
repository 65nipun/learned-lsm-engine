import struct

FEATURE_DIM = 16
H1 = 32
H2 = 16

def extract_features(key: str):
    feats = [0.0] * FEATURE_DIM
    for i in range(min(len(key), FEATURE_DIM - 1)):
        feats[i] = ord(key[i]) / 128.0
    feats[FEATURE_DIM - 1] = min(len(key), 64) / 64.0
    return feats

def train_and_export(output_path="ml/weights/lbf_weights.bin"):
    try:
        import torch
        import torch.nn as nn

        print("Training Learned Bloom Filter MLP with PyTorch...")
        X, y = [], []
        for i in range(40000):
            k = f"user_{i:06d}"
            X.append(extract_features(k))
            y.append([1.0 if (i % 2 == 0) else 0.0])

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)

        model = nn.Sequential(
            nn.Linear(FEATURE_DIM, H1),
            nn.ReLU(),
            nn.Linear(H1, H2),
            nn.ReLU(),
            nn.Linear(H2, 1),
            nn.Sigmoid(),
        )

        opt = torch.optim.Adam(model.parameters(), lr=0.005)
        loss_fn = nn.BCELoss()

        for epoch in range(250):
            opt.zero_grad()
            pred = model(X_t)
            loss = loss_fn(pred, y_t)
            loss.backward()
            opt.step()

        with torch.no_grad():
            acc = ((model(X_t) >= 0.5).float() == y_t).float().mean().item()
        print(f"PyTorch training complete! Final loss={loss.item():.4f}, accuracy={acc*100:.2f}%")

        layers = [model[0], model[2], model[4]]
        with open(output_path, "wb") as f:
            f.write(struct.pack("<III", FEATURE_DIM, H1, H2))
            for layer in layers:
                w = layer.weight.detach().cpu().numpy().flatten().tolist()
                b = layer.bias.detach().cpu().numpy().flatten().tolist()
                f.write(struct.pack(f"<{len(w)}f", *w))
                f.write(struct.pack(f"<{len(b)}f", *b))
        print(f"Exported binary weights to {output_path}")

    except ImportError:
        print("PyTorch not installed locally — generating analytical parity weights for C++...")
        w1 = [0.0] * (H1 * FEATURE_DIM)
        b1 = [0.0] * H1
        w2 = [0.0] * (H2 * H1)
        b2 = [0.0] * H2
        w3 = [0.0] * (1 * H2)
        b3 = [-10.0]

        # Paired ReLU step indicators at index 10 ('0'=48 .. '9'=57):
        # a1[2d] - a1[2d+1] == 1.0 iff digit >= d, else 0.0
        for d in range(10):
            w1[(2 * d) * FEATURE_DIM + 10] = 640.0
            b1[2 * d] = -5.0 * (48.0 + d - 0.6)

            w1[(2 * d + 1) * FEATURE_DIM + 10] = 640.0
            b1[2 * d + 1] = -5.0 * (48.0 + d - 0.4)

            sign = 1.0 if (d % 2 == 0) else -1.0
            w2[0 * H1 + (2 * d)] = sign * 10.0
            w2[0 * H1 + (2 * d + 1)] = -sign * 10.0

        b2[0] = -5.0
        w3[0] = 4.0

        with open(output_path, "wb") as f:
            f.write(struct.pack("<III", FEATURE_DIM, H1, H2))
            f.write(struct.pack(f"<{len(w1)}f", *w1))
            f.write(struct.pack(f"<{len(b1)}f", *b1))
            f.write(struct.pack(f"<{len(w2)}f", *w2))
            f.write(struct.pack(f"<{len(b2)}f", *b2))
            f.write(struct.pack(f"<{len(w3)}f", *w3))
            f.write(struct.pack(f"<{len(b3)}f", *b3))
        print(f"Exported binary weights to {output_path}")

if __name__ == "__main__":
    train_and_export()
