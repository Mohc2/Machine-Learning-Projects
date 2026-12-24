import os
import torch
import torch.nn as nn
from torch.nn import functional as F
from datasets import load_dataset
import tiktoken

# ==========================================
# 1. Configuration et Hyperparamètres
# ==========================================
batch_size = 32  # Nombre de séquences traitées en parallèle
block_size = 64  # Longueur du contexte (tokens)
max_iters = 2000  # Nombre total d'étapes d'entraînement
eval_interval = 250  # Fréquence d'évaluation de la Loss
eval_iters = 50  # Nombre de batches pour estimer la Loss
learning_rate = 3e-4  # Taux d'apprentissage (AdamW)

embed_dim = 128  # Dimension des embeddings
num_heads = 4  # Nombre de têtes d'attention
num_layers = 4  # Nombre de blocs Transformer

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1337)
print(f"Appareil utilisé : {device}")

# ==========================================
# 2. Chargement et Préparation des Données
# ==========================================
print("Chargement du dataset TinyStories...")
dataset = load_dataset("roneneldan/TinyStories", split="train[:10000]")
enc = tiktoken.get_encoding("gpt2")
vocab_size = enc.n_vocab  # 50 257 tokens

full_text = "\n\n".join(dataset["text"])
data = torch.tensor(enc.encode(full_text), dtype=torch.long)

# Séparation Train (90%) / Validation (10%)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]
print(f"Train tokens : {len(train_data):,} | Val tokens : {len(val_data):,}")


def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# ==========================================
# 3. Architecture du Modèle Transformer
# ==========================================
class TransformerModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, block_size):
        super().__init__()
        self.block_size = block_size

        # Token Embedding (sens) + Positional Embedding (position)
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(block_size, embed_dim)

        # Blocs Transformer (Self-Attention + Feed-Forward)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Normalisation finale et projection vers le vocabulaire
        self.ln_f = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)

        x = self.token_embedding(idx) + self.pos_embedding(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(T).to(idx.device)

        out = self.transformer(x, mask=mask, is_causal=True)
        out = self.ln_f(out)
        logits = self.fc(out)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# ==========================================
# 4. Fonction d'Évaluation
# ==========================================
@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# ==========================================
# 5. Boucle d'Entraînement
# ==========================================
model = TransformerModel(vocab_size, embed_dim, num_heads, num_layers, block_size).to(
    device
)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

num_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"Nombre de paramètres du modèle : {num_params:.2f} M\n")

for step in range(max_iters):
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss(model)
        print(
            f"Étape {step:4d} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f}"
        )

    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# ==========================================
# 6. Sauvegarde et Génération de Test
# ==========================================
os.makedirs("models", exist_ok=True)
save_path = "models/transformer.pth"
torch.save(model.state_dict(), save_path)
print(f"\nModèle sauvegardé avec succès dans : {save_path}")

print("\n--- Exemple d'histoire générée ---")
start_text = "One day, a little girl"
context = torch.tensor([enc.encode(start_text)], dtype=torch.long, device=device)
generated_ids = model.generate(context, max_new_tokens=80)[0].tolist()
print(enc.decode(generated_ids))
