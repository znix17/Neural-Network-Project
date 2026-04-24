import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim,num_layers, latent_dim, dropout, pad_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size  = embed_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.fc   = nn.Linear(hidden_dim, latent_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        emb       = self.drop(self.embedding(x))   # (B, T, E)
        _, (h, _) = self.lstm(emb)                 # h : (num_layers, B, H)
        z         = self.fc(h[-1])                 # top layer → (B, latent_dim)
        return z


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, latent_dim, dropout, pad_idx):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

        # FIX: same pad_idx fix as Encoder — must not hardcode 0
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size  = embed_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.fc_h0  = nn.Linear(latent_dim, hidden_dim)   # z → initial h
        self.fc_c0  = nn.Linear(latent_dim, hidden_dim)   # z → initial c
        self.fc_out = nn.Linear(hidden_dim, vocab_size)   # hidden → logits
        self.drop   = nn.Dropout(dropout)

    def _init_hidden(self, z):
        h0 = torch.tanh(self.fc_h0(z)).unsqueeze(0).repeat(self.num_layers, 1, 1)
        c0 = torch.tanh(self.fc_c0(z)).unsqueeze(0).repeat(self.num_layers, 1, 1)
        return h0.contiguous(), c0.contiguous()

    def forward(self, z, tgt_in):
        h0, c0 = self._init_hidden(z)
        emb    = self.drop(self.embedding(tgt_in))   # (B, T, E)
        out, _ = self.lstm(emb, (h0, c0))            # (B, T, H)
        return self.fc_out(out)                      # (B, T, vocab_size)

    @torch.no_grad()
    def generate(self, z, start_idx, seq_len, device, temperature=1.0):
        B     = z.size(0)
        h, c  = self._init_hidden(z)
        token = torch.full((B, 1), start_idx, dtype=torch.long, device=device)
        out_tokens = []

        for _ in range(seq_len):
            emb         = self.embedding(token)              # (B, 1, E)
            out, (h, c) = self.lstm(emb, (h, c))            # (B, 1, H)
            logits      = self.fc_out(out.squeeze(1))       # (B, vocab_size)
            probs       = torch.softmax(logits / temperature, dim=-1)
            token       = torch.multinomial(probs, num_samples=1)  # (B, 1)
            out_tokens.append(token)

        return torch.cat(out_tokens, dim=1)   # (B, seq_len)

class LSTMAutoencoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, latent_dim, dropout, pad_idx):
        super().__init__()
        self.encoder = Encoder(vocab_size, embed_dim, hidden_dim,num_layers, latent_dim, dropout, pad_idx)
        self.decoder = Decoder(vocab_size, embed_dim, hidden_dim,num_layers, latent_dim, dropout, pad_idx)

    def forward(self, src, tgt_in):
        z = self.encoder(src)
        return self.decoder(z, tgt_in)

    def encode(self, src):
        return self.encoder(src)

    def generate(self, z, start_idx, seq_len, device, temperature=1.0):
        return self.decoder.generate(z, start_idx, seq_len, device, temperature)