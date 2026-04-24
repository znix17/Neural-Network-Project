import torch
import torch.nn as nn
from models.autoencoder import Decoder 
class VAEEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, latent_dim, dropout, pad_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        emb = self.drop(self.embedding(x))
        _, (h, _) = self.lstm(emb)
        last_hidden = h[-1] # Final layer hidden state
        
        mu = self.fc_mu(last_hidden)
        logvar = self.fc_logvar(last_hidden)
        return mu, logvar

class LSTMVAE(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, latent_dim, dropout, pad_idx):
        super().__init__()
        self.encoder = VAEEncoder(vocab_size, embed_dim, hidden_dim, num_layers, latent_dim, dropout, pad_idx)
        self.decoder = Decoder(vocab_size, embed_dim, hidden_dim, num_layers, latent_dim, dropout, pad_idx)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, src, tgt_in):
        mu, logvar = self.encoder(src)
        z = self.reparameterize(mu, logvar)
        logits = self.decoder(z, tgt_in)
        return logits, mu, logvar

    @torch.no_grad()
    def generate(self, z, start_idx, seq_len, device, temperature=1.0):
        return self.decoder.generate(z, start_idx, seq_len, device, temperature)