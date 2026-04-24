import math
import torch
import torch.nn as nn


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:

    return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device),diagonal=1)

class MusicTransformer(nn.Module):

    def __init__(self, vocab_size: int, embed_dim: int, num_heads: int,
                 num_layers: int, ffn_dim: int, max_seq_len: int,
                 dropout: float, pad_idx: int):
        super().__init__()
        self.embed_dim   = embed_dim
        self.max_seq_len = max_seq_len
        self.pad_idx     = pad_idx
        self.tok_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)

        self.drop = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = embed_dim,
            nhead           = num_heads,
            dim_feedforward = ffn_dim,
            dropout         = dropout,
            batch_first     = True,   
            norm_first      = True,   
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(embed_dim, vocab_size)
        self.fc_out.weight = self.tok_emb.weight

        self._init_weights()
    def generate_with_grads(self, prompt, max_len):

        self.train() 
        curr = prompt
        log_probs = []
        for _ in range(max_len):
            logits = self.forward(curr)[:, -1, :]
            probs = torch.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            
            next_token = dist.sample()
            log_probs.append(dist.log_prob(next_token))
            
            curr = torch.cat([curr, next_token.unsqueeze(0)], dim=1)
            if next_token.item() == self.pad_idx: break
        return curr, torch.stack(log_probs)

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        B, T = src.shape
        assert T <= self.max_seq_len, \
            f"Sequence length {T} exceeds max_seq_len {self.max_seq_len}"
        positions = torch.arange(T, device=src.device).unsqueeze(0)  # (1, T)

        x = self.drop(
            self.tok_emb(src) * math.sqrt(self.embed_dim)
            + self.pos_emb(positions)
        )  # (B, T, E)

        causal_mask = make_causal_mask(T, src.device)  # (T, T)
        pad_mask = (src == self.pad_idx)  # (B, T)

        x = self.transformer(x, mask=causal_mask, src_key_padding_mask=pad_mask)
        logits = self.fc_out(x)  # (B, T, vocab_size)
        return logits

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int,temperature: float = 1.0, top_k: int = 50,top_p: float = 0.9, end_idx: int = None) -> torch.Tensor:

        self.eval()
        generated = prompt.clone()  # (B, current_len)

        for _ in range(max_new_tokens):
            ctx = generated[:, -self.max_seq_len:]  # (B, T')

            logits = self.forward(ctx)          # (B, T', vocab_size)
            next_logits = logits[:, -1, :]      # (B, vocab_size) — last position

            next_logits = next_logits / max(temperature, 1e-8)

            if top_k > 0:
                k = min(top_k, next_logits.size(-1))
                topk_vals, _ = torch.topk(next_logits, k, dim=-1)
                threshold = topk_vals[:, -1].unsqueeze(-1)   # (B, 1)
                next_logits = next_logits.masked_fill(
                    next_logits < threshold, float("-inf")
                )

            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(next_logits,
                                                        dim=-1, descending=True)
                cumprobs = torch.cumsum(
                    torch.softmax(sorted_logits, dim=-1), dim=-1
                )
                remove = cumprobs - torch.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[remove] = float("-inf")               
                next_logits = torch.zeros_like(next_logits).scatter(
                    1, sorted_idx, sorted_logits
                )

            probs      = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)   # (B, 1)
            generated  = torch.cat([generated, next_token], dim=1)

            if end_idx is not None and (next_token == end_idx).all():
                break

        return generated