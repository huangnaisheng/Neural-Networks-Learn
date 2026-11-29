import os
import time
import torch
import torch.nn as nn
from torch.nn import functional as F

# ---------------- 超参数 ----------------
batch_size = 64
block_size = 256
n_embd = 384
n_layers = 6
n_head = 6
dropout = 0.2

max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
eval_iters = 200
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# ----------------------------------------

torch.manual_seed(1337)
if device == 'cuda':
    torch.cuda.manual_seed(1337)
    # 升级 1：开启 TF32 硬件加速
    torch.set_float32_matmul_precision('high')

# 自动定位同目录下的 input.txt，避免工作目录不对报错
base_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.path.join(os.getcwd(), '7')
with open(os.path.join(base_dir, 'input.txt'), 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
raw_vocab_size = len(chars) # 65
# 升级 2：Nice Number 对齐（65 向上补齐到 64 的倍数 -> 128）
vocab_size = ((raw_vocab_size + 63) // 64) * 64

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos.get(i, '') for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i+block_size] for i in ix])
    y = torch.stack([d[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    out = {}
    m.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            # 升级 3：评估时也开启 bfloat16 混合精度
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                _, loss = m(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    m.train()
    return out

# 升级 4：工业级并行的 CausalSelfAttention + FlashAttention（取代手写 Head 循环）
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.n_embd = n_embd
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        # 把多头维度 nh 并入 batch 维，一次性并行计算
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # 调用 FlashAttention
        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y

class FeedFoward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(approximate='tanh'), # 对齐 GPT-2 的平滑激活函数
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = CausalSelfAttention(n_embd, n_head)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        # 权重绑定：省参数，提升 embedding 学习质量
        self.token_embedding_table.weight = self.lm_head.weight

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    # 升级 5：加上 @torch.no_grad() 省显存提速 + 支持流式实时打印
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, stream=False):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                logits, _ = self(idx_cond)
            logits = logits[:, -1, :raw_vocab_size] # 只对真实存在的 65 个字符采样
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if stream:
                print(decode([idx_next[0].item()]), end='', flush=True)
        if stream:
            print()
        self.train()
        return idx

m = GPTLanguageModel().to(device)
print(f"device: {device} | params: {sum(p.numel() for p in m.parameters())/1e6:.2f}M | vocab: {raw_vocab_size} -> {vocab_size}")

optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)

t_start = time.time()
t_last = t_start

for iter in range(max_iters):
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        if device == 'cuda':
            torch.cuda.synchronize()
        now = time.time()
        dt = now - t_last
        t_last = now
        print(f"step {iter:4d} | train loss {losses['train']:.4f}, val loss {losses['val']:.4f} | dt: {dt:.2f}s")

    xb, yb = get_batch('train')
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        logits, loss = m(xb, yb)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    optimizer.step()

print(f"\nTraining complete! Total time: {time.time() - t_start:.1f}s")

# 保存训练好的权重，下次可以直接加载生成
ckpt_path = os.path.join(base_dir, 'ckpt_v3.pt')
torch.save(m.state_dict(), ckpt_path)
print(f"Checkpoint saved to: {ckpt_path}\n" + "="*50)

# 流式生成 500 个字符
context = torch.zeros((1, 1), dtype=torch.long, device=device)
m.generate(context, max_new_tokens=500, stream=True)
