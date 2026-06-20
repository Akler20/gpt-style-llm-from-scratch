import numpy as np
from embeddinglayer import GPTModel,generate_text_simple
import tiktoken
import torch
from gpt_download3 import download_and_load_gpt2


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = tiktoken.get_encoding("gpt2")
settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")

def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))

GPT_CONFIG_124M = {
"vocab_size": 50257,
"context_length": 1024,
"emb_dim": 768,
"n_heads": 12,
"n_layers": 12,
"drop_rate": 0.1,
"qkv_bias": True
# Vocabulary size
# Context length
# Embedding dimension
# Number of attention heads
# Number of layers
# Dropout rate
#Query-Key-Value bias
}
torch.manual_seed(123)
gpt = GPTModel(GPT_CONFIG_124M)


    
    
# Embeddings
gpt.pos_layer.weight = assign(
    gpt.pos_layer.weight,
    params["wpe"]
)

gpt.token_layer.weight = assign(
    gpt.token_layer.weight,
    params["wte"]
)

# Transformer blocks
for b in range(len(params["blocks"])):

    # =========================
    # Attention Q K V weights
    # =========================

    q_w, k_w, v_w = np.split(
        params["blocks"][b]["attn"]["c_attn"]["w"],
        3,
        axis=-1
    )

    gpt.transformer_blocks[b].att.w_q.weight = assign(
        gpt.transformer_blocks[b].att.w_q.weight,
        q_w.T
    )

    gpt.transformer_blocks[b].att.w_k.weight = assign(
        gpt.transformer_blocks[b].att.w_k.weight,
        k_w.T
    )

    gpt.transformer_blocks[b].att.w_v.weight = assign(
        gpt.transformer_blocks[b].att.w_v.weight,
        v_w.T
    )

    # =========================
    # Attention Q K V biases
    # =========================

    q_b, k_b, v_b = np.split(
        params["blocks"][b]["attn"]["c_attn"]["b"],
        3,
        axis=-1
    )

    if gpt.transformer_blocks[b].att.w_q.bias is not None:

        gpt.transformer_blocks[b].att.w_q.bias = assign(
            gpt.transformer_blocks[b].att.w_q.bias,
            q_b
        )

        gpt.transformer_blocks[b].att.w_k.bias = assign(
            gpt.transformer_blocks[b].att.w_k.bias,
            k_b
        )

        gpt.transformer_blocks[b].att.w_v.bias = assign(
            gpt.transformer_blocks[b].att.w_v.bias,
            v_b
        )

    # =========================
    # Output projection
    # =========================

    gpt.transformer_blocks[b].att.out_proj.weight = assign(
        gpt.transformer_blocks[b].att.out_proj.weight,
        params["blocks"][b]["attn"]["c_proj"]["w"].T
    )

    gpt.transformer_blocks[b].att.out_proj.bias = assign(
        gpt.transformer_blocks[b].att.out_proj.bias,
        params["blocks"][b]["attn"]["c_proj"]["b"]
    )

    # =========================
    # Feed Forward Layer 1
    # =========================

    gpt.transformer_blocks[b].feedforward.layers[0].weight = assign(
        gpt.transformer_blocks[b].feedforward.layers[0].weight,
        params["blocks"][b]["mlp"]["c_fc"]["w"].T
    )

    gpt.transformer_blocks[b].feedforward.layers[0].bias = assign(
        gpt.transformer_blocks[b].feedforward.layers[0].bias,
        params["blocks"][b]["mlp"]["c_fc"]["b"]
    )

    # =========================
    # Feed Forward Layer 2
    # =========================

    gpt.transformer_blocks[b].feedforward.layers[2].weight = assign(
        gpt.transformer_blocks[b].feedforward.layers[2].weight,
        params["blocks"][b]["mlp"]["c_proj"]["w"].T
    )

    gpt.transformer_blocks[b].feedforward.layers[2].bias = assign(
        gpt.transformer_blocks[b].feedforward.layers[2].bias,
        params["blocks"][b]["mlp"]["c_proj"]["b"]
    )

    # =========================
    # LayerNorm 1
    # =========================

    gpt.transformer_blocks[b].layer_norm1.ones = assign(
        gpt.transformer_blocks[b].layer_norm1.ones,
        params["blocks"][b]["ln_1"]["g"]
    )

    gpt.transformer_blocks[b].layer_norm1.zeros = assign(
        gpt.transformer_blocks[b].layer_norm1.zeros,
        params["blocks"][b]["ln_1"]["b"]
    )

    # =========================
    # LayerNorm 2
    # =========================

    gpt.transformer_blocks[b].layer_norm2.ones = assign(
        gpt.transformer_blocks[b].layer_norm2.ones,
        params["blocks"][b]["ln_2"]["g"]
    )

    gpt.transformer_blocks[b].layer_norm2.zeros = assign(
        gpt.transformer_blocks[b].layer_norm2.zeros,
        params["blocks"][b]["ln_2"]["b"]
    )

# =========================
# Final LayerNorm
# =========================

gpt.finalnorm.ones = assign(
    gpt.finalnorm.ones,
    params["g"]
)

gpt.finalnorm.zeros = assign(
    gpt.finalnorm.zeros,
    params["b"]
)

# =========================
# Weight tying
# =========================
start_context = "Every Effort moves you"
encoded = tokenizer.encode(start_context)
print("encoded:", encoded)
encoded_tensor = torch.tensor(encoded).unsqueeze(0) #A
print("encoded_tensor.shape:", encoded_tensor.shape)
gpt.output.weight = assign(
    gpt.output.weight,
    params["wte"]
)

gpt.to(device)

out = generate_text_simple(
model=gpt,
idx=encoded_tensor,
max_new_tokens=25,
content_size=GPT_CONFIG_124M["context_length"],
tk=50,
    temperature=1.5
)
decoded_text = tokenizer.decode(out.squeeze(0).tolist())
print(decoded_text)      

print(out)
print(torch.mean(gpt.token_layer.weight))
print(torch.std(gpt.token_layer.weight))

