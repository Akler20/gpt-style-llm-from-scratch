import torch
from torch.utils.data import Dataset,DataLoader
import tiktoken
from embeddinglayer import GPTModel,generate_text_simple
import json
from gpt_download3 import download_and_load_gpt2
import pandas as pd
import numpy as np
with open("train.json", "r") as f:
    data = json.load(f)

def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))

tokenizer=tiktoken.get_encoding('gpt2')

settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")  # CHANGE 1

GPT_CONFIG_124M = {  # CHANGE 2
"vocab_size": 50257,
"context_length": 1024,
"emb_dim": 768,       # was 1024
"n_heads": 12,        # was 16
"n_layers": 12,       # was 24
"drop_rate": 0.1,
"qkv_bias": True
}

def spliter(dataset,split):
    train=int(len(dataset)*split)
    val=int((1-split)*len(dataset))
    trainset=dataset[:train]
    valset=dataset[val:]
    return trainset,valset

train_data,val_data=spliter(data,0.7)


gpt = GPTModel(GPT_CONFIG_124M)  # CHANGE 3
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device=torch.device("cpu")
print(device)
def format_entry(entry):
    instruction_entry=(
    f"Below is an instruction that describes a task. "
    f"Write a response that appropriately completes the request."
    f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_entry=(f"\n\n### Input:\n{entry['input']}") if entry['input'] else "  "
    return instruction_entry+input_entry


    
class InstructionDataset(Dataset):
    def __init__(self,data,tokenizer):
        self.encoded_texts=[]
        self.data=data
        for entry in data:
            response_entry=(f"\n\n### Response:\n{entry['output']}") if entry['output'] else "  "
            inout=format_entry(entry)+response_entry
            inout=tokenizer.encode(inout)
            self.encoded_texts.append(inout)

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self,index):
        return self.encoded_texts[index]

def custom_collate_draft_1(
        batch,
        pad_token_id=50256,
        device=device
        ):
        max_len=max([len(i) for i in batch])
        for i in batch:
            while len(i)<max_len:
                i.append(pad_token_id)
        
        return batch

inputs_1 = [0, 1, 2, 3, 4]
inputs_2 = [5, 6]
inputs_3 = [7, 8, 9]
batch = (
inputs_1,
inputs_2,
inputs_3
)
print(custom_collate_draft_1(batch))
    
def custom_collate_fn(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=None,
    device=device
):  
    input_batch=batch.copy()
    if allowed_max_length==None:
        allowed_max_length=max([len(i) for i in batch])
    else:
        allowed_min_length=max([len(i) for i in batch])
        allowed_max_length=max(allowed_min_length,allowed_max_length)
    target_batch=[]
    for i in input_batch:
        target=[]
        for k in range(len(i)-1):
            target.append(i[k+1])
        while len(i)<allowed_max_length:
                i.append(pad_token_id)
        target.append(pad_token_id)
        while len(target)<allowed_max_length:
            target.append(ignore_index)
        target_batch.append(target)
    target_batch=torch.tensor(target_batch)
    input_batch=torch.tensor(input_batch)
    return input_batch,target_batch
    
            
def customized_collate_fn(batch):
    return custom_collate_fn(
        batch,
        device=device,
        allowed_max_length=1024
    )     
     
num_workers = 0
batch_size = 2  # CHANGE 4
torch.manual_seed(123)

train_dataset = InstructionDataset(train_data, tokenizer)
val_dataset = InstructionDataset(val_data, tokenizer)
train_loader = DataLoader(
train_dataset,
batch_size=batch_size,
collate_fn=customized_collate_fn,
shuffle=True,
drop_last=True,
num_workers=num_workers
)

val_loader = DataLoader(
val_dataset,
batch_size=batch_size,
collate_fn=customized_collate_fn,
shuffle=True,
drop_last=True,
num_workers=num_workers
)

cnt=1
for i,t in train_loader:
    if cnt==1:
        print(i)
        print()
        print(t)
    cnt+=1


    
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

    gpt.transformer_blocks[b].att.out_proj.weight = assign(
        gpt.transformer_blocks[b].att.out_proj.weight,
        params["blocks"][b]["attn"]["c_proj"]["w"].T
    )

    gpt.transformer_blocks[b].att.out_proj.bias = assign(
        gpt.transformer_blocks[b].att.out_proj.bias,
        params["blocks"][b]["attn"]["c_proj"]["b"]
    )

    gpt.transformer_blocks[b].feedforward.layers[0].weight = assign(
        gpt.transformer_blocks[b].feedforward.layers[0].weight,
        params["blocks"][b]["mlp"]["c_fc"]["w"].T
    )

    gpt.transformer_blocks[b].feedforward.layers[0].bias = assign(
        gpt.transformer_blocks[b].feedforward.layers[0].bias,
        params["blocks"][b]["mlp"]["c_fc"]["b"]
    )

    gpt.transformer_blocks[b].feedforward.layers[2].weight = assign(
        gpt.transformer_blocks[b].feedforward.layers[2].weight,
        params["blocks"][b]["mlp"]["c_proj"]["w"].T
    )

    gpt.transformer_blocks[b].feedforward.layers[2].bias = assign(
        gpt.transformer_blocks[b].feedforward.layers[2].bias,
        params["blocks"][b]["mlp"]["c_proj"]["b"]
    )

    gpt.transformer_blocks[b].layer_norm1.ones = assign(
        gpt.transformer_blocks[b].layer_norm1.ones,
        params["blocks"][b]["ln_1"]["g"]
    )

    gpt.transformer_blocks[b].layer_norm1.zeros = assign(
        gpt.transformer_blocks[b].layer_norm1.zeros,
        params["blocks"][b]["ln_1"]["b"]
    )

    gpt.transformer_blocks[b].layer_norm2.ones = assign(
        gpt.transformer_blocks[b].layer_norm2.ones,
        params["blocks"][b]["ln_2"]["g"]
    )

    gpt.transformer_blocks[b].layer_norm2.zeros = assign(
        gpt.transformer_blocks[b].layer_norm2.zeros,
        params["blocks"][b]["ln_2"]["b"]
    )

gpt.finalnorm.ones = assign(
    gpt.finalnorm.ones,
    params["g"]
)

gpt.finalnorm.zeros = assign(
    gpt.finalnorm.zeros,
    params["b"]
)

gpt.output.weight = assign(
    gpt.output.weight,
    params["wte"]
)

gpt.to(device)

inputs = tokenizer.encode("convert 50 kilometers to meters")
inputs = torch.tensor(inputs).unsqueeze(0).to(device)

with torch.no_grad():
    logits = gpt(inputs)

predicted_ids = torch.argmax(logits, dim=-1)
print(tokenizer.decode(predicted_ids[0].tolist()))        
        
def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                        eval_freq, eval_iter):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_iter = 0, -1

    for _ in range(num_epochs):
        model.train()
        for input_b, target_b in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_b, target_b, device, model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tokens_seen += input_b.numel()
            global_iter += 1

            if global_iter % eval_freq == 0:
                train_loss, val_loss = evaluate(model, eval_iter, device, train_loader, val_loader)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print('train loss is ', train_loss, 'val loss is ', val_loss)
                print('track_tokens_seen :', track_tokens_seen)

    return train_losses, val_losses, track_tokens_seen

def calc_loss_batch(input_data, target_data, device, model):
    input_data, target_data = input_data.to(device), target_data.to(device)
    logits = model(input_data)
    loss = torch.nn.CrossEntropyLoss()(
        logits.flatten(0, 1),
        target_data.flatten()
    )
    return loss

def evaluate(model, eval_iter, device, train_loader, val_loader):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, eval_iter)
    model.train()
    return train_loss, val_loss

def calc_loss_loader(loader, model, device, num_batches):
    total_loss = 0
    num_batches = min(num_batches, len(loader))
    for i, (input_b, target_b) in enumerate(loader):
        if i >= num_batches:
            break
        loss = calc_loss_batch(input_b, target_b, device, model)
        total_loss += loss.item()
    return total_loss / num_batches

def generate(model, idx, max_new_tokens, context_size, temperature=1.0, top_k=50):
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        top_k_vals, _ = torch.topk(logits, top_k)
        logits = torch.where(logits < top_k_vals[:, -1], torch.tensor(float('-inf')).to(device), logits)
        probs = torch.softmax(logits / temperature, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        if idx_next.item() == 50256:
            break
        idx = torch.cat([idx, idx_next], dim=1)
    return idx

def extract_response(generated_text):
    if "### Response:" in generated_text:
        return generated_text.split("### Response:")[-1].strip()
    return generated_text

def chat(model, tokenizer, device=device, max_new_tokens=256):
    model.eval()
    print("Chatbot ready. Type 'quit' to exit.\n")
    
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "quit":
            break

        prompt = (
            f"Below is an instruction that describes a task. "
            f"Write a response that appropriately completes the request."
            f"\n\n### Instruction:\n{user_input}"
            f"\n\n### Response:\n"
        )

        input_ids = tokenizer.encode(prompt)
        input_tensor = torch.tensor([input_ids]).to(device)

        output_ids = generate(
            model, input_tensor,
            max_new_tokens=max_new_tokens,
            context_size=1024,
            temperature=0.7,
            top_k=50
        )

        output_text = tokenizer.decode(output_ids[0].tolist())
        response = extract_response(output_text)
        print(f"\nBot: {response}\n")       
        
optimizer = torch.optim.AdamW(gpt.parameters(), lr=5e-5, weight_decay=0.1)
num_epochs = 3
train_losses, val_losses, tokens_seen = train_model_simple(
    gpt, train_loader, val_loader, optimizer, device,
    num_epochs=num_epochs, eval_freq=5, eval_iter=5,
)
torch.save(gpt.state_dict(), "gpt2_instruction_finetuned.pth")
print("Model saved!")
        
chat(gpt, tokenizer)
