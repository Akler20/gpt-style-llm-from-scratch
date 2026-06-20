from torch.utils.data import Dataset, DataLoader
import torch
import tiktoken
import torch.nn as nn
from selfattention import MultiHeadAttention
import os
import urllib.request
import tensorflow as tf
class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids=[]
        self.target_ids=[]
        enc=tokenizer.encode(txt,allowed_special={"<|endoftext|>"})
        
        print(len(enc))
        for i in range(0,len(enc)-max_length,stride):
           
            self.input_ids.append(torch.tensor(enc[i:i+max_length]))
            self.target_ids.append(torch.tensor(enc[i+1:i+max_length+1]))
            
        
        
        
    
    def __len__(self):
        return len(self.input_ids)
        
    def __getitem__(self, idx):
        return self.input_ids[idx],self.target_ids[idx]



def create_dataloader_v1(txt, batch_size=4, max_length=256, 
                         stride=128, shuffle=True, drop_last=True,
                         num_workers=0):
    
    tokenizer=tiktoken.get_encoding('gpt2')
    

    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )

    return dataloader
'''
with open("C:\\Users\\menon\\Downloads\\the-verdict.txt","r") as f:
    raw_text=f.read()


dataloader = create_dataloader_v1(raw_text, batch_size=4, max_length=4, stride=4, shuffle=False)

data_iter = iter(dataloader)
inputs, targets = next(data_iter)
print("Inputs:\n", inputs)
print("\nTargets:\n", targets)
vocab_size = 50257
output_dim = 256
embedding_layer=torch.nn.Embedding(vocab_size,output_dim)
token_embeddings = embedding_layer(inputs)
print(token_embeddings.shape)
max_posns=4
embedding_layer=torch.nn.Embedding(max_posns,output_dim)
pos_embeddings=embedding_layer(torch.arange(max_posns))
print(pos_embeddings.shape)
input_embeddings=token_embeddings+pos_embeddings
'''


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

'''
class DummyGPTModel (nn.Module):
        def __init__(self, cfg):
            super()._init__()
            self.tok_emb =nn. Embedding(cfg["vocab_size"], cfg["emb_dim"])
            self.pos_emb =nn. Embedding(cfg["context_length"], cfg ["emb_dim"])
            self.drop_emb =nn.Dropout(cfg["drop_rate"])
            # Use a placeholder for TransformerBlock
            self.trf_blocks= nn. Sequential(
            *[DummyTransformerBlock(cfg) for in range(cfg["n_layers"])])
            #Use a placeholder for LayerNorm
            self.final_norm =DummyLayerNorm(cfg["emb_dim"])
            self.out_head = nn.Linear(
            )
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        def forward(self, in_idx):
            batch_size, seq_len =in_idx.shape
            tok_embeds = self.tok_emb(in_idx)
            pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
            x = tok_embeds + pos_embeds
            x = self.drop_emb(x)
            x = self.trf_blocks(x)
            x = self.final_norm(x)
            logits=self.out_head(x)
            return logits
class DummyTransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
    # A simple placeholder
    def forward(self, x):
    #This block does nothing and just returns its input.
        return x
  '''      

class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
    #The parameters here are just to mimic the LayerNorm interface
        self.eps=1e-5
        self.ones=nn.Parameter(torch.ones(emb_dim))
        self.zeros=nn.Parameter(torch.zeros(emb_dim))
    def forward(self, x):
    # This layer does nothing and just returns its input.
        self.mean=x.mean(dim=-1,keepdims=True)
        self.var=x.var(dim=-1,keepdims=True,unbiased=False)
        self.norm_x=(x-self.mean)/torch.sqrt(self.eps+self.var)
        
        return self.norm_x*self.ones+self.zeros

class ExampleDeepNeuralNetwork(nn.Module):
    
    def __init__(self,layer_sizes,use_shortcut):
        
        super().__init__()
        self.use_shortcut=use_shortcut
        self.layers=nn.ModuleList([nn.Sequential(nn.Linear(layer_sizes[i],layer_sizes[i+1]),nn.GELU()) for i in range(len(layer_sizes)-1)])
    
    def forward(self,x):
        for layer in self.layers:
            self.output=layer(x)
            
            if self.use_shortcut==True and self.output.shape==x.shape:
                x=x+self.output
               
            else:
                x=self.output
        return x
 
'''   
def print_gradients(model,x):
    output=model(x)
    target=torch.tensor([[0.]])
    loss=nn.MSELoss()
    loss=loss(output,target)
    loss.backward()
    for name, param in model.named_parameters():
        print(name)
        print(param.grad)

layer_sizes = [3, 3, 3, 3, 3, 1]

sample_input = torch.tensor([[1., 0., -1.]])

torch.manual_seed(123)

model_without_shortcut = ExampleDeepNeuralNetwork(
    layer_sizes,
    use_shortcut=False
)

print_gradients(model_without_shortcut, sample_input)
'''
class TransformerBlock(nn.Module):
    
    def __init__(self,cfg):
        super().__init__()
        self.att=MultiHeadAttention(d_in=cfg['emb_dim'],
                                    d_out=cfg['emb_dim'],
                                    context_length=cfg['context_length'],
                                    dropout=cfg['drop_rate'],
                                    num_heads=cfg['n_heads'],
                                    qkv_bias=cfg['qkv_bias'])
        
        self.feedforward=FeedForward(cfg['emb_dim'])
        self.layer_norm1=LayerNorm(cfg['emb_dim'])
        self.layer_norm2=LayerNorm(cfg['emb_dim'])
        self.dropout1=nn.Dropout(cfg['drop_rate'])
        self.dropout2=nn.Dropout(cfg['drop_rate'])
    def forward(self,x):
        shortcut=x
        x=self.layer_norm1.forward(x)
        x=self.att.forward(x)
        x=self.dropout1(x)
        x+=shortcut
        shortcut=x
        x=self.layer_norm2.forward(x)
        x=self.feedforward.forward(x)
        x=self.dropout2(x)
        x+=shortcut
        return x

class FeedForward(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.GELU(),
            nn.Linear(4 * emb_dim, emb_dim)
        )
    
    def forward(self, x):
        return self.layers(x)
    
class GPTModel(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.token_layer=nn.Embedding(cfg['vocab_size'],cfg['emb_dim'])
        self.pos_layer=nn.Embedding(cfg['context_length'],cfg['emb_dim'])
        self.Dropout1=nn.Dropout(cfg['drop_rate'])
        #self.ffn=ExampleDeepNeuralNetwork(cfg['n_layers'],True)
        self.transformer_blocks=nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg['n_layers'])])
        
        self.finalnorm=LayerNorm(cfg['emb_dim'])
        self.output=nn.Linear(cfg['emb_dim'],cfg['vocab_size'],bias=False)
    
    def forward(self,x):
        batch_size, seq_len = x.shape
        self.token_e=self.token_layer(x)
        
        self.pos_e = self.pos_layer(torch.arange(seq_len, device=x.device))
        self.input_e=self.token_e+self.pos_e
        x=self.input_e
        x=self.Dropout1(x)
        x=self.transformer_blocks(x)
        
        x=self.finalnorm(x)
        x=self.output(x)
        return x

tokenizer = tiktoken.get_encoding("gpt2")
batch = []
'''
txt1 = "Every effort moves you"
txt2 = "Every day holds a"
batch.append(torch.tensor(tokenizer.encode(txt1)))
batch.append(torch.tensor(tokenizer.encode(txt2)))
batch = torch.stack(batch, dim=0)
print(batch)        
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
out = model(batch)
print('shape of input i s',batch.shape)
'''
'''
print("Input batch:\n", batch)
print("\nOutput shape:", out.shape)
print(out)       
print(out.mean())
print(out.std())   
    
total_params = sum(p.numel() for p in model.parameters())
print(f"Total number of parameters: {total_params:,}")
print("Token embedding layer shape:", model.token_layer.weight.shape)
print("Output layer shape:", model.output.weight.shape)
total_params_gpt2 = total_params - sum(p.numel() for p in model.output.parameters())
print(f"Number of trainable parameters considering weight tying: {total_params_gpt2:,}")
total_size_bytes = total_params * 4 #A
total_size_mb = total_size_bytes / (1024 * 1024) #B
print(f"Total size of the model: {total_size_mb:.2f} MB")
'''
def generate_text_simple(max_new_tokens,content_size,model,idx,temperature=0.5,tk=50):
    
    for _ in range(max_new_tokens):
        l=idx[:,-content_size:]
        with torch.no_grad():
            output=model(l)
        
        logits = output[:, -1, :]

        top_logits, _ = torch.topk(logits, tk)

        min_val = top_logits[:, -1]

        logits = torch.where(
            logits < min_val.unsqueeze(-1),
            float("-inf"),
            logits
        )

        logits = logits / temperature

        probs = torch.softmax(logits, dim=-1)

        idx_next = torch.multinomial(
            probs,
            num_samples=1
        )

        idx = torch.cat((idx, idx_next), dim=1)
    return idx
tokenizer= tiktoken.get_encoding("gpt2")
'''
start_context = "Every Effort moves you"
encoded = tokenizer.encode(start_context)
print("encoded:", encoded)
encoded_tensor = torch.tensor(encoded).unsqueeze(0) #A
print("encoded_tensor.shape:", encoded_tensor.shape)
        
model.eval() #A
out = generate_text_simple(
model=model,
idx=encoded_tensor,
max_new_tokens=6,
content_size=GPT_CONFIG_124M["context_length"]
)
print("Output:", out)
print("Output length:", len(out[0]))       
decoded_text = tokenizer.decode(out.squeeze(0).tolist())
print(decoded_text)        
'''
def calc_loss_batch(input_data,target_data,device,model):
    input_data,target_data=input_data.to(device),target_data.to(device)
    logits=model(input_data)
    loss = torch.nn.CrossEntropyLoss()(
    logits.flatten(0, 1),
    target_data.flatten() 
)
    return loss

def calc_loss_loader(data_loader,model,device,num_batches=None):
    loss=0
    if num_batches==0:
        
        return None
    elif num_batches==None:
        num_batches=len(data_loader)
        
    else:
        num_batches=min(num_batches,len(data_loader))
    
    for i,(input_data,target_data) in enumerate(data_loader):
        
        if i==num_batches:
            break
        loss+=calc_loss_batch(input_data,target_data,device,model).item()
    return loss/num_batches

file_path = "the-verdict.txt"
url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"

if not os.path.exists(file_path):
    with urllib.request.urlopen(url) as response:
        text_data = response.read().decode('utf-8')
    with open(file_path, "w", encoding="utf-8") as file:
        file.write(text_data)
else:
    with open(file_path, "r", encoding="utf-8") as file:
        text_data = file.read()
        
total_tokens = len(tokenizer.encode(text_data))       
        
train_ratio = 0.60
split_idx = int(train_ratio * len(text_data))
train_data = text_data[:split_idx]
val_data = text_data[split_idx:]


torch.manual_seed(123)
'''
train_loader = create_dataloader_v1(
    train_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0
)

val_loader = create_dataloader_v1(
    val_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0
)
'''
'''
if total_tokens * (train_ratio) < GPT_CONFIG_124M["context_length"]:
    print("Not enough tokens for the training loader. "
          "Try to lower the `GPT_CONFIG_124M['context_length']` or "
          "increase the `training_ratio`")

if total_tokens * (1-train_ratio) < GPT_CONFIG_124M["context_length"]:
    print("Not enough tokens for the validation loader. "
          "Try to lower the `GPT_CONFIG_124M['context_length']` or "
          "decrease the `training_ratio`")
   '''

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Note:
# Uncommenting the following lines will allow the code to run on Apple Silicon chips, if applicable,
# which is approximately 2x faster than on an Apple CPU (as measured on an M3 MacBook Air).
# However, the resulting loss values may be slightly different.

#if torch.cuda.is_available():
#    device = torch.device("cuda")
#elif torch.backends.mps.is_available():
#    device = torch.device("mps")
#else:
#    device = torch.device("cpu")
#
# print(f"Using {device} device.")




def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                        eval_freq, eval_iter, start_context, tokenizer):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_iter = 0, -1

    for _ in range(num_epochs):
        model.train()
        for input_b, target_b in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_b, target_b, device, model)
            loss.backward()
            optimizer.step()
            tokens_seen += input_b.numel()  # fix 1
            global_iter += 1

            if global_iter % eval_freq == 0:  # fix 2: inside batch loop
                train_loss, val_loss = evaluate(model, eval_iter, device, train_loader, val_loader)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print('train loss is ', train_loss, 'val loss is ', val_loss)
                print('track_tokens_seen :', track_tokens_seen)

        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen


def evaluate(model, eval_iter, device, train_loader, val_loader):
    model.eval()
    with torch.no_grad():  # good practice to add this
        train_loss = calc_loss_loader(train_loader, model, device, eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, eval_iter)
    model.train()
    return train_loss, val_loss


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    return torch.tensor(encoded).unsqueeze(0)


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())


def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_layer.weight.shape[0]  # fix 4
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, content_size=context_size  # fix 3
        )
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))
    model.train()
'''
torch.manual_seed(123)
model = GPTModel (GPT_CONFIG_124M)
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)
num_epochs = 10
train_losses, val_losses, tokens_seen = train_model_simple(
model, train_loader, val_loader, optimizer, device,
num_epochs=num_epochs, eval_freq=5, eval_iter=5,
start_context="Every effort moves you", tokenizer=tokenizer
)
    
print(train_losses, val_losses, tokens_seen)

        
  '''      
        
        
        
        