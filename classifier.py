import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
from embeddinglayer import GPTModel,generate_text_simple
import tiktoken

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

tokenizer = tiktoken.get_encoding("gpt2")
print(tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"}))
df = pd.read_csv("C:\\Users\\menon\\Downloads\\sms+spam+collection\\SMSSpamCollection", sep="\t", header=None, names=["Label", "Text"])
print(df)
def create_balanced_dataset(df):
    spam=df[df['Label']=='spam']
    spam_len=df[df['Label']=='spam'].shape[0]
    ham=df[df['Label']=='ham'].sample(spam_len,random_state=123)
    final=pd.concat((spam,ham))
    return final

balanced_df = create_balanced_dataset(df)
balanced_df["Label"] = balanced_df["Label"].map(
    {"ham": 0, "spam": 1}
)
print(balanced_df["Label"].value_counts())

def random_split(df, train_frac, validation_frac):
    # Shuffle the entire DataFrame
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)

    # Calculate split indices
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)

    # Split the DataFrame
    train_df = df[:train_end]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]

    return train_df, validation_df, test_df

train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)
# Test size is implied to be 0.2 as the remainder
'''
train_df.to_csv("train.csv", index=None)
validation_df.to_csv("validation.csv", index=None)
test_df.to_csv("test.csv", index=None)
'''
# Test size is implied to be 0.2 as the remainder

class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data=pd.read_csv(csv_file)
        self.encode=[tokenizer.encode(text) for text in self.data['Text']]
        if max_length==None:
            self.max_length=self._longest_encoded_length()
        else:
            self.max_length=max_length
        self.idx=[i[:self.max_length] for i in self.encode]
        self.idx=[i+[pad_token_id]*(self.max_length-len(i)) for i in self.idx]
        
        
        
    
    
    def _longest_encoded_length(self):
        max_l=0
        for i in self.encode:
            if len(i)>max_l:
                max_l=len(i)
        return max_l
    
    
    
    def __getitem__(self, index):
        encoded=self.idx[index]
        label=self.data.iloc[index,0]
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )
    
    def __len__(self):
        return len(self.data)
        
        
train_dataset = SpamDataset(
    csv_file="train.csv",
    max_length=None,
    tokenizer=tokenizer
)


val_dataset = SpamDataset(
    csv_file="validation.csv",
    max_length=train_dataset.max_length,
    tokenizer=tokenizer
)
test_dataset = SpamDataset(
    csv_file="test.csv",
    max_length=train_dataset.max_length,
    tokenizer=tokenizer
)
print("Train loader:")


num_workers = 0
batch_size = 8

torch.manual_seed(123)

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    drop_last=True,
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=batch_size,
    num_workers=num_workers,
    drop_last=False,
)

test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=batch_size,
    num_workers=num_workers,
    drop_last=False,
)
for input_batch, target_batch in train_loader:
    pass

print("Input batch dimensions:", input_batch.shape)
print("Label batch dimensions", target_batch.shape)

print(f"{len(train_loader)} training batches")
print(f"{len(val_loader)} validation batches")
print(f"{len(test_loader)} test batches")
model=GPTModel(GPT_CONFIG_124M)
print(model)


for param in model.parameters():
    param.requires_grad = False
torch.manual_seed(123)

num_classes = 2
model.output= torch.nn.Linear(in_features=GPT_CONFIG_124M["emb_dim"], out_features=num_classes)


for param in model.transformer_blocks[-1].parameters():
    param.requires_grad = True

for param in model.finalnorm.parameters():
    param.requires_grad = True
    
inputs = tokenizer.encode("Do you have time")
inputs = torch.tensor(inputs).unsqueeze(0)
print("Inputs:", inputs)
print("Inputs dimensions:", inputs.shape) # shape: (batch_size, num_tokens)
with torch.no_grad():
    outputs = model(inputs)

print("Outputs:\n", outputs)
print("Outputs dimensions:", outputs.shape) # shape: (batch_size, num_tokens, num_classes)

def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    model.eval()
    if num_batches==None:
        num_batches=len(data_loader)
    else:
        num_batches=min(len(data_loader),num_batches)
    num_examples=0
    correct_predictions=0
    for i,(input_data,target_data) in enumerate(data_loader):
        if i<num_batches:
            input_data, target_data= input_data.to(device), target_data.to(device)

            with torch.no_grad():
                output=model(input_data)
            logits=output[:,-1,:]
            
            predicted_labels = torch.argmax(logits, dim=-1)
            num_examples+=predicted_labels.shape[0]
            
            correct_predictions += (predicted_labels == target_data).sum().item()
        else:
            break
    return correct_predictions / num_examples

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    # Use PyTorch 2.9 or newer for stable mps results
    major, minor = map(int, torch.__version__.split(".")[:2])
    if (major, minor) >= (2, 9):
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
else:
    device = torch.device("cpu")

print("Device:", device)

model.to(device) # no assignment model = model.to(device) necessary for nn.Module classes

torch.manual_seed(123) # For reproducibility due to the shuffling in the training data loader

train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=10)
val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=10)
test_accuracy = calc_accuracy_loader(test_loader, model, device, num_batches=10)

print(f"Training accuracy: {train_accuracy*100:.2f}%")
print(f"Validation accuracy: {val_accuracy*100:.2f}%")
print(f"Test accuracy: {test_accuracy*100:.2f}%")
            
            
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)[:, -1, :]  # Logits of last output token
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    return loss

def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        # Reduce the number of batches to match the total number of batches in the data loader
        # if num_batches exceeds the number of batches in the data loader
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches
        
        
        
        
        
        
        
        