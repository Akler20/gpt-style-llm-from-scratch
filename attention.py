import torch
import torch.nn as nn

'''
def context_vec(inputs):
   
    
    attn_scores=torch.empty(inputs.shape[0],inputs.shape[0])
    for i, x_i in enumerate(inputs):
        for j, x_j in enumerate(inputs):
            attn_scores[i, j] = torch.dot(x_i, x_j)
    attn_weights = torch.softmax(attn_scores, dim=-1)
    all_context_vecs = attn_weights @ inputs
    return all_context_vecs
     
print(  context_vec(inputs))     
        '''
'''
class SelfAttention(nn.Module):
    def __init__(self,dinput,doutput,qkv_bias):
        super().__init__()
        self.w_query=nn.Linear(dinput,doutput,bias=qkv_bias)
        self.w_key=nn.Linear(dinput,doutput,bias=qkv_bias)
        self.w_value=nn.Linear(dinput,doutput,bias=qkv_bias)
    def forward(self,x):
        self.query=self.w_query(x)
        self.key=self.w_key(x)
        self.value=self.w_value(x)
        self.attention=self.query@self.key.T
        self.weights=torch.softmax(self.attention/self.key.shape[-1]**0.5,dim=-1)
        self.context_vec=self.weights@self.value
        return self.context_vec

    
torch.manual_seed(789)
sa_v2 = SelfAttention(3, 2,False)
print(sa_v2(inputs))
'''

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        self.d_in=d_in
        self.d_out=d_out
        self.num_heads=num_heads
        self.head_dim=self.d_out//self.num_heads
        self.context_length=context_length
        self.w_q=nn.Linear(d_in,d_out,bias=qkv_bias)
        self.w_k=nn.Linear(d_in,d_out,bias=qkv_bias)
        self.w_v=nn.Linear(d_in,d_out,bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length),
                       diagonal=1)
        )
    def forward(self,x):
        b,num_tokens,d_in=x.shape
        query=self.w_q(x)
        keys=self.w_k(x)
        values=self.w_v(x)
        query=query.view(b,num_tokens,self.num_heads,self.head_dim)
        keys=keys.view(b,num_tokens,self.num_heads,self.head_dim)
        values=values.view(b,num_tokens,self.num_heads,self.head_dim)
        keys = keys.transpose(1, 2)
        query = query.transpose(1, 2)
        values = values.transpose(1, 2)
        attn_Scores=query@keys.transpose(2,3)
       
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        # Use the mask to fill attention scores
        attn_Scores.masked_fill_(mask_bool, -torch.inf)        
        attn_Weights=torch.softmax(attn_Scores/keys.shape[-1]**0.5,dim=-1)
        attn_Weights = self.dropout(attn_Weights)

        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_Weights @ values).transpose(1, 2) 
        
        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec) # optional projection
        
        return context_vec

torch.manual_seed(123)

# Define the tensor with 3 rows and 6 columns
inputs = torch.tensor(
    [[0.43, 0.15, 0.89, 0.55, 0.87, 0.66],  # Row 1
     [0.57, 0.85, 0.64, 0.22, 0.58, 0.33],  # Row 2
     [0.77, 0.25, 0.10, 0.05, 0.80, 0.55]]  # Row 3
)

batch = torch.stack((inputs, inputs), dim=0)
print(batch.shape) 

batch_size, context_length, d_in = batch.shape
d_out = 6
mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads=2)
context_vecs = mha(batch)
print(context_vecs)
print("context_vecs.shape:", context_vecs.shape)

        
        
        
