import torch.nn as nn
import torch
import torch.nn.functional as F
import torch.optim as optim
# from tokenizer import BilingualDataset
from BPE_tokenizer import BPETokenizer
from transformers_block import build_transformers
from datasets import load_dataset
from torch.utils.data import TensorDataset, DataLoader, random_split
import random
import matplotlib.pyplot as plt

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


config = {
    'seq_len': 256,
    'd_model': 512,
    'lr': 1e-4,
    'N': 6,
    'batch_size': 32,
    'vocab_size': 0,
    "num_heads": 4,
    "num_epochs": 20,
    "model_folder": "/scratch/vdudekul/checkpoints/translation_model_bpe",
    "model_filename": "translate_model",
}

total_data_set = load_dataset('opus_books', 'de-en', split="train")



full_dataset = BPETokenizer(total_data_set, config['seq_len'])
config['pad_token'] = full_dataset.pad_token
config['start_token'] = full_dataset.start_token
config['stop_token'] = full_dataset.stop_token
config['vocab_size'] = full_dataset.vocab_size

train_size = int(0.9 * len(full_dataset))
val_size = len(full_dataset) - train_size


train_ds, val_ds = random_split(full_dataset, [train_size, val_size])


train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
val_dataloader = DataLoader(val_ds, batch_size=config['batch_size'], shuffle=True)


batch = next(iter(train_dataloader))
print(f"Encoder Input: {batch['encoder_input'].shape}") 

print(f"Encoder Mask: {batch['encoder_mask'].shape}")



def eval_model(model):
    with torch.no_grad():
        model.eval()
        criterion = nn.CrossEntropyLoss(ignore_index=config['pad_token'])
        lossi = 0.0
        count = 0
        for batch in val_dataloader:
            encoder_input = batch['encoder_input'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)
            label = batch['label'].to(device)
            encoder_outout = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(decoder_input, encoder_outout, encoder_mask, decoder_mask)
            proj_output = model.projection(decoder_output)
            loss = criterion(proj_output.view(-1, config['vocab_size']), label.view(-1))
            count +=1
            lossi += loss.item()
        model.train()
        return lossi/count



def train_model(config):
    step = 0
    stepi = []
    lossi = []
    evali = []
    model = build_transformers(config['vocab_size'], config['vocab_size'], config['d_model'], config['seq_len'], config['seq_len'], config['num_heads'], config['N'])
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config['lr'])
    criterion = nn.CrossEntropyLoss(ignore_index=config['pad_token'])
    for epoch in range(config['num_epochs']):
        print(f"Epoch:- {epoch}")
        for batch in train_dataloader:
            step +=1
            encoder_input = batch['encoder_input'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)
            label = batch['label'].to(device)
            optimizer.zero_grad()
            encoder_outout = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(decoder_input, encoder_outout, encoder_mask, decoder_mask)
            proj_output = model.projection(decoder_output)
            loss = criterion(proj_output.view(-1, config['vocab_size']), label.view(-1))
            if step%200 == 0:
                stepi.append(step)
                lossi.append(loss.item())
                eval_loss = eval_model(model)
                evali.append(eval_loss)
                print(f"step:- {step}, epoch:- {epoch}, train loss:- {loss.item()}, eval loss:- {eval_loss}")
            loss.backward()
            optimizer.step()
        file_name = f"{config['model_folder']}/checkpoint_{step}.pth"
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "global_step": step}, file_name)
    
    plt.figure(figsize=(10, 6))
    plt.plot(stepi, lossi, label='Training Loss', color='blue')
    plt.plot(stepi, evali, label='Validation Loss', color='orange')
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.title('Training vs Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_loss_plot.png')
    print("Plot saved as training_loss_plot.png")


if __name__ == '__main__':
    train_model(config)
    
    