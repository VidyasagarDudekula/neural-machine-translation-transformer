import torch
import torch.nn as nn
import torch.nn.functional as F
from BPE_tokenizer import BPETokenizer
from train import tiktoken_tokenizer, config, build_transformers, device



def load_model(model_path):
    model = build_transformers(config['vocab_size'], config['vocab_size'], config['d_model'], config['seq_len'], config['seq_len'], config['num_heads'], config['N']).to(device)
    check_pt = torch.load(model_path, map_location=device)
    model.load_state_dict(check_pt['model_state_dict'])
    model.eval()
    return model
    

def inference(sequence, model_path, max_len=100):
    # [tokens]
    model = load_model(model_path)
    padding_encoder_count = config['seq_len']-len(sequence)
    decoder_sequence = [config['start_token']]
    
    encoder_input = None
    decoder_input = None
    decoder_mask = None
    encoder_mask = None
    if padding_encoder_count>=0:
        encoder_input = torch.tensor(sequence + [config['pad_token']]*padding_encoder_count).unsqueeze(0).to(device)
        encoder_mask = (encoder_input !=config['pad_token']).unsqueeze(1).unsqueeze(1).bool().to(device)
    else:
        raise ValueError("Something is wrong")
    encoder_output = model.encode(encoder_input, encoder_mask)
    while max_len>0:
        padding_decoder_count = config['seq_len']-len(decoder_sequence)
        if padding_decoder_count>=0:
            decoder_input = torch.tensor(decoder_sequence + [config['pad_token']]*padding_decoder_count).unsqueeze(0).to(device)
            decoder_mask = (decoder_input !=config['pad_token']).unsqueeze(1).unsqueeze(1).bool().to(device)
        max_len -= 1
        decoder_output = model.decode(decoder_input, encoder_output, encoder_mask, decoder_mask)
        proj_output = model.projection(decoder_output)
        probs = F.softmax(proj_output[0, len(decoder_sequence)-1, :], dim=-1)
        index = probs.argmax()
        if index in [config['stop_token'], config['pad_token']]:
            break
        decoder_sequence.append(index.item())
    return decoder_sequence

model_path = '/scratch/vdudekul/checkpoints/translation_model_bpe/checkpoint_5792.pth'
tokenizer_obj = BPETokenizer(None, seq_len=256)
encoder_input = [config['start_token']] + tokenizer_obj.encode("Hi") + [config['stop_token']]
decoder_input = inference(encoder_input, model_path, max_len=15)
print(decoder_input)
print(tokenizer_obj.decode(decoder_input[1:]))