import torch

from torch.utils.data import Dataset

class BilingualDataset(Dataset):
    def __init__(self, ds, tokenizer, seq_len):
        super().__init__()
        self.ds = ds
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.vocab_size = tokenizer.n_vocab
        self.start_token = self.vocab_size
        self.end_token = self.vocab_size + 1
        self.pad_token = self.vocab_size + 2

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        src_target_pair = self.ds[index]
        src_text = src_target_pair['translation']['en']
        tgt_text = src_target_pair['translation']['de']

        enc_input_tokens = self.tokenizer.encode(src_text)
        dec_input_tokens = self.tokenizer.encode(tgt_text)

        if len(enc_input_tokens) > self.seq_len - 2:
            enc_input_tokens = enc_input_tokens[:self.seq_len - 2]
        if len(dec_input_tokens) > self.seq_len - 2:
            dec_input_tokens = dec_input_tokens[:self.seq_len - 2]


        encoder_input = torch.tensor([self.start_token] + enc_input_tokens + [self.end_token], dtype=torch.int64)
        decoder_input = torch.tensor([self.start_token] + dec_input_tokens, dtype=torch.int64)
        
        label = torch.tensor(dec_input_tokens + [self.end_token], dtype=torch.int64)

        enc_num_padding_tokens = self.seq_len - len(encoder_input)
        dec_num_padding_tokens = self.seq_len - len(decoder_input)

        if enc_num_padding_tokens < 0 or dec_num_padding_tokens < 0:
            raise ValueError("Sentence is too long")

        enc_padding = torch.tensor([self.pad_token] * enc_num_padding_tokens, dtype=torch.int64)
        dec_padding = torch.tensor([self.pad_token] * dec_num_padding_tokens, dtype=torch.int64)

        encoder_input = torch.cat([encoder_input, enc_padding])
        decoder_input = torch.cat([decoder_input, dec_padding])
        label = torch.cat([label, dec_padding])


        encoder_mask = (encoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).bool()

        decoder_mask = (decoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).bool()
        
        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,
            "encoder_mask": encoder_mask,
            "decoder_mask": decoder_mask,
            "label": label,
            "src_text": src_text,
            "tgt_text": tgt_text
        }


