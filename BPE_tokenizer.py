from tokenizers import Tokenizer
import torch
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
import os
from datasets import load_dataset
from tokenizers.processors import TemplateProcessing
from torch.utils.data import Dataset


class BPETokenizer(Dataset):
    def __init__(self, ds, seq_len):
        super().__init__()
        self.ds = ds
        self.seq_len = seq_len
        self.stop_word = '[SEP]'
        self.pad_word = '[PAD]'
        self.unk_word = '[UNK]'
        self.start_word = '[CLS]'
        self.tokenizer = Tokenizer(BPE(unk_token=self.unk_word))
        self.trainer = BpeTrainer(special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"])
        self.tokenizer.pre_tokenizer = ByteLevel()
        self.tokenizer.decoder = ByteLevelDecoder()
        self.files = ['total_data_text.txt']
        self.tokenizer_file = 'data/bpe_tokenizer.json'
        if os.path.exists(self.tokenizer_file):
            self.tokenizer = Tokenizer.from_file(self.tokenizer_file)
        else:
            with open(self.files[0], 'w') as file:
                for data in self.ds:
                    eng = data['translation']['en']
                    de = data['translation']['de']
                    file.write(f"{eng}\n")
                    file.write(f"{de}\n\n")
            self.tokenizer.train(self.files, self.trainer)
            self.tokenizer.save("data/bpe_tokenizer.json")
            self.tokenizer = Tokenizer.from_file(self.tokenizer_file)
        
        self.vocab_size = self.tokenizer.get_vocab_size(with_added_tokens=True)
        self.start_token = self.tokenizer.token_to_id(self.start_word)
        self.stop_token = self.tokenizer.token_to_id(self.stop_word)
        self.pad_token = self.tokenizer.token_to_id(self.pad_word)
        self.unk_token = self.tokenizer.token_to_id(self.unk_word)
    
    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        src_target_pair = self.ds[index]
        src_text = src_target_pair['translation']['en']
        tgt_text = src_target_pair['translation']['de']

        enc_input_tokens = self.tokenizer.encode(src_text).ids
        dec_input_tokens = self.tokenizer.encode(tgt_text).ids

        if len(enc_input_tokens) > self.seq_len - 2:
            enc_input_tokens = enc_input_tokens[:self.seq_len - 2]
        if len(dec_input_tokens) > self.seq_len - 2:
            dec_input_tokens = dec_input_tokens[:self.seq_len - 2]


        encoder_input = torch.tensor([self.start_token] + enc_input_tokens + [self.stop_token], dtype=torch.int64)
        decoder_input = torch.tensor([self.start_token] + dec_input_tokens, dtype=torch.int64)
        
        label = torch.tensor(dec_input_tokens + [self.stop_token], dtype=torch.int64)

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
    
    def encode(self, text):
        return self.tokenizer.encode(text).ids
    
    def decode(self, ids):
        return self.tokenizer.decode(ids)

    

if __name__ == '__main__':
    total_data_set = load_dataset('opus_books', 'de-en', split="train")
    obj = BPETokenizer(total_data_set, seq_len=256)
    import pdb; pdb.set_trace()
    
        
        