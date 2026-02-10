import torch
import torch.nn as nn
from torch.utils.data import Dataset

class BilingualDataset(Dataset):
    def __init__(self, ds, tokenizer_src, tokenizer_tgt,src_lang,tgt_lang,seq_len):
        self.ds = ds
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.seq_len = seq_len
        self.sos_token = torch.tensor(
            [tokenizer_src.token_to_id('[SOS]')],
            dtype=torch.int64
        )
        self.eos_token = torch.tensor(
            [tokenizer_src.token_to_id('[EOS]')],
            dtype=torch.int64
        )
        self.pad_token = torch.tensor(
            [tokenizer_src.token_to_id('[PAD]')],
            dtype=torch.int64
        )

    def __len__(self):
        return len(self.ds)

    def __getitem__(self,idx):
        src_target_pair = self.ds[idx]
        src_text = src_target_pair['translation'][self.src_lang]
        tgt_text = src_target_pair['translation'][self.tgt_lang]

        enc_input_tokens = self.tokenizer_src.encode(src_text).ids
        dec_input_tokens = self.tokenizer_tgt.encode(tgt_text).ids

        #2 are the EOS adn SOS
        enc_num_padding_tokens = self.seq_len - len(enc_input_tokens)-2
        #we only added SOS in decoder side and label we added the EOS
        dec_num_padding_tokens = self.seq_len - len(dec_input_tokens)-1

        if enc_num_padding_tokens <0 or dec_num_padding_tokens <0:
            raise ValueError('Sentence Too Long')

        #add EOS and SOS to the source text
        encoder_inputs = torch.cat(
            [
                self.sos_token,
                torch.tensor(enc_input_tokens,dtype=torch.int64),
                self.eos_token,
                torch.tensor([self.pad_token.item()]*enc_num_padding_tokens,dtype=torch.int64)
            ]
        )

        #add SOS to the decoder input
        decoder_inputs = torch.cat(
            [
                self.sos_token,
                torch.tensor(dec_input_tokens,dtype=torch.int64),
                torch.tensor([self.pad_token.item()]*dec_num_padding_tokens,dtype=torch.int64)
            ]
        )

        # Add EOS to the label(What we expect in output from decoder)
        label = torch.cat(
            [
                torch.tensor(dec_input_tokens, dtype=torch.int64),
                self.eos_token,
                torch.tensor([self.pad_token.item()] * dec_num_padding_tokens, dtype=torch.int64)
            ]
        )

        assert encoder_inputs.size(0) == self.seq_len
        assert label.size(0) == self.seq_len
        assert decoder_inputs.size(0) == self.seq_len

        return {
            "encoder_inputs": encoder_inputs,
            "decoder_inputs": decoder_inputs,
            #mask for the encoder as we don't want this padding token to take part in self attention
            "encoder_mask" : (encoder_inputs != self.pad_token).unsqueeze(0).unsqueeze(0).int(),#(1,1,Seq_len)
            #(1,seq_len) & (1,seq_len,seq_len)
            "decoder_mask" : (decoder_inputs != self.pad_token).unsqueeze(0).int() & causal_mask(decoder_inputs.size(0)),
            "label" : label,
            "src_text" : src_text,
            "tgt_text" : tgt_text
        }

def causal_mask(size):
    mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
    return mask == 0