import torch
import torch.nn as nn
from torch.utils.data import random_split,Dataset,DataLoader
from torch.utils.tensorboard import SummaryWriter
from dataset import BilingualDataset,causal_mask
from model import build_transformer
from config import get_weights_file_path,get_config
from tqdm import tqdm
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from pathlib import  Path
from tokenizers.pre_tokenizers import Whitespace
import warnings


def get_all_sentences(ds,lang):
    for item in ds:
        yield item['translation'][lang]

def get_or_build_tokenizer(config,ds,lang):
    #config['tokenizer_file'] = # '../tokenizers/tokenizer_{0}.json'
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(WordLevel(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=["[UNK]","[PAD]","[SOS]","[EOS]"],min_frequency=2)
        tokenizer.train_from_iterator(get_all_sentences(ds,lang),trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer

def get_dataset(config):
    ds_raw = load_dataset('opus_books',f'{config["lang_src"]}-{config["lang_tgt"]}',split='train')
    #build tokenizers
    tokenizer_src = get_or_build_tokenizer(config,ds_raw,config['lang_src'])
    tokenizer_tgt = get_or_build_tokenizer(config,ds_raw,config['lang_tgt'])

    #keep 90% for training and rest for validation
    train_ds_size =int(len(ds_raw)*0.9)
    val_ds_size = len(ds_raw) - train_ds_size
    train_ds_raw,val_ds_raw = random_split(ds_raw,[train_ds_size,val_ds_size])
    train_ds = BilingualDataset(train_ds_raw, tokenizer_src, tokenizer_tgt, config['lang_src'], config['lang_tgt'],config['seq_len'])
    val_ds = BilingualDataset(val_ds_raw,tokenizer_src,tokenizer_tgt,config['lang_src'],config['lang_tgt'],config['seq_len'])

    max_len_src = 0
    max_len_tgt = 0

    for item in ds_raw:
        src_ids = tokenizer_src.encode(item['translation'][config['lang_src']]).ids
        tgt_ids = tokenizer_tgt.encode(item['translation'][config['lang_tgt']]).ids
        max_len_src = max(len(src_ids),max_len_src)
        max_len_tgt = max(len(tgt_ids),max_len_tgt)

    print("MAX Source And Target Length : ",max_len_src,max_len_tgt)

    train_dataloaders = DataLoader(train_ds,batch_size=config['batch_size'],shuffle=True)
    val_dataloaders = DataLoader(val_ds,batch_size=1,shuffle=True)

    return train_dataloaders,val_dataloaders,tokenizer_src,tokenizer_tgt

def get_model(config,vocab_src_len,vocab_tgt_len):
    model = build_transformer(vocab_src_len,vocab_tgt_len,config['seq_len'],config['seq_len'],config['d_model'])
    return model

def train_model(config):
    #define the device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device : {device}')

    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)

    train_dataloaders,val_dataloaders,tokenizer_src,tokenizer_tgt = get_dataset(config)
    model = get_model(config,tokenizer_src.get_vocab_size(),tokenizer_tgt.get_vocab_size()).to(device)
    #TensorBoard
    writer = SummaryWriter(config['experiment_name'])

    optimizer = torch.optim.Adam(model.parameters(),lr=config['lr'],eps=1e-9)

    initial_epoch = 0
    global_step = 0

    if config['preload']:
        model_filename = get_weights_file_path(config,config['preload'])
        print(f'Preloading Model: {model_filename}')
        state = torch.load(model_filename)
        initial_epoch = state['epoch']
        global_step = state['global_step']
        optimizer.load_state_dict(state['optimizer_state_dict'])

    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=tokenizer_src.token_to_id('[PAD]'), label_smoothing=0.1).to(device)

    for epoch in range(initial_epoch,config['num_epochs']):
        model.train()
        batch_iterator = tqdm(train_dataloaders,desc=f'Processing Epoch {epoch : 02d}')
        for batch in batch_iterator:
            encoder_inputs = batch['encoder_inputs'].to(device) #(B,Seq_len)
            decoder_inputs = batch['decoder_inputs'].to(device) #(B,seq_len)
            encoder_mask = batch['encoder_mask'].to(device) #(b,1,1,seq_len)
            decoder_mask = batch['decoder_mask'].to(device) #(b,1,seq_len,seq_len)

            #runs the tensors through the transformer
            encoder_outputs = model.encode(encoder_inputs,encoder_mask) #(B,Seq_len,d_model)
            decoder_outputs = model.decode(encoder_outputs,encoder_mask,decoder_inputs,decoder_mask)
            proj_output = model.projection(decoder_outputs)

            label = batch['label'].to(device)

            loss = loss_fn(proj_output.view(-1,tokenizer_tgt.get_vocab_size()),label.view(-1))
            batch_iterator.set_postfix({f'loss' : f'{loss.item() : 6.3f}'})

            #log loss
            writer.add_scalar('train loss',loss.item(),global_step)
            writer.flush()

            #backprop the loss
            loss.backward()

            #update the weights
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1

        #save the model at the end of every epoch
        model_filename = get_weights_file_path(config,f'{epoch : 02d}')
        torch.save({
            'epoch' : epoch,
            'global_step' : global_step,
            'optimizer_state_dict' : optimizer.state_dict(),
            'model_state_dict' : model.state_dict(),
        },model_filename)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    config = get_config()
    train_model(config)