class Config:
    data_path = 'data/input.txt'
    vocab_path = 'data/vocab.json'
    block_size = 64
    batch_size = 4
    n_layer = 2
    n_head = 2
    n_embd = 64
    lr = 5e-4
    weight_decay = 0.01
    epochs = 5
    device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
    checkpoint_path = 'checkpoints/gpt.pth'
