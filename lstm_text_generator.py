import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import re
import string
from pathlib import Path

# 1. DATASET LOADING AND PREPROCESSING

def load_and_preprocess_text(file_path=None, sample_text=None):
    
    if file_path and Path(file_path).exists():
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
    else:
        text = sample_text or """
        O Romeo, Romeo, wherefore art thou Romeo?
        Deny thy father and refuse thy name.
        Or if thou wilt not, be but sworn my love,
        And I'll no longer be a Capulet.
        'Tis but thy name that is my enemy.
        Thou art thyself though not a Montague.
        What's Montague? It is nor hand nor foot,
        Nor arm nor face, nor any other part
        Belonging to a man. O be some other name!
        What's in a name? That which we call a rose
        By any other name would smell as sweet.
        """ * 50  # Repeat to create more training data
    
   
    text = text.lower()
    
    text = re.sub(r'[^a-z\s\.\,\!\?]', '', text)
    
    text = ' '.join(text.split())
    
    return text


def create_sequences(text, seq_length=20):
   
    tokens = text.split()
    
    unique_tokens = sorted(set(tokens))
    token_to_idx = {token: idx for idx, token in enumerate(unique_tokens)}
    idx_to_token = {idx: token for token, idx in token_to_idx.items()}
    
    vocab_size = len(unique_tokens)
    
    print(f"Vocabulary size: {vocab_size}")
    print(f"Total tokens: {len(tokens)}")
    
    input_sequences = []
    output_tokens = []
    
    for i in range(len(tokens) - seq_length):
        input_seq = tokens[i:i + seq_length]
        output_token = tokens[i + seq_length]
        
        input_indices = [token_to_idx[token] for token in input_seq]
        output_idx = token_to_idx[output_token]
        
        input_sequences.append(input_indices)
        output_tokens.append(output_idx)
    
    X = np.array(input_sequences)
    y = np.array(output_tokens)
    
    return X, y, unique_tokens, token_to_idx, idx_to_token


# 2. MODEL DESIGN AND ARCHITECTURE

def build_model(vocab_size, seq_length, embedding_dim=64, 
                lstm_units=128, dropout_rate=0.3):
   
    model = Sequential([
        Embedding(vocab_size, embedding_dim, input_length=seq_length),
        
        LSTM(lstm_units, return_sequences=True, activation='relu'),
        Dropout(dropout_rate),
        
        LSTM(lstm_units // 2, activation='relu'),
        Dropout(dropout_rate),
        
        Dense(vocab_size, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    return model


# 3. MODEL TRAINING

def train_model(model, X_train, y_train, X_val, y_val, 
                epochs=50, batch_size=32, model_save_path='best_model.h5'):
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )
    
    checkpoint = ModelCheckpoint(
        model_save_path,
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop, checkpoint],
        verbose=1
    )
    
    return history


# 4. TEXT GENERATION

def generate_text(model, seed_text, token_to_idx, idx_to_token, 
                  seq_length, num_words=50, temperature=0.7):
   
    seed_tokens = seed_text.split()
    
    while len(seed_tokens) < seq_length:
        seed_tokens.insert(0, seed_tokens[0])
    
    generated_text = seed_tokens[-seq_length:]
    
    for _ in range(num_words):
        token_indices = [token_to_idx.get(token, 0) for token in generated_text[-seq_length:]]
        input_seq = np.array([token_indices])
        
        predictions = model.predict(input_seq, verbose=0)[0]
        
        predictions = np.log(predictions + 1e-10) / temperature
        predictions = np.exp(predictions) / np.sum(np.exp(predictions))
        
        next_idx = np.random.choice(len(predictions), p=predictions)
        next_token = idx_to_token.get(next_idx, '<UNK>')
        
        generated_text.append(next_token)
    
    return ' '.join(generated_text)


# 5. MAIN EXECUTION

def main():
    """Main execution function."""
    
    print("=" * 80)
    print("LSTM Text Generation Model")
    print("=" * 80)
    
    SEQ_LENGTH = 10
    EMBEDDING_DIM = 64
    LSTM_UNITS = 128
    DROPOUT_RATE = 0.3
    EPOCHS = 40
    BATCH_SIZE = 32
    VALIDATION_SPLIT = 0.2
    
    print("\n[1] Loading and preprocessing text...")
    text = load_and_preprocess_text()
    print(f"Text length: {len(text)} characters")
    print(f"First 100 characters: {text[:100]}")
    
    print("\n[2] Creating input-output sequences...")
    X, y, unique_tokens, token_to_idx, idx_to_token = create_sequences(text, SEQ_LENGTH)
    vocab_size = len(unique_tokens)
    
    print(f"Input shape: {X.shape}")
    print(f"Output shape: {y.shape}")
    
    print("\n[3] Splitting data into training and validation sets...")
    split_idx = int(len(X) * (1 - VALIDATION_SPLIT))
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    print(f"Training set size: {len(X_train)}")
    print(f"Validation set size: {len(X_val)}")
    
    print("\n[4] Building LSTM model...")
    model = build_model(vocab_size, SEQ_LENGTH, EMBEDDING_DIM, LSTM_UNITS, DROPOUT_RATE)
    
    print("\n[5] Training model...")
    history = train_model(model, X_train, y_train, X_val, y_val, 
                          EPOCHS, BATCH_SIZE)
    
    print("\n[6] Generating text from trained model...")
    
    seed_inputs = [
        "o romeo",
        "thou art",
        "what is"
    ]
    
    print("\n" + "=" * 80)
    print("GENERATED TEXT OUTPUTS")
    print("=" * 80)
    
    for i, seed in enumerate(seed_inputs, 1):
        print(f"\nSeed {i}: '{seed}'")
        print("-" * 80)
        generated = generate_text(model, seed, token_to_idx, idx_to_token, 
                                 SEQ_LENGTH, num_words=30, temperature=0.7)
        print(f"Generated: {generated}")
    
    print("\n" + "=" * 80)
    print("Model training completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()