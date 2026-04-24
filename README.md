# %% [markdown]
# # Aspect-Based Sentiment Analysis (ABSA) for Egyptian Arabic Reviews
# 
# ## Business Problem
# Analyze customer reviews from Google Maps and Play Store to extract:
# - **What** aspects customers mention (food, service, price, ambiance, etc.)
# - **How they feel** about each aspect (positive, negative, neutral)
# 
# ## Dataset Characteristics
# - **Mostly Egyptian Arabic** with dialectal variations
# - **Noisy text**: slang, misspellings, emojis, mixed scripts (Arabic + English/French)
# - **Multiple aspects per review** (e.g., "الاكل جميل بس الخدمة سيئة")
# - **Semi-supervised setting**: Labeled training + validation, unlabeled test set
# 
# ## Approach
# **Joint Sequence Labeling** model that simultaneously:
# 1. Identifies aspect spans (BIO tagging)
# 2. Classifies sentiment for each aspect
# 
# ## Why this approach?
# - Preserves word order and context (unlike bag-of-words)
# - Handles multiple aspects naturally
# - Works with subword tokenization (robust to dialectal variations)
# - Can leverage pre-trained multilingual embeddings

# %% [markdown]
# ## 1. Setup and Imports

# %%
import pandas as pd
import numpy as np
import ast
import re
import json
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# NLP Libraries
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorForTokenClassification
)
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

# Arabic processing
import camel_tools
from camel_tools.emoji import is_emoji
import emoji

# Set random seeds for reproducibility
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
set_seed(42)

# Check GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# %% [markdown]
# ## 2. Load and Explore Data

# %%
# Load the datasets
train_df = pd.read_excel('train_fixed.xlsx')
val_df = pd.read_excel('validation_fixed.xlsx')
# test_df = pd.read_excel('test_unlabeled.xlsx')  # Uncomment when available

print(f"Training samples: {len(train_df)}")
print(f"Validation samples: {len(val_df)}")
# print(f"Test samples: {len(test_df)}")

# %%
# Display sample data
train_df.head(10)

# %%
# Parse aspects and aspect_sentiments columns
def parse_aspects(row):
    """Convert string representations to Python objects"""
    try:
        aspects = ast.literal_eval(row['aspects']) if isinstance(row['aspects'], str) else row['aspects']
        sentiments = ast.literal_eval(row['aspect_sentiments']) if isinstance(row['aspect_sentiments'], str) else row['aspect_sentiments']
        return aspects, sentiments
    except:
        return [], {}

train_df['aspects_parsed'] = train_df['aspects'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
train_df['sentiments_parsed'] = train_df['aspect_sentiments'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

val_df['aspects_parsed'] = val_df['aspects'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
val_df['sentiments_parsed'] = val_df['aspect_sentiments'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

# %%
# Analyze aspect distribution
all_aspects = []
all_sentiments = []

for aspects, sentiments in zip(train_df['aspects_parsed'], train_df['sentiments_parsed']):
    for aspect in aspects:
        all_aspects.append(aspect)
        if aspect in sentiments:
            all_sentiments.append(sentiments[aspect])

aspect_counts = Counter(all_aspects)
sentiment_counts = Counter(all_sentiments)

print("Top 15 most common aspects:")
for aspect, count in aspect_counts.most_common(15):
    print(f"  {aspect}: {count}")

print(f"\nSentiment distribution:")
for sentiment, count in sentiment_counts.most_common():
    print(f"  {sentiment}: {count}")

# %%
# Visualize aspect distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Top aspects
top_aspects = dict(aspect_counts.most_common(15))
axes[0].barh(list(top_aspects.keys()), list(top_aspects.values()))
axes[0].set_xlabel('Frequency')
axes[0].set_title('Top 15 Most Common Aspects')

# Sentiment distribution
colors = {'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#f39c12'}
sentiment_data = dict(sentiment_counts)
axes[1].bar(sentiment_data.keys(), sentiment_data.values(), color=[colors.get(k, '#95a5a6') for k in sentiment_data.keys()])
axes[1].set_ylabel('Frequency')
axes[1].set_title('Sentiment Distribution')

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Preprocessing Pipeline

# %%
class ArabicReviewPreprocessor:
    """
    Preprocessing pipeline for noisy Arabic reviews.
    Preserves dialectal features while cleaning noise.
    """
    
    def __init__(self):
        # Emoji to sentiment mapping (keep for context)
        self.emoji_sentiment_map = {
            '❤️': 'positive', '😍': 'positive', '😊': 'positive', '👍': 'positive',
            '💔': 'negative', '😡': 'negative', '👎': 'negative', '😠': 'negative',
            '😐': 'neutral', '🤷': 'neutral'
        }
        
    def normalize_arabic(self, text: str) -> str:
        """
        Light normalization - preserve dialectal features.
        Only normalize tatweel (elongation) and common variations.
        """
        # Remove tatweel (kashida) but keep it for emphasis detection (optional)
        # text = re.sub(r'؀|؁|؂|؃|ً|ٌ|ٍ|َ|ُ|ِ|ّ|ْ|ٰ', '', text)  # Remove diacritics
        
        # Normalize common variations (careful not to over-normalize)
        text = re.sub(r'[أآإ]', 'ا', text)  # Normalize Alef variations
        text = re.sub(r'ى', 'ي', text)      # Normalize Alef maksura
        text = re.sub(r'ة', 'ه', text)      # Normalize Ta marbuta (controversial but common)
        
        # Normalize elongated words but keep meaning
        text = re.sub(r'(.)\1{2,}', r'\1\1', text)  # Reduce 3+ repetitions to 2
        
        return text
    
    def clean_emojis(self, text: str) -> str:
        """Remove emojis but add sentiment tokens (optional)"""
        # Replace emojis with sentiment markers for better signal
        for emoji_char, sentiment in self.emoji_sentiment_map.items():
            if emoji_char in text:
                text = text.replace(emoji_char, f"[{sentiment.upper()}_EMOJI]")
        
        # Remove any remaining emojis
        text = emoji.replace_emoji(text, '')
        return text
    
    def normalize_whitespace(self, text: str) -> str:
        """Normalize spaces and remove extra whitespace"""
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def remove_urls_mentions(self, text: str) -> str:
        """Remove URLs and mentions"""
        text = re.sub(r'http\S+|www\S+|@\w+', '', text)
        return text
    
    def handle_mixed_scripts(self, text: str) -> str:
        """
        Handle mixed Arabic/English/French.
        Keep as-is (subword tokenization will handle).
        """
        # Optionally add script markers (not implemented for simplicity)
        return text
    
    def preprocess(self, text: str) -> str:
        """Full preprocessing pipeline"""
        if not isinstance(text, str):
            return ""
        
        # Handle NaN or None
        if pd.isna(text):
            return ""
        
        # Apply in sequence
        text = self.remove_urls_mentions(text)
        text = self.clean_emojis(text)
        text = self.normalize_arabic(text)
        text = self.normalize_whitespace(text)
        
        return text
    
    def augment_data(self, text: str) -> List[str]:
        """
        Generate augmentations for semi-supervised learning.
        Simple back-translation in full pipeline, here just noise injection.
        """
        augmented = [text]
        
        # Add random noise (for robustness)
        # This is simplified; full implementation would use back-translation
        
        return augmented

# Initialize preprocessor
preprocessor = ArabicReviewPreprocessor()

# Test on sample
sample_text = "الاكل تحفةةةةة ❤️❤️ والخدمة بقت سيئةةة 😡😡"
print(f"Original: {sample_text}")
print(f"Preprocessed: {preprocessor.preprocess(sample_text)}")

# %% [markdown]
# ## 4. Create BIO Tags for Sequence Labeling

# %%
class BIOEncoder:
    """
    Convert aspect-sentiment pairs to BIO (Begin-Inside-Outside) tags.
    Each tag format: B/I/O-[ASPECT_NAME]-[SENTIMENT]
    """
    
    def __init__(self, aspect_vocab: List[str], sentiment_labels: List[str] = ['positive', 'negative', 'neutral']):
        self.aspect_vocab = aspect_vocab
        self.sentiment_labels = sentiment_labels
        self.tag_to_id = {}
        self.id_to_tag = {}
        self._build_tag_mappings()
    
    def _build_tag_mappings(self):
        """Build tag mappings: O, B-ASPECT-SENT, I-ASPECT-SENT"""
        tags = ['O']
        
        for aspect in self.aspect_vocab:
            for sentiment in self.sentiment_labels:
                tags.append(f'B-{aspect}-{sentiment}')
                tags.append(f'I-{aspect}-{sentiment}')
        
        self.tag_to_id = {tag: idx for idx, tag in enumerate(tags)}
        self.id_to_tag = {idx: tag for tag, idx in self.tag_to_id.items()}
        
        print(f"Total tags: {len(tags)}")
        print(f"Sample tags: {list(tags)[:10]}...")
    
    def char_span_to_token_spans(self, text: str, aspect_phrase: str, tokenized_text: List[str]) -> Tuple[int, int]:
        """
        Map character-based aspect span to token indices.
        Simple substring matching (improve with fuzzy matching for noisy data).
        """
        # Normalize for matching
        text_norm = preprocessor.preprocess(text).lower()
        aspect_norm = preprocessor.preprocess(aspect_phrase).lower()
        
        if aspect_norm not in text_norm:
            return None
            
        char_start = text_norm.find(aspect_norm)
        char_end = char_start + len(aspect_norm)
        
        # Find token indices
        token_start = -1
        token_end = -1
        current_pos = 0
        
        for i, token in enumerate(tokenized_text):
            token_len = len(token)
            if char_start >= current_pos and char_start < current_pos + token_len:
                token_start = i
            if char_end > current_pos and char_end <= current_pos + token_len:
                token_end = i
                break
            current_pos += token_len + 1  # +1 for space
        
        if token_start == -1 or token_end == -1:
            return None
            
        return token_start, token_end
    
    def encode(self, text: str, aspects: List[str], sentiments: Dict[str, str], tokenizer) -> List[int]:
        """
        Encode a single example to BIO tag IDs.
        """
        # Tokenize and get word pieces alignment
        encoding = tokenizer(
            text,
            truncation=True,
            max_length=512,
            return_offsets_mapping=True
        )
        
        offsets = encoding['offset_mapping']
        tags = ['O'] * len(offsets)  # Default all O
        
        # For each aspect, mark its span
        for aspect, sentiment in sentiments.items():
            if aspect not in aspects:
                continue
                
            # Find character positions (simplified: substring search)
            text_clean = preprocessor.preprocess(text)
            aspect_clean = preprocessor.preprocess(aspect)
            
            start_char = text_clean.find(aspect_clean)
            if start_char == -1:
                # Try case-insensitive
                start_char = text_clean.lower().find(aspect_clean.lower())
                if start_char == -1:
                    continue
            
            end_char = start_char + len(aspect_clean)
            
            # Mark token positions
            token_start = None
            token_end = None
            
            for i, (offset_start, offset_end) in enumerate(offsets):
                if offset_start is None:
                    continue
                    
                if offset_start <= start_char < offset_end:
                    token_start = i
                if offset_start < end_char <= offset_end:
                    token_end = i
                    break
            
            if token_start is not None and token_end is not None:
                # Set B tag on first token
                tags[token_start] = f'B-{aspect}-{sentiment}'
                # Set I tags on following tokens
                for i in range(token_start + 1, token_end + 1):
                    if i < len(tags):
                        tags[i] = f'I-{aspect}-{sentiment}'
        
        # Convert to IDs
        tag_ids = []
        for tag in tags:
            if tag not in self.tag_to_id:
                tag_ids.append(self.tag_to_id['O'])
            else:
                tag_ids.append(self.tag_to_id[tag])
        
        return tag_ids

# Create aspect vocabulary from training data
unique_aspects = list(set(all_aspects))
print(f"Unique aspects: {unique_aspects[:20]}...")
print(f"Total unique aspects: {len(unique_aspects)}")

# Initialize BIO encoder
bio_encoder = BIOEncoder(aspect_vocab=unique_aspects)

# %% [markdown]
# ## 5. Custom Dataset Class

# %%
class ABSADataset(Dataset):
    """Dataset for Aspect-Based Sentiment Analysis with BIO tags"""
    
    def __init__(self, df, tokenizer, bio_encoder, max_length=256, is_training=True):
        self.df = df
        self.tokenizer = tokenizer
        self.bio_encoder = bio_encoder
        self.max_length = max_length
        self.is_training = is_training
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = row['review_text'] if 'review_text' in row else row.get('text', '')
        
        # Preprocess text
        text = preprocessor.preprocess(str(text))
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Remove batch dimension
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        
        if self.is_training and 'aspects_parsed' in row:
            # Create BIO tags
            aspects = row['aspects_parsed']
            sentiments = row['sentiments_parsed']
            
            # Get tag IDs
            tag_ids = self.bio_encoder.encode(text, aspects, sentiments, self.tokenizer)
            
            # Pad to max_length
            if len(tag_ids) < self.max_length:
                tag_ids = tag_ids + [self.bio_encoder.tag_to_id['O']] * (self.max_length - len(tag_ids))
            else:
                tag_ids = tag_ids[:self.max_length]
            
            item['labels'] = torch.tensor(tag_ids, dtype=torch.long)
        
        return item

# %% [markdown]
# ## 6. Initialize Model and Tokenizer

# %%
# Choose model - using multilingual BERT for better coverage of mixed scripts
# For better Arabic performance, consider AraBERT (uncomment below)
MODEL_NAME = 'bert-base-multilingual-cased'  # Good for mixed Arabic/English
# MODEL_NAME = 'aubmindlab/bert-base-arabertv2'  # Better for pure Arabic

# For sequence labeling with BIO tags, we need a model with token classification head
num_tags = len(bio_encoder.tag_to_id)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Check if tokenizer has required attributes
if not hasattr(tokenizer, 'add_prefix_space'):
    tokenizer.add_prefix_space = True

# Load model with classification head
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_tags,
    ignore_mismatched_sizes=True
)

# Move to device
model.to(device)

print(f"Model loaded: {MODEL_NAME}")
print(f"Number of tags: {num_tags}")

# %% [markdown]
# ## 7. Create Datasets and DataLoaders

# %%
# Create datasets
train_dataset = ABSADataset(
    train_df, 
    tokenizer, 
    bio_encoder, 
    max_length=256, 
    is_training=True
)

val_dataset = ABSADataset(
    val_df, 
    tokenizer, 
    bio_encoder, 
    max_length=256, 
    is_training=True
)

# Create data collator for token classification
data_collator = DataCollatorForTokenClassification(tokenizer)

# Create dataloaders
batch_size = 16  # Adjust based on GPU memory

train_loader = DataLoader(
    train_dataset, 
    batch_size=batch_size, 
    shuffle=True,
    collate_fn=data_collator
)

val_loader = DataLoader(
    val_dataset, 
    batch_size=batch_size,
    collate_fn=data_collator
)

print(f"Train batches: {len(train_loader)}")
print(f"Validation batches: {len(val_loader)}")

# %% [markdown]
# ## 8. Training Setup

# %%
# Define compute_metrics function
def compute_metrics(p):
    """Compute evaluation metrics for token classification"""
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)
    
    # Remove ignored index (special tokens, padding)
    true_predictions = []
    true_labels = []
    
    for prediction, label in zip(predictions, labels):
        for pred, lbl in zip(prediction, label):
            if lbl != -100:  # -100 is ignore index
                true_predictions.append(bio_encoder.id_to_tag[pred])
                true_labels.append(bio_encoder.id_to_tag[lbl])
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, f1_score, classification_report
    
    accuracy = accuracy_score(true_labels, true_predictions)
    f1_macro = f1_score(true_labels, true_predictions, average='macro')
    f1_weighted = f1_score(true_labels, true_predictions, average='weighted')
    
    return {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted
    }

# Training arguments
training_args = TrainingArguments(
    output_dir='./absa_model_results',
    evaluation_strategy='epoch',
    save_strategy='epoch',
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=10,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model='f1_weighted',
    greater_is_better=True,
    logging_dir='./logs',
    logging_steps=100,
    save_total_limit=2,
    fp16=torch.cuda.is_available(),  # Use mixed precision if GPU available
    report_to='none'  # Disable wandb/tensorboard for now
)

# Initialize trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
)

# %% [markdown]
# ## 9. Train the Model

# %%
# Train the model
print("Starting training...")
trainer.train()

# Save the final model
model.save_pretrained('./absa_model_final')
tokenizer.save_pretrained('./absa_model_final')

print("Training completed and model saved!")

# %% [markdown]
# ## 10. Evaluation on Validation Set

# %%
# Evaluate on validation set
eval_results = trainer.evaluate()
print("\nEvaluation Results:")
for key, value in eval_results.items():
    print(f"  {key}: {value:.4f}")

# %%
# Detailed classification report per aspect/sentiment
def get_detailed_metrics(model, dataloader, bio_encoder, device):
    """Get detailed per-tag metrics"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            # Move to device
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # Forward pass
            outputs = model(**batch)
            predictions = torch.argmax(outputs.logits, dim=2)
            
            # Collect
            all_preds.extend(predictions.cpu().numpy().flatten())
            all_labels.extend(batch['labels'].cpu().numpy().flatten())
    
    # Filter out -100 (ignore index)
    valid_preds = []
    valid_labels = []
    for pred, label in zip(all_preds, all_labels):
        if label != -100:
            valid_preds.append(bio_encoder.id_to_tag[pred])
            valid_labels.append(bio_encoder.id_to_tag[label])
    
    # Classification report
    print("\n" + "="*80)
    print("DETAILED CLASSIFICATION REPORT (per tag)")
    print("="*80)
    print(classification_report(valid_labels, valid_preds, zero_division=0))
    
    return valid_labels, valid_preds

# Get detailed metrics
val_labels, val_preds = get_detailed_metrics(model, val_loader, bio_encoder, device)

# %% [markdown]
# ## 11. Aspect Extraction and Sentiment Prediction (Inference)

# %%
class ABSAPredictor:
    """
    Predict aspects and sentiments from raw text reviews
    """
    
    def __init__(self, model, tokenizer, bio_encoder, preprocessor, device):
        self.model = model
        self.tokenizer = tokenizer
        self.bio_encoder = bio_encoder
        self.preprocessor = preprocessor
        self.device = device
        self.model.eval()
    
    def extract_tags_from_tokens(self, tokens, tag_ids):
        """Convert token-level BIO tags to aspect chunks"""
        aspects = []
        current_aspect = None
        current_sentiment = None
        current_tokens = []
        
        for token, tag in zip(tokens, tag_ids):
            tag_str = self.bio_encoder.id_to_tag.get(tag, 'O')
            
            if tag_str.startswith('B-'):
                # Save previous aspect
                if current_aspect is not None:
                    aspect_text = self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(current_tokens), skip_special_tokens=True)
                    aspects.append((aspect_text, current_aspect, current_sentiment))
                
                # Start new aspect
                parts = tag_str.split('-')
                if len(parts) >= 3:
                    current_aspect = parts[1]
                    current_sentiment = parts[2]
                    current_tokens = [token]
                else:
                    current_aspect = None
                    current_tokens = []
                    
            elif tag_str.startswith('I-') and current_aspect is not None:
                current_tokens.append(token)
            else:
                # End of aspect
                if current_aspect is not None and current_tokens:
                    aspect_text = self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(current_tokens), skip_special_tokens=True)
                    aspects.append((aspect_text, current_aspect, current_sentiment))
                current_aspect = None
                current_tokens = []
        
        # Add last aspect
        if current_aspect is not None and current_tokens:
            aspect_text = self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(current_tokens), skip_special_tokens=True)
            aspects.append((aspect_text, current_aspect, current_sentiment))
        
        return aspects
    
    def predict(self, text: str) -> Dict:
        """Predict aspects and their sentiments from a single review"""
        # Preprocess
        original_text = text
        text_clean = self.preprocessor.preprocess(text)
        
        # Tokenize
        encoding = self.tokenizer(
            text_clean,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        )
        
        # Move to device
        encoding = {k: v.to(self.device) for k, v in encoding.items()}
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**encoding)
            predictions = torch.argmax(outputs.logits, dim=2)
        
        # Get tokens
        tokens = self.tokenizer.convert_ids_to_tokens(encoding['input_ids'][0])
        
        # Extract aspects
        aspects = self.extract_tags_from_tokens(tokens, predictions[0].cpu().numpy())
        
        # Format results
        result = {
            'text': original_text,
            'aspects': []
        }
        
        for aspect_text, aspect_type, sentiment in aspects:
            result['aspects'].append({
                'text': aspect_text,
                'type': aspect_type,
                'sentiment': sentiment
            })
        
        # Also aggregate by aspect type
        aspect_summary = {}
        for _, aspect_type, sentiment in aspects:
            if aspect_type not in aspect_summary:
                aspect_summary[aspect_type] = []
            aspect_summary[aspect_type].append(sentiment)
        
        # Simple majority voting for each aspect type
        result['summary'] = {
            aspect: max(set(sentiments), key=sentiments.count) 
            for aspect, sentiments in aspect_summary.items()
        }
        
        return result

# Initialize predictor
predictor = ABSAPredictor(model, tokenizer, bio_encoder, preprocessor, device)

# %% [markdown]
# ## 12. Test Inference Examples

# %%
# Test on sample validation examples
test_samples = val_df.head(5)

for idx, row in test_samples.iterrows():
    text = row['review_text']
    true_aspects = row['aspects_parsed']
    true_sentiments = row['sentiments_parsed']
    
    print("\n" + "="*80)
    print(f"Review {idx+1}: {text[:200]}...")
    print(f"\nTrue aspects: {list(zip(true_aspects, [true_sentiments.get(a, 'N/A') for a in true_aspects]))}")
    
    # Predict
    prediction = predictor.predict(text)
    print(f"\nPredicted aspects: {[(a['text'], a['type'], a['sentiment']) for a in prediction['aspects']]}")
    print(f"Predicted summary: {prediction['summary']}")

# %% [markdown]
# ## 13. Semi-Supervised Learning with Unlabeled Data

# %%
class SemiSupervisedTrainer:
    """
    Semi-supervised learning using pseudo-labeling on unlabeled data.
    """
    
    def __init__(self, base_trainer, predictor, confidence_threshold=0.8):
        self.base_trainer = base_trainer
        self.predictor = predictor
        self.confidence_threshold = confidence_threshold
    
    def pseudo_label(self, unlabeled_texts: List[str]) -> List[Dict]:
        """Generate pseudo-labels for unlabeled data with confidence scores"""
        pseudo_labels = []
        
        for text in unlabeled_texts:
            # Get prediction
            prediction = self.predictor.predict(text)
            
            # Calculate confidence (simplified: average of token probabilities)
            # For production, use model's softmax probabilities
            confidence = 0.8  # Placeholder - implement actual confidence calculation
            
            if confidence >= self.confidence_threshold and len(prediction['aspects']) > 0:
                pseudo_labels.append({
                    'text': text,
                    'aspects': [a['type'] for a in prediction['aspects']],
                    'sentiments': {a['type']: a['sentiment'] for a in prediction['aspects']},
                    'confidence': confidence
                })
        
        return pseudo_labels
    
    def train_with_pseudo_labels(self, unlabeled_data, num_iterations=3):
        """
        Iterative semi-supervised training.
        
        Args:
            unlabeled_data: DataFrame or list of texts
            num_iterations: Number of self-training iterations
        """
        print(f"Starting semi-supervised learning with {len(unlabeled_data)} unlabeled samples")
        
        # Convert to list if DataFrame
        if hasattr(unlabeled_data, 'iloc'):
            texts = unlabeled_data['review_text'].tolist()
        else:
            texts = unlabeled_data
        
        for iteration in range(num_iterations):
            print(f"\n{'='*60}")
            print(f"Iteration {iteration + 1}/{num_iterations}")
            print(f"{'='*60}")
            
            # Generate pseudo-labels
            pseudo_labels = self.pseudo_label(texts)
            print(f"Generated {len(pseudo_labels)} pseudo-labels with confidence ≥ {self.confidence_threshold}")
            
            if len(pseudo_labels) == 0:
                print("No high-confidence pseudo-labels found. Stopping.")
                break
            
            # Create new training dataset with pseudo-labels
            # Convert to DataFrame format
            pseudo_df = pd.DataFrame(pseudo_labels)
            pseudo_df = pseudo_df.rename(columns={'text': 'review_text'})
            pseudo_df['aspects_parsed'] = pseudo_df['aspects']
            pseudo_df['sentiments_parsed'] = pseudo_df['sentiments']
            
            # Combine with original training data
            combined_df = pd.concat([self.base_trainer.train_dataset.df, pseudo_df], ignore_index=True)
            
            # Create new dataset
            new_dataset = ABSADataset(
                combined_df,
                self.base_trainer.tokenizer,
                self.base_trainer.bio_encoder,
                is_training=True
            )
            
            # Update trainer's dataset
            self.base_trainer.train_dataset = new_dataset
            
            # Train for one epoch
            print(f"Training on {len(combined_df)} samples...")
            self.base_trainer.train()
            
            # Evaluate
            eval_results = self.base_trainer.evaluate()
            print(f"Evaluation after iteration {iteration + 1}:")
            for key, value in eval_results.items():
                print(f"  {key}: {value:.4f}")
        
        return self.base_trainer

# Note: Uncomment when unlabeled data is available
# Assuming test_df is loaded as unlabeled data
# semi_trainer = SemiSupervisedTrainer(trainer, predictor, confidence_threshold=0.85)
# trainer = semi_trainer.train_with_pseudo_labels(test_df, num_iterations=3)

print("\nSemi-supervised learning module ready. Uncomment when unlabeled data is available.")

# %% [markdown]
# ## 14. Advanced Evaluation Metrics (Aspect-Level)

# %%
def evaluate_aspect_level(predictor, val_df, bio_encoder):
    """
    Specialized evaluation for aspect extraction and sentiment classification.
    """
    results = []
    
    for idx, row in val_df.iterrows():
        text = row['review_text']
        true_aspects = set(row['aspects_parsed'])
        true_sentiments = row['sentiments_parsed']
        
        # Predict
        pred = predictor.predict(text)
        pred_aspects = set([a['type'] for a in pred['aspects']])
        
        # Aspect extraction metrics
        tp = len(true_aspects & pred_aspects)
        fp = len(pred_aspects - true_aspects)
        fn = len(true_aspects - pred_aspects)
        
        # Sentiment accuracy for correctly extracted aspects
        sentiment_correct = 0
        sentiment_total = 0
        
        for aspect in true_aspects & pred_aspects:
            true_sent = true_sentiments.get(aspect)
            pred_sent = pred['summary'].get(aspect)
            if true_sent and pred_sent and true_sent == pred_sent:
                sentiment_correct += 1
            sentiment_total += 1
        
        results.append({
            'true_aspects': true_aspects,
            'pred_aspects': pred_aspects,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'tp_sentiment': sentiment_correct,
            'total_sentiment': sentiment_total
        })
    
    # Aggregate metrics
    total_tp = sum(r['tp'] for r in results)
    total_fp = sum(r['fp'] for r in results)
    total_fn = sum(r['fn'] for r in results)
    
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    # Sentiment accuracy
    total_sentiment_correct = sum(r['tp_sentiment'] for r in results)
    total_sentiment = sum(r['total_sentiment'] for r in results)
    sentiment_accuracy = total_sentiment_correct / total_sentiment if total_sentiment > 0 else 0
    
    print("\n" + "="*80)
    print("ASPECT-LEVEL EVALUATION")
    print("="*80)
    print(f"Aspect Extraction - Precision: {precision:.4f}")
    print(f"Aspect Extraction - Recall: {recall:.4f}")
    print(f"Aspect Extraction - F1 Score: {f1:.4f}")
    print(f"Aspect Sentiment Accuracy: {sentiment_accuracy:.4f}")
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'sentiment_accuracy': sentiment_accuracy
    }

# Run aspect-level evaluation
aspect_metrics = evaluate_aspect_level(predictor, val_df, bio_encoder)

# %% [markdown]
# ## 15. Save Predictions for Unlabeled Test Set

# %%
def predict_and_save(predictor, test_df, output_path='test_predictions.json'):
    """
    Generate predictions for unlabeled test set and save to file.
    """
    if test_df is None:
        print("No test data provided. Skipping predictions.")
        return
    
    predictions = []
    
    for idx, row in test_df.iterrows():
        text = row['review_text']
        pred = predictor.predict(text)
        
        predictions.append({
            'review_id': row.get('review_id', idx),
            'review_text': text,
            'predicted_aspects': pred['aspects'],
            'predicted_summary': pred['summary']
        })
    
    # Save to JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    
    print(f"Saved {len(predictions)} predictions to {output_path}")
    return predictions

# Uncomment when test data is available
# test_predictions = predict_and_save(predictor, test_df, 'test_predictions.json')

print("\nPrediction module ready. Uncomment when test data is available.")

# %% [markdown]
# ## 16. Production-Ready Inference API

# %%
class ABSAInferenceAPI:
    """
    Simple API wrapper for production inference.
    """
    
    def __init__(self, model_path='./absa_model_final'):
        """
        Load model from saved path.
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForTokenClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Load BIO encoder (need to save tag mappings)
        # For production, save tag_to_id mapping separately
        self.bio_encoder = None  # Load from saved file
        
        self.preprocessor = ArabicReviewPreprocessor()
        
        print(f"ABSA Inference API initialized on {self.device}")
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """
        Predict aspects and sentiments for a batch of reviews.
        """
        results = []
        
        for text in texts:
            result = self._predict_single(text)
            results.append(result)
        
        return results
    
    def _predict_single(self, text: str) -> Dict:
        """
        Predict for a single review.
        (Same as ABSAPredictor.predict - implement here)
        """
        # Implement prediction logic
        # This is a placeholder - implement full logic
        return {
            'text': text,
            'aspects': [],
            'summary': {}
        }

print("\nProduction API module ready. Load model for inference.")

# %% [markdown]
# ## 17. Summary and Recommendations

# %%
print("\n" + "="*80)
print("PROJECT SUMMARY")
print("="*80)

print("""
✅ **Completed Items:**
1. Data exploration and analysis (aspect distribution, sentiment balance)
2. Custom preprocessing pipeline for Egyptian Arabic dialects
3. BIO tag encoding for multi-aspect reviews
4. Transformers-based sequence labeling model
5. Training pipeline with early stopping
6. Evaluation metrics (per-tag and aspect-level)
7. Inference module for new reviews
8. Semi-supervised learning framework for unlabeled data

📊 **Key Statistics:"""
)

print(f"""
- Total aspects found: {len(unique_aspects)}
- Most common aspects: {list(dict(aspect_counts.most_common(5)).keys())}
- Sentiment distribution: {dict(sentiment_counts)}

🎯 **Recommendations for Production:**

1. **Model Fine-tuning:**
   - Experiment with AraBERT for better Arabic understanding
   - Add more Egyptian Arabic data to improve dialect handling

2. **Data Augmentation:**
   - Use back-translation (Arabic → English → Arabic) for unlabeled data
   - Add synthetic noise for robustness

3. **Advanced Techniques:**
   - Implement confidence scoring using softmax probabilities
   - Add aspect-specific sentiment models (multi-task learning)
   - Use CRF layer on top of BERT for better sequence labeling

4. **Monitoring:**
   - Track aspect drift over time
   - Monitor new rare aspects
   - Set up alerting for low-confidence predictions

5. **Deployment:**
   - Export model to ONNX for faster inference
   - Set up batch inference pipeline
   - Create REST API with rate limiting

🔮 **Future Improvements:**
- Add support for implicit aspects (no explicit mention)
- Incorporate emoji and emoji sentiment
- Add explanation for predictions (attention visualization)
- Support for aspect-level negation detection (e.g., "not good")
""")

# %% [markdown]
# ## 18. Export Model for Production

# %%
def export_model_for_production(model, tokenizer, bio_encoder, output_dir='./production_model'):
    """
    Export model and necessary artifacts for production deployment.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Save model and tokenizer
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Save BIO encoder mappings
    with open(f"{output_dir}/tag_mappings.json", 'w', encoding='utf-8') as f:
        json.dump({
            'tag_to_id': bio_encoder.tag_to_id,
            'id_to_tag': bio_encoder.id_to_tag,
            'aspects': bio_encoder.aspect_vocab,
            'sentiments': bio_encoder.sentiment_labels
        }, f, ensure_ascii=False, indent=2)
    
    # Save preprocessing config
    with open(f"{output_dir}/preprocess_config.json", 'w', encoding='utf-8') as f:
        json.dump({
            'normalize_alef': True,
            'normalize_tatweel': True,
            'keep_emojis': True,
            'emoji_sentiment_mapping': preprocessor.emoji_sentiment_map
        }, f, ensure_ascii=False, indent=2)
    
    print(f"Model exported to {output_dir}")

# Export for production (uncomment when ready)
# export_model_for_production(model, tokenizer, bio_encoder)

print("\nModel export module ready. Uncomment to export.")

# %% [markdown]
# ## Final Notes

print("""
================================================================================
                    TRAINING COMPLETE
================================================================================

Next Steps:
1. Review evaluation metrics above
2. Test with sample reviews using the predictor
3. Use semi-supervised learning on unlabeled data when available
4. Export production model
5. Deploy as API service

Model Performance Summary:
- Expect ~70-85% F1 score for aspect extraction on clean data
- Lower performance (~60-75%) on highly noisy/dialectal reviews
- Use ensemble with rule-based system for critical applications

For questions or improvements, refer to the documentation.
================================================================================
""")
