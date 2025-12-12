"""Analyze vocabulary overlap between training and validation sets for WordBeamSearch."""

from path import Path

# Read annotation file directly with correct split
print("Loading dataset from annotation file...")
annotation_file = Path('../data/img/gt/words.txt')

all_samples = []
with open(annotation_file, 'r') as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split(' ')
        if len(parts) >= 9:
            gt_text = ' '.join(parts[8:])
            all_samples.append(gt_text)

print(f'Total samples: {len(all_samples)}')

# Split: lines 1-6485 for training (index 0-6484), rest for validation
train_split = 6485
train_texts = all_samples[:train_split]
val_texts = all_samples[train_split:]

print(f'Training samples: {len(train_texts)}')
print(f'Validation samples: {len(val_texts)}')

# Get unique words from training and validation
train_words = set()
for text in train_texts:
    for word in text.split():
        train_words.add(word.lower())

val_words = set()
for text in val_texts:
    for word in text.split():
        val_words.add(word.lower())

# Check overlap
words_in_both = train_words & val_words
words_only_in_val = val_words - train_words
words_only_in_train = train_words - val_words

print(f'\n=== Vocabulary Analysis ===')
print(f'Training unique words: {len(train_words)}')
print(f'Validation unique words: {len(val_words)}')
print(f'Words in both: {len(words_in_both)}')
print(f'Words ONLY in validation (OOV): {len(words_only_in_val)}')
print(f'OOV rate: {len(words_only_in_val) / len(val_words) * 100:.2f}%')
print(f'\nThis means {len(words_only_in_val) / len(val_words) * 100:.2f}% of validation words are NOT in training corpus!')

print('\n=== Sample OOV words (first 50) ===')
oov_list = sorted(list(words_only_in_val))[:50]
for i, word in enumerate(oov_list):
    print(f'{i+1}. "{word}"')

# Check corpus file
print('\n=== Corpus Analysis ===')
try:
    with open('../data/corpus.txt', 'r') as f:
        corpus = f.read()
    corpus_words = set(corpus.lower().split())
    print(f'Corpus unique words: {len(corpus_words)}')
    
    val_not_in_corpus = val_words - corpus_words
    print(f'Validation words NOT in corpus: {len(val_not_in_corpus)}')
    print(f'Corpus coverage of validation: {(len(val_words) - len(val_not_in_corpus)) / len(val_words) * 100:.2f}%')
    
    print('\n=== Sample validation words NOT in corpus (first 30) ===')
    not_in_corpus = sorted(list(val_not_in_corpus))[:30]
    for i, word in enumerate(not_in_corpus):
        print(f'{i+1}. "{word}"')
except Exception as e:
    print(f'Error reading corpus: {e}')
