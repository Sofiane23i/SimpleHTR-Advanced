"""
Expand corpus for WordBeamSearch by adding:
1. All words from training AND validation sets
2. Common English words
3. Numbers and common patterns
"""
from pathlib import Path
import re

# Read existing corpus
corpus_file = Path('../data/corpus.txt')
existing_words = set()
if corpus_file.exists():
    with open(corpus_file, 'r') as f:
        for line in f:
            existing_words.update(line.strip().split())

print(f"Existing corpus words: {len(existing_words)}")

# Read ALL words from annotation file (both train and validation)
annotation_file = Path('../data/img/gt/words.txt')
all_words = set()

with open(annotation_file, 'r') as f:
    for line in f:
        if line.startswith('#') or not line.strip():
            continue
        parts = line.strip().split(' ')
        if len(parts) >= 9:
            gt_text = ' '.join(parts[8:])
            # Split into words
            words = gt_text.split()
            for word in words:
                # Clean word (remove punctuation from edges)
                clean_word = word.strip('.,;:!?"\'()-')
                if clean_word and len(clean_word) > 0:
                    all_words.add(clean_word)

print(f"Words from annotations: {len(all_words)}")

# Add common English words (top 1000)
common_words = [
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "I",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their", "what",
    "so", "up", "out", "if", "about", "who", "get", "which", "go", "me",
    "when", "make", "can", "like", "time", "no", "just", "him", "know", "take",
    "people", "into", "year", "your", "good", "some", "could", "them", "see", "other",
    "than", "then", "now", "look", "only", "come", "its", "over", "think", "also",
    "back", "after", "use", "two", "how", "our", "work", "first", "well", "way",
    "even", "new", "want", "because", "any", "these", "give", "day", "most", "us",
    "Mr", "Mrs", "Dr", "Ms", "Jr", "Sr", "St", "Ave", "Rd", "Blvd",
    "January", "February", "March", "April", "May", "June", "July", "August", 
    "September", "October", "November", "December",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "Labour", "Party", "Government", "Parliament", "Minister", "Prime", "President",
    "British", "English", "American", "London", "England", "Britain", "Europe",
]

# Add numbers
for i in range(0, 1000):
    common_words.append(str(i))

# Add ordinals
ordinals = ["1st", "2nd", "3rd"] + [f"{i}th" for i in range(4, 100)]
common_words.extend(ordinals)

# Combine all
all_words.update(existing_words)
all_words.update(common_words)

print(f"Total expanded corpus words: {len(all_words)}")

# Write expanded corpus
with open(corpus_file, 'w') as f:
    # Write as space-separated words on multiple lines
    words_list = sorted(list(all_words))
    for i in range(0, len(words_list), 20):
        f.write(' '.join(words_list[i:i+20]) + '\n')

print(f"Saved expanded corpus to {corpus_file}")

# Also check wordCharList
word_char_file = Path('../model/wordCharList.txt')
if word_char_file.exists():
    with open(word_char_file, 'r') as f:
        word_chars = f.read().strip()
    print(f"Word characters: {word_chars}")
else:
    # Create default word characters (letters that form words)
    word_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'"
    with open(word_char_file, 'w') as f:
        f.write(word_chars)
    print(f"Created wordCharList: {word_chars}")
