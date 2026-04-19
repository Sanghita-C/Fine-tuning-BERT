import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


KEYBOARD_NEIGHBORS = {
    'a': ['s', 'q', 'z'], 'b': ['v', 'g', 'n'], 'c': ['x', 'd', 'v'],
    'd': ['s', 'e', 'f', 'c'], 'e': ['w', 'r', 'd'], 'f': ['d', 'r', 'g', 'v'],
    'g': ['f', 't', 'h', 'b'], 'h': ['g', 'y', 'j', 'n'], 'i': ['u', 'o', 'k'],
    'j': ['h', 'u', 'k', 'm'], 'k': ['j', 'i', 'l'], 'l': ['k', 'o', 'p'],
    'm': ['n', 'j', 'k'], 'n': ['b', 'h', 'm'], 'o': ['i', 'p', 'l'],
    'p': ['o', 'l'], 'q': ['w', 'a'], 'r': ['e', 't', 'f'],
    's': ['a', 'w', 'd', 'z'], 't': ['r', 'y', 'g'], 'u': ['y', 'i', 'j'],
    'v': ['c', 'f', 'b'], 'w': ['q', 'e', 's'], 'x': ['z', 's', 'c'],
    'y': ['t', 'u', 'h'], 'z': ['a', 's', 'x'],
}


def _introduce_typo(word):
    """Replace a random character with a nearby key on QWERTY keyboard."""
    if len(word) <= 2:
        return word
    idx = random.randint(0, len(word) - 1)
    ch = word[idx].lower()
    if ch in KEYBOARD_NEIGHBORS:
        replacement = random.choice(KEYBOARD_NEIGHBORS[ch])
        if word[idx].isupper():
            replacement = replacement.upper()
        return word[:idx] + replacement + word[idx + 1:]
    return word


def _get_synonym(word):
    """Return a random WordNet synonym for the word, or the word itself."""
    synsets = wordnet.synsets(word)
    synonyms = set()
    for syn in synsets:
        for lemma in syn.lemmas():
            name = lemma.name().replace('_', ' ')
            if name.lower() != word.lower():
                synonyms.add(name)
    if synonyms:
        return random.choice(list(synonyms))
    return word


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    text = example["text"]
    words = word_tokenize(text)
    new_words = []

    for word in words:
        if not word.isalpha():
            new_words.append(word)
            continue

        r = random.random()
        if r < 0.25:
            new_words.append(_get_synonym(word))
        elif r < 0.35:
            new_words.append(_introduce_typo(word))
        else:
            new_words.append(word)

    example["text"] = TreebankWordDetokenizer().detokenize(new_words)

    ##### YOUR CODE ENDS HERE ######

    return example
