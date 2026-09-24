"""SCALE (Shapley-based Counterfactual Attribution for Long-text Editing) - Generating Counterfactuals."""

# Import standard libraries
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Sequence


# Import third-party libraries
import numpy as np
import torch
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# Shared configurations
ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config.json"
DEFAULT_SOURCE = ROOT / "imdb" / "data" / "imdb.csv"
DEFAULT_OUTPUT_DIR = ROOT / "imdb" / "outputs"
EXPERIMENTS = ("imdb", "long_imdb", "stanford_imdb")


# Pipeline configurations
ClassifierConfig = GenerationConfig = PostProcessingConfig = SimpleNamespace

@dataclass
class Config:
    """Configuration for the pipeline."""
    classifier: ClassifierConfig
    generation: GenerationConfig
    post_processing: PostProcessingConfig

def load_config(path: Path | str = DEFAULT_CONFIG, experiment: str = "imdb") -> Config:
    """Load and merge three config sections with experiment overrides."""
    value = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    profile = value["experiments"][experiment]
    settings = {
        name: value[name] | profile.get(name, {})
        for name in ("classifier", "generation", "post_processing")
    }
    return Config(
        classifier=ClassifierConfig(**settings["classifier"]),
        generation=GenerationConfig(**settings["generation"]),
        post_processing=PostProcessingConfig(**settings["post_processing"]),
    )


# Utilities
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ClassifierBackend:
    """One shared tokenizer/model backend for the complete pipeline run."""

    def __init__(
        self,
        model_name: str,
        model_revision: str,
        max_length: int,
        window_stride: int = 128,
        window_batch_size: int = 32,
        long_context_policy: str = "mean_logit_overflow",
        long_context_window_step: int = 256,
    ):
        self.model_name = model_name
        self.model_revision = model_revision
        self.max_length = max_length
        self.window_stride = window_stride
        self.window_batch_size = window_batch_size
        self.long_context_policy = long_context_policy
        self.long_context_window_step = long_context_window_step
        self.device = choose_device()
        print(f"Loading {model_name}@{model_revision} on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=model_revision, use_fast=True,
        )
        if not self.tokenizer.is_fast:
            raise RuntimeError("SCALE requires the pinned fast tokenizer")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, revision=model_revision,
        )
        self.model.to(self.device).eval()
        max_positions = getattr(self.model.config, "max_position_embeddings", None)
        if max_positions is not None and self.max_length > int(max_positions):
            raise ValueError(f"max_length exceeds model capacity ({max_positions})")
        payload_length = self.max_length - int(self.tokenizer.num_special_tokens_to_add(pair=False))
        if payload_length <= 0:
            raise ValueError("classifier max_length leaves no room for text tokens")
        if not 0 <= self.window_stride < payload_length:
            raise ValueError(f"window_stride must be in [0, {payload_length})")
        if self.window_batch_size <= 0:
            raise ValueError("classifier window_batch_size must be positive")
        if self.long_context_policy not in {"mean_logit_overflow", "iflip_majority"}:
            raise ValueError(f"Unknown long-context policy: {self.long_context_policy}")
        if not 0 < self.long_context_window_step < self.max_length:
            raise ValueError("window step must be positive and smaller than max_length")
        if int(self.model.config.num_labels) != 2:
            raise RuntimeError("IMDb requires a binary classifier")
        resolved = getattr(self.model.config, "_commit_hash", None)
        if resolved != model_revision:
            raise RuntimeError(f"Classifier revision mismatch: {resolved} != {model_revision}")

    def is_long(self, text: str) -> bool:
        """Return whether ``text`` needs more than one classifier window."""
        token_ids = self.tokenizer.encode(
            text, add_special_tokens=True, truncation=False, verbose=False,
        )
        return len(token_ids) > self.max_length

    def _iflip_windows(self, text: str) -> list[str]:
        """Reproduce iFlip's encode/slice/decode long-document windows."""

        token_ids = self.tokenizer.encode(
            text, add_special_tokens=True, truncation=False, verbose=False,
        )
        if len(token_ids) <= self.max_length:
            return [text]
        windows = []
        start = 0
        while start < len(token_ids):
            end = min(start + self.max_length, len(token_ids))
            windows.append(self.tokenizer.decode(token_ids[start:end], skip_special_tokens=True))
            if end == len(token_ids):
                break
            start += self.long_context_window_step
        return windows

    @torch.inference_mode()
    def _predict_iflip_majority(self, texts: Sequence[str]) -> np.ndarray:
        """Majority vote (ties go to 0); confidence only ranks within-label edits."""

        flat_windows = []
        owners = []
        for owner, text in enumerate(texts):
            windows = self._iflip_windows(text)
            flat_windows.extend(windows)
            owners.extend([owner] * len(windows))

        flat_probabilities = []
        for start in range(0, len(flat_windows), self.window_batch_size):
            batch = flat_windows[start : start + self.window_batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            flat_probabilities.append(
                F.softmax(self.model(**encoded).logits, dim=-1).detach().cpu().numpy()
            )
        probabilities = np.concatenate(flat_probabilities, axis=0).astype(np.float64, copy=False)
        labels = np.argmax(probabilities, axis=1)
        grouped = [[] for _ in texts]
        grouped_probabilities = [[] for _ in texts]
        confidence_sums = np.zeros(len(texts), dtype=np.float64)
        for owner, label, probability in zip(owners, labels, probabilities):
            grouped[owner].append(int(label))
            grouped_probabilities[owner].append(probability)
            confidence_sums[owner] += float(probability[1])

        pooled = np.empty((len(texts), 2), dtype=np.float64)
        for owner, votes in enumerate(grouped):
            if not votes:
                raise RuntimeError("long-context policy produced no windows")
            if len(votes) == 1:
                pooled[owner] = grouped_probabilities[owner][0]
                continue
            positive_votes = sum(votes)
            negative_votes = len(votes) - positive_votes
            mean_positive = confidence_sums[owner] / len(votes)
            if positive_votes > negative_votes:
                positive_score = 0.5 + 0.5 * mean_positive
            else:
                positive_score = 0.5 * mean_positive
            pooled[owner] = (1.0 - positive_score, positive_score)

        return pooled

    @torch.inference_mode()
    def predict_many(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, int(self.model.config.num_labels)), dtype=np.float32)
        if self.long_context_policy == "iflip_majority":
            return self._predict_iflip_majority(texts)
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            stride=self.window_stride,
            return_overflowing_tokens=True,
            return_tensors="pt",
        )
        sample_mapping = encoded.pop("overflow_to_sample_mapping")
        mapping = sample_mapping.detach().cpu().numpy().astype(np.int64, copy=False)

        # Keep short-input batches intact to preserve the CEval forward path.
        if np.array_equal(mapping, np.arange(len(texts), dtype=np.int64)):
            encoded = encoded.to(self.device)
            return (
                F.softmax(self.model(**encoded).logits, dim=-1).detach().cpu().numpy()
            )

        if mapping.ndim != 1 or len(mapping) == 0:
            raise RuntimeError("tokenizer returned an invalid overflow mapping")
        counts = np.bincount(mapping, minlength=len(texts))
        if len(counts) != len(texts) or np.any(counts == 0):
            raise RuntimeError("tokenizer lost an input while creating windows")
        window_logits = []
        for start in range(0, len(mapping), self.window_batch_size):
            end = start + self.window_batch_size
            model_inputs = {
                name: tensor[start:end].to(self.device)
                for name, tensor in encoded.items()
            }
            window_logits.append(self.model(**model_inputs).logits.detach().cpu().numpy())
        flat_logits = np.concatenate(window_logits, axis=0).astype(np.float64, copy=False)
        pooled_logits = np.zeros((len(texts), flat_logits.shape[1]), dtype=np.float64)
        np.add.at(pooled_logits, mapping, flat_logits)
        pooled_logits /= counts[:, None]
        pooled_logits -= np.max(pooled_logits, axis=1, keepdims=True)
        probabilities = np.exp(pooled_logits)
        probabilities /= np.sum(probabilities, axis=1, keepdims=True)
        return probabilities


def ensure_nltk() -> None:
    import nltk

    for resource, package, required in (
        ("tokenizers/punkt", "punkt", True),
        ("tokenizers/punkt_tab", "punkt_tab", False),
        ("corpora/opinion_lexicon", "opinion_lexicon", True),
        ("corpora/wordnet", "wordnet", True),
        ("corpora/omw-1.4", "omw-1.4", False),
        # Keep both taggers for the existing fallback behavior.
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger", False),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng", False),
    ):
        try:
            nltk.data.find(resource)
        except LookupError:
            downloaded = nltk.download(package, quiet=True)
            if not downloaded and required:
                raise RuntimeError(f"Could not download required NLTK data: {package}")


class ClassifierOracle:
    """Batched, cached probability oracle matching the CEval classifier."""

    def __init__(self, backend: ClassifierBackend, batch_size: int):
        self.backend = backend
        self.batch_size = batch_size
        self.cache: dict[str, tuple[float, ...]] = {}

    def predict_many(self, texts: Sequence[str]) -> np.ndarray:
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            probs = self.backend.predict_many(batch)
            for text, row in zip(batch, probs):
                self.cache[text] = tuple(float(x) for x in row)
        return np.asarray([self.cache[t] for t in texts], dtype=np.float64)

    def predict(self, text: str) -> np.ndarray:
        return self.predict_many([text])[0]

    def label(self, text: str) -> int:
        return int(np.argmax(self.predict(text)))

    def clear_cache(self, keep: Iterable[str] = ()) -> None:
        self.cache = {text: self.cache[text] for text in keep if text in self.cache}


def validate_classifier(oracle: ClassifierOracle) -> None:
    probes = [
        "A wonderful film with excellent acting and a brilliant story.",
        "A terrible film with awful acting and a boring story.",
    ]
    probs = oracle.predict_many(probes)
    labels = np.argmax(probs, axis=1).tolist()
    print("Classifier sanity check:")
    for text, p, label in zip(probes, probs, labels):
        print(f"  label={label} probs={np.round(p, 4).tolist()} | {text}")
    if labels != [1, 0]:
        raise RuntimeError(
            "Unexpected IMDB label mapping. Expected positive probe -> 1 and "
            "negative probe -> 0; refusing to run an invalid experiment."
        )


def split_sentences(text: str) -> list[str]:
    try:
        from nltk.tokenize import sent_tokenize

        parts = sent_tokenize(text)
    except Exception:
        parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p and p.strip()]


def preserve_case(source: str, replacement: str) -> str:
    if source.isupper():
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


CURATED_OPPOSITES = {
    "amazing": ("awful",), "awesome": ("awful",), "beautiful": ("ugly",),
    "best": ("worst",), "brilliant": ("terrible",), "captivating": ("boring",),
    "charming": ("annoying",), "compelling": ("dull",), "delightful": ("dreadful",),
    "enjoy": ("dislike",), "enjoyed": ("disliked",), "excellent": ("terrible",),
    "fantastic": ("awful",), "flawless": ("flawed",), "fun": ("boring",),
    "funny": ("tedious",), "good": ("bad",), "great": ("terrible",),
    "happy": ("unhappy",), "impressive": ("disappointing",), "incredible": ("awful",),
    "interesting": ("boring",), "like": ("dislike",), "liked": ("disliked",),
    "love": ("hate",), "loved": ("hated",), "masterpiece": ("failure",),
    "memorable": ("forgettable",), "moving": ("tedious",), "outstanding": ("awful",),
    "perfect": ("terrible",), "pleasure": ("chore",), "recommend": ("avoid",),
    "satisfying": ("disappointing",), "superb": ("awful",), "terrific": ("terrible",),
    "wonderful": ("awful",),
    "annoying": ("charming",), "atrocious": ("excellent",), "awful": ("wonderful",),
    "bad": ("good",), "boring": ("engaging",), "cheap": ("impressive",),
    "clumsy": ("skillful",), "confusing": ("clear",), "disappointing": ("satisfying",),
    "dislike": ("like",), "disliked": ("liked",), "dreadful": ("delightful",),
    "dull": ("compelling",), "failure": ("success",), "flat": ("engaging",),
    "forgettable": ("memorable",), "flawed": ("flawless",), "hate": ("love",),
    "hated": ("loved",), "horrible": ("excellent",), "lame": ("impressive",),
    "mess": ("success",), "painful": ("enjoyable",), "pathetic": ("admirable",),
    "poor": ("excellent",), "predictable": ("surprising",), "skip": ("recommend",),
    "tedious": ("captivating",), "terrible": ("wonderful",), "ugly": ("beautiful",),
    "unhappy": ("happy",), "waste": ("pleasure",), "weak": ("strong",),
    "wooden": ("natural",), "worst": ("best",), "worthless": ("valuable",),
}

CURATED_POSITIVE = {
    "amazing", "awesome", "beautiful", "best", "brilliant", "captivating",
    "charming", "compelling", "delightful", "enjoy", "enjoyed", "excellent",
    "fantastic", "flawless", "fun", "funny", "good", "great", "happy",
    "impressive", "incredible", "interesting", "like", "liked", "love", "loved",
    "masterpiece", "memorable", "moving", "outstanding", "perfect", "pleasure",
    "recommend", "satisfying", "superb", "terrific", "wonderful",
}
CURATED_NEGATIVE = set(CURATED_OPPOSITES) - CURATED_POSITIVE

CURATED_VERBS = {
    "dislike", "disliked", "disliking", "enjoy", "enjoyed", "enjoying",
    "hate", "hated", "hating", "like", "liked", "liking", "love", "loved",
    "loving", "recommend", "recommended", "recommending", "skip", "skipped",
    "skipping",
}
CURATED_NOUNS = {"failure", "masterpiece", "mess", "pleasure", "waste"}
# Curated adjectives override ambiguous Penn tags such as boring/VBG.
CURATED_ADJECTIVES = (
    set(CURATED_OPPOSITES) - CURATED_VERBS - CURATED_NOUNS
)

TARGET_WORDS = {
    1: {
        "adj": ("excellent", "wonderful", "engaging", "impressive", "memorable"),
        "verb": ("enjoy", "love", "recommend", "admire", "appreciate"),
        "noun": ("success", "delight", "pleasure", "masterpiece", "highlight"),
        "adv": ("beautifully", "skillfully", "wonderfully", "superbly", "perfectly"),
    },
    0: {
        "adj": ("terrible", "awful", "boring", "disappointing", "forgettable"),
        "verb": ("dislike", "hate", "avoid", "regret", "criticize"),
        "noun": ("failure", "mess", "waste", "disaster", "disappointment"),
        "adv": ("poorly", "badly", "awkwardly", "painfully", "terribly"),
    },
}


def load_opinion_words() -> tuple[set[str], set[str]]:
    from nltk.corpus import opinion_lexicon

    pos = {w.lower() for w in opinion_lexicon.positive()}
    neg = {w.lower() for w in opinion_lexicon.negative()}
    # Curated polarity overrides ambiguous opinion-lexicon entries.
    pos.update(CURATED_POSITIVE)
    pos.difference_update(CURATED_NEGATIVE)
    neg.update(CURATED_NEGATIVE)
    neg.difference_update(CURATED_POSITIVE)
    return pos, neg


POS_WORDS: set[str] = set()
NEG_WORDS: set[str] = set()


def polarity(word: str) -> int:
    low = word.lower()
    return int(low in POS_WORDS) - int(low in NEG_WORDS)


def rough_pos(word: str) -> str:
    low = word.lower()
    if low.endswith("ly"):
        return "adv"
    if low.endswith(("ing", "ed", "ize", "ise")):
        return "verb"
    if low.endswith(("tion", "ness", "ment", "ity", "ship", "ure")):
        return "noun"
    return "adj"


@lru_cache(maxsize=20000)
def wordnet_opposites(
    word: str, target_label: int, pos_hint: str | None
) -> tuple[str, ...]:
    from nltk.corpus import wordnet as wn

    want = 1 if target_label == 1 else -1
    candidates = []
    wordnet_pos = {"adj": wn.ADJ, "adv": wn.ADV, "noun": wn.NOUN, "verb": wn.VERB,}.get(pos_hint)
    try:
        for synset in wn.synsets(word.lower(), pos=wordnet_pos):
            for lemma in synset.lemmas():
                for ant in lemma.antonyms():
                    value = ant.name().replace("_", " ")
                    if " " not in value and polarity(value) == want:
                        candidates.append(value)
    except LookupError:
        pass
    return tuple(dict.fromkeys(candidates))


@lru_cache(maxsize=10000)
def wordnet_lemma(word: str, pos_hint: str) -> str:
    """Return a conservative lemma for morphology-preserving substitutions."""
    from nltk.corpus import wordnet as wn

    wordnet_pos = {"adj": wn.ADJ, "adv": wn.ADV, "noun": wn.NOUN, "verb": wn.VERB,}.get(pos_hint)
    try:
        return wn.morphy(word.lower(), wordnet_pos) or word.lower()
    except LookupError:
        return word.lower()


def inflect_like(word: str, penn_tag: str | None, pos_hint: str) -> str:
    """Inflect a one-word candidate to match the source token's coarse form."""
    if not penn_tag:
        return word
    lemma = wordnet_lemma(word, pos_hint)
    if pos_hint == "verb" and penn_tag in {"VBD", "VBN"}:
        if lemma == "regret":
            return "regretted"
        if lemma.endswith("e"):
            return lemma + "d"
        if len(lemma) > 1 and lemma.endswith("y") and lemma[-2] not in "aeiou":
            return lemma[:-1] + "ied"
        return lemma + "ed"
    if pos_hint == "verb" and penn_tag == "VBG":
        if lemma == "regret":
            return "regretting"
        if lemma.endswith("ie"):
            return lemma[:-2] + "ying"
        if lemma.endswith("e") and not lemma.endswith("ee"):
            return lemma[:-1] + "ing"
        return lemma + "ing"
    if pos_hint == "verb" and penn_tag == "VBZ":
        if len(lemma) > 1 and lemma.endswith("y") and lemma[-2] not in "aeiou":
            return lemma[:-1] + "ies"
        if lemma.endswith(("s", "x", "z", "ch", "sh", "o")):
            return lemma + "es"
        return lemma + "s"
    if pos_hint == "noun" and penn_tag in {"NNS", "NNPS"}:
        if len(lemma) > 1 and lemma.endswith("y") and lemma[-2] not in "aeiou":
            return lemma[:-1] + "ies"
        if lemma.endswith(("s", "x", "z", "ch", "sh")):
            return lemma + "es"
        return lemma + "s"
    if pos_hint == "verb" and penn_tag.startswith("VB"):
        return lemma
    if pos_hint == "noun" and penn_tag.startswith("NN"):
        return lemma
    return word


def replacements_for(
    word: str,
    target_label: int,
    variant: int,
    pos_hint: str | None = None,
    penn_tag: str | None = None,
) -> list[str]:
    low = word.lower()
    pos_hint = pos_hint or rough_pos(low)
    curated = list(CURATED_OPPOSITES.get(low, ()))
    curated = [w for w in curated if polarity(w) in (0, 1 if target_label == 1 else -1)]
    contextual = list(wordnet_opposites(low, target_label, pos_hint))
    # Fallback words provide deterministic alternatives with matching morphology.
    pool = curated + contextual + list(TARGET_WORDS[target_label][pos_hint])
    inflected = [inflect_like(candidate, penn_tag, pos_hint) for candidate in pool]
    unique = [w for w in dict.fromkeys(inflected) if w.lower() != low]
    if not unique:
        return []
    offset = variant % len(unique)
    return unique[offset:] + unique[:offset]


WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def penn_to_rough_pos(tag: str) -> str | None:
    return {"RB": "adv", "VB": "verb", "NN": "noun", "JJ": "adj"}.get(tag[:2])


@lru_cache(maxsize=10000)
def has_wordnet_adjective_sense(word: str) -> bool:
    try:
        from nltk.corpus import wordnet as wn

        return bool(wn.synsets(word.lower(), pos=wn.ADJ))
    except LookupError:
        return False


def sentiment_pos_hint(
    token: str,
    tagged_hint: str | None,
    previous_token: str | None = None,
) -> str | None:
    low = token.lower()
    if low in CURATED_ADJECTIVES:
        return "adj"
    if low in CURATED_VERBS:
        return "verb"
    if low in CURATED_NOUNS:
        return "noun"
    previous = (previous_token or "").lower()
    adjective_context = previous in {
        "am", "are", "be", "become", "becomes", "became", "been", "being",
        "extremely", "feel", "feels", "felt", "is", "look", "looks", "quite",
        "rather", "really", "seem", "seems", "seemed", "so", "sound", "sounds",
        "too", "turn", "turns", "turned", "very", "was", "were",
    }
    if (
        low.endswith("ing")
        and low not in CURATED_VERBS
        and (
            has_wordnet_adjective_sense(low)
            or adjective_context
        )
    ):
        return "adj"
    return tagged_hint


def tagged_matches(sentence: str) -> list[tuple[re.Match[str], str | None, str | None]]:
    matches = list(WORD_RE.finditer(sentence))
    if not matches:
        return []
    try:
        import nltk

        tags = nltk.pos_tag([match.group(0) for match in matches])
        tagged = []
        for idx, (match, (_, tag)) in enumerate(zip(matches, tags)):
            previous = matches[idx - 1].group(0) if idx else None
            tagged.append(
                (match, sentiment_pos_hint(match.group(0), penn_to_rough_pos(tag), previous), tag)
            )
        return tagged
    except Exception:
        return [
            (
                match,
                sentiment_pos_hint(
                    match.group(0),
                    rough_pos(match.group(0)),
                    matches[idx - 1].group(0) if idx else None,
                ),
                None,
            )
            for idx, match in enumerate(matches)
        ]


def neutral_surrogate(sentence: str) -> str:
    """Deterministic, length-preserving approximation to neutral replacement."""
    neutral_by_pos = {"adj": "ordinary", "verb": "regard", "noun": "aspect", "adv": "generally"}
    pieces = []
    cursor = 0
    for match, pos_hint, penn_tag in tagged_matches(sentence):
        pieces.append(sentence[cursor : match.start()])
        token = match.group(0)
        replacement = token
        if pos_hint is not None and polarity(token) != 0:
            replacement = preserve_case(
                token,
                inflect_like(neutral_by_pos[pos_hint], penn_tag, pos_hint),
            )
        pieces.append(replacement)
        cursor = match.end()
    pieces.append(sentence[cursor:])
    return "".join(pieces)


def build_document(sentences: Sequence[str], originals: Sequence[str], coalition: frozenset[int]) -> str:
    return " ".join(originals[i] if i in coalition else sentences[i] for i in range(len(originals)))


def shapley_attribution(
    original_sentences: Sequence[str],
    original_label: int,
    oracle: ClassifierOracle,
    permutations: int,
    seed: int,
    neutral_sentences: Sequence[str] | None = None,
    max_evaluations: int | None = None,
) -> np.ndarray:
    """Batched permutation Shapley; ``permutations`` includes reverse pairs."""
    n = len(original_sentences)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    neutral = (
        list(neutral_sentences)
        if neutral_sentences is not None
        else [neutral_surrogate(s) for s in original_sentences]
    )
    if len(neutral) != n:
        raise ValueError(f"Expected {n} neutral surrogates, received {len(neutral)}")
    rng = random.Random(seed)
    total = max(2, permutations)
    if total % 2:
        total += 1
    if max_evaluations is not None:
        if max_evaluations <= 0:
            raise ValueError("max_evaluations must be positive")
        # Each path adds at most n coalitions, plus the two endpoints.  Keep at
        # least one paired forward/reverse sample even for extremely long text.
        allowed = max(2, (max_evaluations - 2) // max(1, n))
        if allowed % 2:
            allowed -= 1
        total = min(total, max(2, allowed))
    sampled = []
    base = list(range(n))
    for _ in range(total // 2):
        perm = base[:]
        rng.shuffle(perm)
        sampled.append(tuple(perm))
        sampled.append(tuple(reversed(perm)))

    coalition_order = dict()
    coalition_order[frozenset()] = None
    coalition_order[frozenset(base)] = None
    for perm in sampled:
        prefix = set()
        coalition_order[frozenset(prefix)] = None
        for idx in perm:
            prefix.add(idx)
            coalition_order[frozenset(prefix)] = None

    coalitions = list(coalition_order)
    if max_evaluations is None:
        docs = [build_document(neutral, original_sentences, coalition) for coalition in coalitions]
        probs = oracle.predict_many(docs)[:, original_label]
        values = {coalition: float(p) for coalition, p in zip(coalitions, probs)}
    else:
        # Long documents make materializing and caching every full-document
        # coalition prohibitively expensive.  Unique coalitions need only one
        # score, so stream them directly through the shared backend.
        values = {}
        for start in range(0, len(coalitions), oracle.batch_size):
            batch_coalitions = coalitions[start : start + oracle.batch_size]
            docs = [
                build_document(neutral, original_sentences, coalition)
                for coalition in batch_coalitions
            ]
            probs = oracle.backend.predict_many(docs)[:, original_label]
            values.update(
                (coalition, float(probability))
                for coalition, probability in zip(batch_coalitions, probs)
            )

    phi = np.zeros(n, dtype=np.float64)
    for perm in sampled:
        prefix = frozenset()
        prev = values[prefix]
        for idx in perm:
            next_prefix = prefix | {idx}
            current = values[next_prefix]
            phi[idx] += current - prev
            prefix = next_prefix
            prev = current
    phi /= len(sampled)
    return phi


def select_top_sentences(
    phi: np.ndarray, tau: float, min_k: int, max_k: int
) -> list[int]:
    """Select sentences that positively support the current prediction."""
    if len(phi) == 0:
        return []
    positive = np.maximum(phi, 0.0)
    if float(positive.sum()) > 1e-10:
        order = np.argsort(-positive)
        mass = positive
    else:
        order = np.argsort(-np.abs(phi))
        mass = np.abs(phi)
    total = float(mass.sum()) + 1e-12
    chosen = []
    covered = 0.0
    for idx in order:
        if mass[idx] <= 0 and chosen:
            break
        chosen.append(int(idx))
        covered += float(mass[idx])
        if (covered / total >= tau and len(chosen) >= min_k) or len(chosen) >= max_k:
            break
    return chosen or [int(order[0])]


def replace_sentence_sentiment(
    sentence: str,
    source_label: int,
    target_label: int,
    variant: int,
    max_changes: int,
) -> str:
    source_polarity = 1 if source_label == 1 else -1
    pieces = []
    cursor = 0
    changed = 0
    used_replacements = set()
    for match, pos_hint, penn_tag in tagged_matches(sentence):
        pieces.append(sentence[cursor : match.start()])
        token = match.group(0)
        replacement = token
        if (
            pos_hint is not None
            and changed < max_changes
            and polarity(token) == source_polarity
        ):
            options = replacements_for(
                token,
                target_label,
                variant + changed,
                pos_hint=pos_hint,
                penn_tag=penn_tag,
            )
            if options:
                chosen = next(
                    (item for item in options if item.lower() not in used_replacements),
                    options[0],
                )
                replacement = preserve_case(token, chosen)
                used_replacements.add(chosen.lower())
                changed += 1
        pieces.append(replacement)
        cursor = match.end()
    pieces.append(sentence[cursor:])
    return "".join(pieces)


def local_candidate_pool(
    sentences: Sequence[str],
    ranked_indices: Sequence[int],
    source_label: int,
    target_label: int,
    variants: int,
) -> list[str]:
    candidates = []
    max_level = max(1, len(ranked_indices))
    for level in range(1, max_level + 1):
        active = ranked_indices[:level]
        for variant in range(variants):
            edited = list(sentences)
            for idx in active:
                edited[idx] = replace_sentence_sentiment(
                    edited[idx], source_label, target_label, variant, max_changes=level + 1
                )
            candidate = " ".join(edited)
            if candidate != " ".join(sentences):
                candidates.append(candidate)
    return list(dict.fromkeys(candidates))


def token_distance_fast(a: str, b: str) -> int:
    """Lightweight word/punctuation Levenshtein used only inside search."""
    tokenize = lambda s: re.findall(r"\w+|[^\w\s]", s, flags=re.UNICODE)
    return int(Levenshtein.distance(tokenize(a), tokenize(b)))


def editable_occurrences(
    sentences: Sequence[str],
    priority: Sequence[int],
    source_label: int,
) -> list[tuple[int, int, int, str, str, str | None]]:
    source_polarity = 1 if source_label == 1 else -1
    found = []
    for sent_idx in priority:
        for match, pos_hint, penn_tag in tagged_matches(sentences[sent_idx]):
            token = match.group(0)
            if pos_hint is not None and polarity(token) == source_polarity:
                found.append((sent_idx, match.start(), match.end(), token, pos_hint, penn_tag))
    return found


def replace_occurrence(
    sentences: Sequence[str],
    occurrence: tuple[int, int, int, str, str, str | None],
    replacement: str,
) -> list[str]:
    sent_idx, start, end, token, _, _ = occurrence
    edited = list(sentences)
    edited[sent_idx] = (
        edited[sent_idx][:start] + preserve_case(token, replacement) + edited[sent_idx][end:]
    )
    return edited


def greedy_verified_candidates(
    original_sentences: Sequence[str],
    top_indices: Sequence[int],
    source_label: int,
    target_label: int,
    oracle: ClassifierOracle,
    cfg: GenerationConfig,
    seed: int,
) -> list[str]:
    """Classifier-guided lexical search; returns only verified label flips."""
    priority = list(dict.fromkeys(int(index) for index in top_indices))
    accepted = []
    attempts = max(cfg.diversity_size * cfg.greedy_attempt_multiplier, cfg.greedy_min_attempts)
    for run in range(attempts):
        if len(accepted) >= cfg.diversity_size:
            break
        current = list(original_sentences)
        rng = random.Random(seed + cfg.greedy_seed_stride * run)
        for edit_no in range(cfg.greedy_max_edits):
            current_text = " ".join(current)
            if oracle.label(current_text) == target_label:
                if current_text not in accepted:
                    accepted.append(current_text)
                break
            occurrences = editable_occurrences(current, priority, source_label)
            if not occurrences:
                break
            head = occurrences[: cfg.greedy_token_budget]
            if run:
                offset = run % len(head)
                head = head[offset:] + head[:offset]
            candidate_sentences = []
            for occ_idx, occurrence in enumerate(head):
                options = replacements_for(
                    occurrence[3],
                    target_label,
                    run + occ_idx + edit_no,
                    pos_hint=occurrence[4],
                    penn_tag=occurrence[5],
                )
                for replacement in options[: cfg.greedy_replacements_per_occurrence]:
                    candidate_sentences.append(replace_occurrence(current, occurrence, replacement))
            if not candidate_sentences:
                break
            candidate_texts = [" ".join(parts) for parts in candidate_sentences]
            probs = oracle.predict_many(candidate_texts)[:, target_label]
            base = float(oracle.predict(current_text)[target_label])
            # Target probability is primary; a tiny seed jitter avoids selecting
            # the same path for every diversity run.
            jitter = (
                np.asarray([rng.random() for _ in candidate_texts]) * cfg.greedy_jitter_scale
            )
            scores = probs + jitter
            best = int(np.argmax(scores))
            if float(probs[best]) <= base + cfg.greedy_min_improvement:
                break
            current = candidate_sentences[best]
        final_text = " ".join(current)
        if oracle.label(final_text) == target_label and final_text not in accepted:
            accepted.append(final_text)
    return accepted


def select_diverse_flips(
    original: str,
    candidates: Sequence[str],
    target_label: int,
    oracle: ClassifierOracle,
    cfg: GenerationConfig,
) -> list[str]:
    unique = [c for c in dict.fromkeys(candidates) if c and c != original]
    if not unique:
        return []
    probs = oracle.predict_many(unique)
    flips = [c for c, p in zip(unique, probs) if int(np.argmax(p)) == target_label]
    if not flips:
        return []
    # Primary output: minimal CEval-like token distance, then strongest target p.
    flip_probs = {c: float(oracle.predict(c)[target_label]) for c in flips}
    orig_dist = {c: token_distance_fast(original, c) for c in flips}
    first = min(flips, key=lambda c: (orig_dist[c], -flip_probs[c], c))
    selected = [first]
    remaining = [c for c in flips if c != first]
    while remaining and len(selected) < cfg.diversity_size:
        # Prefer lexical separation from existing CFs without permitting an
        # unbounded departure from the original document.
        def score(candidate: str) -> tuple[float, float, str]:
            diversity = min(token_distance_fast(candidate, prior) for prior in selected)
            utility = (
                diversity - cfg.diversity_original_distance_weight * orig_dist[candidate]
                + cfg.diversity_target_probability_weight * flip_probs[candidate]
            )
            return (utility, flip_probs[candidate], candidate)

        choice = max(remaining, key=score)
        selected.append(choice)
        remaining.remove(choice)
    return selected


def run_one(
    doc_id: int,
    document: str,
    cfg: GenerationConfig,
    oracle: ClassifierOracle,
) -> list[str]:
    original_probs = oracle.predict(document)
    original_label = int(np.argmax(original_probs))
    target_label = 1 - original_label
    sentences = split_sentences(document)
    neutral_sentences = [neutral_surrogate(sentence) for sentence in sentences]
    long_context = oracle.backend.is_long(document) or oracle.backend.is_long(
        " ".join(neutral_sentences)
    )
    phi = shapley_attribution(
        sentences,
        original_label,
        oracle,
        cfg.shapley_permutations,
        cfg.seed + doc_id,
        neutral_sentences=neutral_sentences,
        max_evaluations=(
            int(cfg.long_context_max_shapley_evaluations) if long_context else None
        ),
    )
    top_indices = select_top_sentences(
        phi, cfg.shapley_tau, cfg.min_top_sentences, cfg.max_top_sentences
    )
    candidates = local_candidate_pool(
        sentences,
        top_indices,
        original_label,
        target_label,
        cfg.local_variants,
    )

    selected = select_diverse_flips(document, candidates, target_label, oracle, cfg)
    # Expand in attribution order before trying greedy completion.
    if len(selected) < cfg.diversity_size and len(top_indices) < cfg.max_top_sentences:
        expanded = select_top_sentences(
            phi,
            tau=1.0,
            min_k=cfg.max_top_sentences,
            max_k=cfg.max_top_sentences,
        )
        if len(expanded) > len(top_indices):
            top_indices = expanded
            candidates.extend(
                local_candidate_pool(
                    sentences,
                    top_indices,
                    original_label,
                    target_label,
                    cfg.local_variants,
                )
            )
            selected = select_diverse_flips(document, candidates, target_label, oracle, cfg)
    if len(selected) < cfg.diversity_size:
        candidates.extend(
            greedy_verified_candidates(
                sentences,
                top_indices,
                original_label,
                target_label,
                oracle,
                cfg,
                seed=cfg.seed + doc_id,
            )
        )
        selected = select_diverse_flips(document, candidates, target_label, oracle, cfg)
    oracle.clear_cache(keep=[document, *selected])
    return selected


# Post-processing phase: confidence-constrained search and selection


# Keep pair order: reversing this map resolves duplicate keys by the last pair.
POLARITY_PAIRS: tuple[tuple[str, str], ...] = (
    ("amazing", "awful"), ("awesome", "terrible"), ("beautiful", "ugly"), ("best", "worst"),
    ("brilliant", "dreadful"), ("captivating", "boring"), ("charming", "annoying"),
    ("clear", "confusing"), ("compelling", "dull"), ("delightful", "dreadful"),
    ("enjoy", "dislike"), ("enjoyed", "disliked"), ("enjoyable", "painful"),
    ("excellent", "terrible"), ("fantastic", "awful"), ("flawless", "flawed"),
    ("fun", "boring"), ("funny", "tedious"), ("good", "bad"), ("great", "terrible"),
    ("happy", "unhappy"), ("impressive", "disappointing"), ("incredible", "awful"),
    ("interesting", "boring"), ("like", "dislike"), ("liked", "disliked"), ("love", "hate"),
    ("loved", "hated"), ("masterpiece", "failure"), ("memorable", "forgettable"),
    ("natural", "wooden"), ("outstanding", "awful"), ("perfect", "terrible"),
    ("pleasure", "chore"), ("recommend", "avoid"), ("recommended", "avoided"),
    ("satisfying", "disappointing"), ("skillful", "clumsy"), ("strong", "weak"),
    ("success", "failure"), ("superb", "awful"), ("surprising", "predictable"),
    ("valuable", "worthless"), ("wonderful", "terrible"),
)


SHORT_CLOSURES: dict[int, tuple[str, ...]] = {
    1: (
        "Overall, this is an excellent film that I strongly recommend.",
        "Overall, I found this movie genuinely enjoyable and worth recommending.",
        "In summary, this was a compelling film that I thoroughly enjoyed.",
    ),
    0: (
        "Overall, this is a terrible film that I cannot recommend.",
        "Overall, I found this movie deeply disappointing and not worth recommending.",
        "In summary, this was a tedious film that I thoroughly disliked.",
    ),
}


STRONG_VERDICTS: dict[int, tuple[str, ...]] = {
    1: (
        "Overall, I thought this was an excellent, engaging, and memorable film, and I strongly recommend it.",
        "My final verdict is very positive: the movie is wonderful, compelling, and genuinely enjoyable from beginning to end.",
        "Taken as a whole, this is an outstanding and satisfying film with a strong story, impressive performances, and real emotional impact.",
        "I thoroughly enjoyed the film; it is beautifully made, consistently engaging, and absolutely worth watching.",
    ),
    0: (
        "Overall, I thought this was a terrible, boring, and forgettable film, and I cannot recommend it.",
        "My final verdict is very negative: the movie is awful, tedious, and deeply disappointing from beginning to end.",
        "Taken as a whole, this is a dreadful and unsatisfying film with a weak story, poor performances, and little emotional impact.",
        "I thoroughly disliked the film; it is badly made, consistently boring, and simply not worth watching.",
    ),
}


# Generic last-resort rewrites; these are part of the fixed candidate pool.
FULL_REVIEW_FALLBACKS: dict[int, tuple[str, ...]] = {
    1: (
        "I found this film genuinely excellent from beginning to end. The story is clear, engaging, and well paced, while the performances give the material warmth and energy. The direction keeps each scene focused, and the production supports the characters without becoming distracting. Even the quieter moments feel purposeful and memorable. Most importantly, the movie is consistently enjoyable and leaves a strong positive impression. I would gladly watch it again, and I strongly recommend it to anyone looking for a thoughtful, entertaining film.",
        "This is a wonderful and rewarding movie. Its story develops with confidence, the characters remain compelling, and the acting is convincing throughout. I especially appreciated the film's careful pacing, expressive direction, and satisfying emotional arc. The details work together naturally, so the experience feels polished rather than forced. By the end, I was impressed by how engaging and memorable it had been. Overall, this is an outstanding film that deserves an enthusiastic recommendation.",
        "From its opening moments to its conclusion, this film offers an enjoyable and well-crafted experience. The narrative is coherent, the performances are strong, and the direction finds an effective balance between energy and restraint. Several scenes are especially moving, yet the movie never loses sight of its characters or central ideas. The result is compelling, satisfying, and easy to appreciate. I came away very positive about the film and would confidently recommend it to other viewers.",
    ),
    0: (
        "I found this film deeply disappointing from beginning to end. The story is confused, tedious, and poorly paced, while the performances give the material little energy or credibility. The direction lets too many scenes drag, and the production often distracts from the characters. Even moments that should matter feel empty and forgettable. Most importantly, the movie is consistently unpleasant and leaves a strongly negative impression. I would not watch it again, and I cannot recommend it to anyone looking for a worthwhile film.",
        "This is an awful and unrewarding movie. Its story develops clumsily, the characters remain dull, and the acting is unconvincing throughout. I was especially frustrated by the weak pacing, awkward direction, and unsatisfying emotional arc. The details rarely work together, so the experience feels careless rather than polished. By the end, I was disappointed by how boring and forgettable it had been. Overall, this is a terrible film that I strongly advise viewers to avoid.",
        "From its opening moments to its conclusion, this film offers a tedious and poorly crafted experience. The narrative is incoherent, the performances are weak, and the direction never finds an effective balance or purpose. Several scenes are painfully dull, and the movie repeatedly loses sight of its characters and central ideas. The result is boring, frustrating, and difficult to appreciate. I came away very negative about the film and would not recommend it to other viewers.",
    ),
}


# Representing a row in the Source CSV file
@dataclass(frozen=True)
class SourceRow:
    doc_id: int
    orig_text: str

def load_source_csv(path: Path) -> tuple[SourceRow, ...]:
    """Read only ``doc_id`` and ``orig_text``; never consume reference CFs."""
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = [column.strip() for column in next(reader)]
        if "orig_text" not in header:
            raise ValueError("source CSV requires an orig_text column")
        text_index = header.index("orig_text")
        id_index = header.index("doc_id") if "doc_id" in header else None
        for row in reader:
            if not row:
                continue
            expected_id = len(rows)
            raw_id = expected_id if id_index is None else float(row[id_index])
            if not math.isfinite(raw_id) or raw_id != expected_id:
                raise ValueError("source doc_id must be contiguous and ordered from 0")
            text = row[text_index]
            if not text.strip():
                raise ValueError(f"empty orig_text at doc_id={expected_id}")
            rows.append(SourceRow(expected_id, text))
    return tuple(rows)


class CevalTokenDistance:
    """Exact Levenshtein over CEval's blank-English spaCy tokens."""

    def __init__(self) -> None:
        from spacy.lang.en import English
        self._tokenizer = English().tokenizer
        self._tokens: dict[str, tuple[str, ...]] = {}
        self._distances: dict[tuple[str, str], int] = {}

    def tokens(self, text: str) -> tuple[str, ...]:
        if text not in self._tokens:
            self._tokens[text] = tuple(token.text for token in self._tokenizer(text))
        return self._tokens[text]

    def __call__(self, first: str, second: str) -> int:
        key = (first, second)
        reverse = (second, first)
        if key in self._distances:
            return self._distances[key]
        if reverse in self._distances:
            return self._distances[reverse]
        value = int(Levenshtein.distance(self.tokens(first), self.tokens(second)))
        self._distances[key] = value
        return value

    def clear_cache(self) -> None:
        """Release per-document token and distance caches."""
        self._tokens.clear()
        self._distances.clear()


class LocalSentimentConsistency:
    """VADER guard used when choosing the primary counterfactual."""

    def __init__(self, margin: float) -> None:
        import nltk
        from nltk.sentiment import SentimentIntensityAnalyzer
        try:
            nltk.data.find("sentiment/vader_lexicon/vader_lexicon.txt")
        except LookupError:
            if not nltk.download("vader_lexicon", quiet=True):
                raise RuntimeError("could not download the VADER lexicon")
        self._analyzer = SentimentIntensityAnalyzer()
        self.margin = margin

    def is_consistent(self, text: str, target_label: int) -> bool:
        compound = float(self._analyzer.polarity_scores(text)["compound"])
        return (compound if target_label == 1 else -compound) >= self.margin


@dataclass(frozen=True)
class Proposal:
    text: str
    closure_count: int | None = None
    placement_preference: int | None = None


@dataclass(frozen=True)
class ScoredCandidate:
    candidate_id: str
    text: str
    probabilities: tuple[float, float]
    predicted_label: int
    target_probability: float


class DocumentAudit:
    """Minimal registry for stable tie-breaking and selection metadata."""

    def __init__(self, doc_id: int) -> None:
        self.doc_id = doc_id
        self._text_to_id: dict[str, str] = {}
        self._metadata: dict[str, dict[str, Any]] = {}
        self.sentiment: dict[str, bool] = {}
        self.query_count = 0

    def register(self, proposal: Proposal) -> str:
        text = proposal.text
        candidate_id = self._text_to_id.get(text)
        if candidate_id is None:
            candidate_id = f"d{self.doc_id:03d}-c{len(self._text_to_id):05d}"
            self._text_to_id[text] = candidate_id
            self._metadata[candidate_id] = {}
        metadata = self._metadata[candidate_id]
        if proposal.closure_count is not None:
            metadata["closure_count"] = max(
                int(metadata.get("closure_count", 0)), proposal.closure_count
            )
        if proposal.placement_preference is not None:
            metadata["placement_preference"] = proposal.placement_preference
        return candidate_id

    def metadata(self, candidate_id: str) -> dict[str, Any]:
        return self._metadata[candidate_id]


class TargetClassifier:
    """Cache search scores, but recheck final outputs with fresh model calls."""

    def __init__(
        self,
        batch_size: int,
        backend: ClassifierBackend,
    ) -> None:
        self.batch_size = batch_size
        self.backend = backend
        self._cache: dict[str, tuple[float, float]] = {}

    def begin_document(self) -> None:
        self._cache.clear()

    def _forward(self, texts: Sequence[str]) -> list[tuple[float, float]]:
        array = self.backend.predict_many(texts)
        rows = [tuple(float(value) for value in row) for row in array]
        if any(len(row) != 2 or not all(math.isfinite(x) for x in row) for row in rows):
            raise RuntimeError("classifier returned invalid probabilities")
        return rows

    def score(
        self,
        proposals: Sequence[Proposal],
        *,
        target_label: int,
        audit: DocumentAudit,
        force_forward: bool = False,
    ) -> list[ScoredCandidate]:
        candidate_ids = [audit.register(proposal) for proposal in proposals]
        texts = [proposal.text for proposal in proposals]
        forward_positions = [
            index
            for index, text in enumerate(texts)
            if force_forward or text not in self._cache
        ]
        forward_results = {}
        for start in range(0, len(forward_positions), self.batch_size):
            positions = forward_positions[start : start + self.batch_size]
            batch_texts = [texts[index] for index in positions]
            probabilities = self._forward(batch_texts)
            for index, probs in zip(positions, probabilities):
                forward_results[index] = probs
                if not force_forward:
                    self._cache[texts[index]] = probs
        scored = []
        for index, (proposal, candidate_id) in enumerate(zip(proposals, candidate_ids)):
            probs = (
                forward_results[index] if index in forward_results else self._cache[proposal.text]
            )
            scored.append(
                ScoredCandidate(
                    candidate_id, proposal.text, probs,
                    int(probs[1] > probs[0]), float(probs[target_label]),
                )
            )
        audit.query_count += len(proposals)
        return scored


def lexical_map(target_label: int) -> dict[str, str]:
    if target_label == 1:
        return {negative: positive for positive, negative in POLARITY_PAIRS}
    return {positive: negative for positive, negative in POLARITY_PAIRS}


def lexical_proposals(
    parent: ScoredCandidate,
    target_label: int,
    *,
    audit: DocumentAudit,
    limit: int,
) -> list[Proposal]:
    replacements = lexical_map(target_label)
    options = []
    for match in WORD_RE.finditer(parent.text):
        token = match.group(0)
        replacement = replacements.get(token.lower())
        if replacement is None:
            continue
        edited = (
            parent.text[: match.start()] + preserve_case(token, replacement)
            + parent.text[match.end() :]
        )
        options.append(Proposal(edited, candidate_closure_count(parent, audit)))
        if len(options) >= limit:
            break
    return options


def global_opinion_inversion_proposals(
    parents: Sequence[ScoredCandidate],
    target_label: int,
    audit: DocumentAudit,
) -> list[Proposal]:
    """Invert every remaining source-polarity cue in each parent."""

    replacements = lexical_map(target_label)
    proposals = []
    for parent in parents:
        edited = WORD_RE.sub(
            lambda m: preserve_case(m[0], replacements.get(m[0].lower(), m[0])),
            parent.text,
        )
        if edited != parent.text:
            proposals.append(Proposal(edited, candidate_closure_count(parent, audit)))
    return proposals


def candidate_closure_count(candidate: ScoredCandidate, audit: DocumentAudit) -> int:
    return int(audit.metadata(candidate.candidate_id).get("closure_count", 0))


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    start = 0
    for match in re.finditer(r"(?<=[.!?])(?:[\"')\]]*)\s+", text):
        end = match.start()
        if text[start:end].strip():
            spans.append((start, end))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def add_sentence(text: str, sentence: str, *, placement: str, position: int | None = None) -> str:
    sentence = sentence.strip()
    if placement == "ending":
        return text.rstrip() + " " + sentence
    if placement == "beginning":
        return sentence + " " + text.lstrip()
    spans = sentence_spans(text)
    if placement == "insert" and position is not None:
        if position <= 0:
            return sentence + " " + text.lstrip()
        if position >= len(spans):
            return text.rstrip() + " " + sentence
        offset = spans[position][0]
        return text[:offset].rstrip() + " " + sentence + " " + text[offset:].lstrip()
    raise ValueError(f"unsupported sentence placement: {placement}")


def ending_closure_proposals(
    parents: Sequence[ScoredCandidate],
    target_label: int,
    audit: DocumentAudit,
    *,
    strong: bool = False,
) -> list[Proposal]:
    templates = STRONG_VERDICTS[target_label] if strong else SHORT_CLOSURES[target_label]
    return [
        Proposal(add_sentence(parent.text, sentence, placement="ending"), 1, 0)
        for parent in parents if candidate_closure_count(parent, audit) == 0
        for sentence in templates
    ]


def verdict_slot_proposals(
    parents: Sequence[ScoredCandidate],
    target_label: int,
    audit: DocumentAudit,
    *,
    slot_limit: int,
) -> list[Proposal]:
    proposals = []
    for parent in parents:
        if candidate_closure_count(parent, audit) != 0:
            continue
        spans = sentence_spans(parent.text)
        # Ending comes first and wins placement ties.
        placements = [("ending", None, 0), ("beginning", None, 1)]
        placements.extend(
            ("insert", position, 2 + position)
            for position in range(min(len(spans) + 1, slot_limit))
        )
        for sentence in STRONG_VERDICTS[target_label]:
            for placement, position, preference in placements:
                edited = add_sentence(
                    parent.text, sentence, placement=placement, position=position,
                )
                proposals.append(Proposal(edited, 1, preference))
    return proposals


def progressive_verdict_proposals(
    parents: Sequence[ScoredCandidate],
    target_label: int,
    audit: DocumentAudit,
    depth: int,
) -> list[Proposal]:
    proposals = []
    templates = STRONG_VERDICTS[target_label]
    for parent_index, parent in enumerate(parents):
        prior_count = candidate_closure_count(parent, audit)
        sentence = templates[(parent_index + depth) % len(templates)]
        for placement, preference in (("ending", 0), ("beginning", 1)):
            edited = add_sentence(parent.text, sentence, placement=placement)
            proposals.append(Proposal(edited, prior_count + 1, preference))
    return proposals


def combined_distinct_verdict_proposals(
    parents: Sequence[ScoredCandidate],
    target_label: int,
    audit: DocumentAudit,
) -> list[Proposal]:
    """Add two non-repeated strong conclusions, one visible at each edge."""

    templates = STRONG_VERDICTS[target_label]
    proposals = []
    for parent in parents:
        if candidate_closure_count(parent, audit) != 0:
            continue
        for index, sentence in enumerate(templates):
            beginning = add_sentence(parent.text, sentence, placement="beginning")
            ending = templates[(index + 1) % len(templates)]
            combined = add_sentence(beginning, ending, placement="ending")
            proposals.append(Proposal(combined, 2, 1))
    return proposals


def _nearest_sentence_boundary(text: str, target_offset: int) -> int:
    """Return a stable sentence boundary near a tokenizer-derived anchor."""

    spans = sentence_spans(text)
    boundaries = [start for start, _ in spans[1:]]
    if boundaries:
        return min(boundaries, key=lambda value: (abs(value - target_offset), value))
    offset = min(max(0, target_offset), len(text))
    while offset < len(text) and offset > 0 and not text[offset - 1].isspace():
        offset += 1
    return min(offset, len(text))


def _window_pair_anchor_offsets(
    text: str,
    backend: ClassifierBackend,
    *,
    phase: float,
) -> list[int]:
    """Locate edits in overlaps that jointly affect adjacent window pairs."""

    if not 0.0 < phase < 1.0:
        raise ValueError("window-repair phase must lie strictly between 0 and 1")
    tokenized = backend.tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False,
    )
    offsets = tokenized.get("offset_mapping")
    payload_token_count = len(tokenized["input_ids"])
    if payload_token_count == 0:
        return []
    special_token_count = int(backend.tokenizer.num_special_tokens_to_add(pair=False))
    total_token_count = payload_token_count + special_token_count
    overlap = backend.max_length - backend.long_context_window_step
    if overlap <= 0:
        raise ValueError("window-aware repair requires window step smaller than window size")
    first_anchor = backend.long_context_window_step + int(round(overlap * phase))
    token_anchors = list(
        range(first_anchor, payload_token_count, 2 * backend.long_context_window_step)
    )

    # Pairwise overlap anchors cover windows (0, 1), (2, 3), ... .  When the
    # document has an odd number of windows, add one anchor inside the final
    # unpaired window so its vote is not ignored.
    if total_token_count <= backend.max_length:
        window_count = 1
    else:
        window_count = 1 + math.ceil(
            (total_token_count - backend.max_length) / backend.long_context_window_step
        )
    if window_count % 2 == 1:
        final_start = (window_count - 1) * backend.long_context_window_step
        final_width = max(1, total_token_count - final_start)
        final_anchor = final_start + int(round(final_width * phase))
        # Payload indices omit the leading special token used by BERT.
        final_anchor -= min(1, special_token_count)
        token_anchors.append(min(payload_token_count - 1, max(0, final_anchor)))
    if not token_anchors:
        token_anchors = [min(payload_token_count - 1, first_anchor)]

    char_anchors = []
    for token_index in token_anchors:
        if offsets is not None and token_index < len(offsets):
            target_offset = int(offsets[token_index][0])
        else:
            target_offset = int(round(len(text) * token_index / payload_token_count))
        char_anchors.append(_nearest_sentence_boundary(text, target_offset))
    return list(dict.fromkeys(char_anchors))


def distributed_window_verdict_proposals(
    parents: Sequence[ScoredCandidate],
    target_label: int,
    *,
    backend: ClassifierBackend,
    copies_per_anchor: int,
    phase_count: int,
) -> list[Proposal]:
    """Insert verdicts in window overlaps; re-score because edits shift windows."""

    if copies_per_anchor <= 0:
        raise ValueError("copies_per_anchor must be positive")
    if phase_count <= 0:
        raise ValueError("phase_count must be positive")
    templates = STRONG_VERDICTS[target_label]
    proposals = []
    phases = [(index + 1) / (phase_count + 1) for index in range(phase_count)]
    for parent_index, parent in enumerate(parents):
        for phase_index, phase in enumerate(phases):
            anchors = _window_pair_anchor_offsets(parent.text, backend, phase=phase)
            if not anchors:
                continue
            insertions = []
            for anchor_index, offset in enumerate(anchors):
                sentences = [
                    templates[
                        (parent_index + phase_index + anchor_index + copy_index) % len(templates)
                    ]
                    for copy_index in range(copies_per_anchor)
                ]
                insertions.append((offset, " ".join(sentences)))
            edited = parent.text
            for offset, block in sorted(insertions, reverse=True):
                edited = (
                    edited[:offset].rstrip() + " " + block + " " + edited[offset:].lstrip()
                )
            proposals.append(
                Proposal(
                    text=edited,
                    closure_count=len(anchors) * copies_per_anchor,
                    placement_preference=phase_index,
                )
            )
    return proposals


def full_review_proposals(target_label: int) -> list[Proposal]:
    return [Proposal(text, 0, 0) for text in FULL_REVIEW_FALLBACKS[target_label]]


def deduplicate_proposals(
    proposals: Iterable[Proposal],
    seen_texts: set[str],
) -> list[Proposal]:
    result = []
    for proposal in proposals:
        if proposal.text not in seen_texts:
            seen_texts.add(proposal.text)
            result.append(proposal)
    return result


def meets_target_threshold(candidate: ScoredCandidate, config: PostProcessingConfig, target_label: int) -> bool:
    return (
        candidate.predicted_label == target_label
        and candidate.target_probability >= config.target_probability_threshold
    )


def primary_is_eligible(
    candidate: ScoredCandidate,
    audit: DocumentAudit,
    config: PostProcessingConfig,
) -> bool:
    return (
        not config.require_sentiment_consistency
        or audit.sentiment.get(candidate.candidate_id) is True
    )


def choose_outputs(
    original: str,
    accepted_candidates: Sequence[ScoredCandidate],
    *,
    audit: DocumentAudit,
    distance: CevalTokenDistance,
    config: PostProcessingConfig,
) -> list[ScoredCandidate]:
    unique = {candidate.candidate_id: candidate for candidate in accepted_candidates}
    pool = list(unique.values())
    primary_pool = [candidate for candidate in pool if primary_is_eligible(candidate, audit, config)]
    if not primary_pool:
        return []
    original_distances = {}

    def original_distance(candidate: ScoredCandidate) -> int:
        if candidate.candidate_id not in original_distances:
            value = distance(original, candidate.text)
            original_distances[candidate.candidate_id] = value
        return original_distances[candidate.candidate_id]

    def primary_key(candidate: ScoredCandidate) -> tuple[int, int, float, str]:
        metadata = audit.metadata(candidate.candidate_id)
        placement_preference = int(metadata.get("placement_preference", 10))
        return (
            original_distance(candidate),
            placement_preference,
            -candidate.target_probability,
            candidate.candidate_id,
        )

    selected = [min(primary_pool, key=primary_key)]
    remaining = [candidate for candidate in pool if candidate.candidate_id != selected[0].candidate_id]
    while remaining and len(selected) < config.outputs_per_document:
        def diversity_key(candidate: ScoredCandidate) -> tuple[int, int, float, str]:
            minimum_diversity = min(distance(candidate.text, prior.text) for prior in selected)
            return (
                -minimum_diversity,
                original_distance(candidate),
                -candidate.target_probability,
                candidate.candidate_id,
            )

        choice = min(remaining, key=diversity_key)
        selected.append(choice)
        remaining = [item for item in remaining if item.candidate_id != choice.candidate_id]
    return selected if len(selected) == config.outputs_per_document else []


def best_for_search(
    candidates: Sequence[ScoredCandidate],
    *,
    width: int,
) -> list[ScoredCandidate]:
    unique = {candidate.candidate_id: candidate for candidate in candidates}
    return sorted(
        unique.values(),
        key=lambda candidate: (-candidate.target_probability, candidate.candidate_id),
    )[:width]


def run_document(
    source: SourceRow,
    base_candidates: Sequence[str],
    *,
    config: PostProcessingConfig,
    oracle: TargetClassifier,
    distance: CevalTokenDistance,
    sentiment: LocalSentimentConsistency | None,
) -> tuple[list[str], int]:
    """Search for the configured number of independently verified flips."""

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    oracle.begin_document()
    audit = DocumentAudit(source.doc_id)

    original = oracle.score([Proposal(source.orig_text, 0)], target_label=0, audit=audit)[0]
    target_label = 1 - original.predicted_label
    original = replace(original, target_probability=original.probabilities[target_label])

    def annotate(candidate: ScoredCandidate) -> None:
        if sentiment is not None:
            audit.sentiment[candidate.candidate_id] = sentiment.is_consistent(
                candidate.text, target_label
            )

    annotate(original)

    accepted = {}

    def ingest(candidates: Sequence[ScoredCandidate]) -> None:
        for candidate in candidates:
            annotate(candidate)
            if meets_target_threshold(candidate, config, target_label):
                accepted[candidate.candidate_id] = candidate

    base_scored = oracle.score(
        [Proposal(text, 0) for text in base_candidates],
        target_label=target_label,
        audit=audit,
    ) if base_candidates else []
    ingest(base_scored)

    seen_texts = {source.orig_text}
    search_pool = [original, *base_scored]

    def score_new(proposals: Iterable[Proposal]) -> list[ScoredCandidate]:
        fresh = deduplicate_proposals(proposals, seen_texts)
        if not fresh:
            return []
        scored = oracle.score(fresh, target_label=target_label, audit=audit)
        ingest(scored)
        search_pool.extend(scored)
        return scored

    def needs_more() -> bool:
        return (
            len(accepted) < config.outputs_per_document
            or not any(
                primary_is_eligible(candidate, audit, config)
                for candidate in accepted.values()
            )
        )

    seed_parents = [original, *best_for_search(base_scored, width=config.seed_base_parent_width)]

    if needs_more():
        beam = best_for_search(search_pool, width=config.lexical_beam_width)
        for _ in range(config.lexical_max_rounds):
            scored = score_new(
                proposal
                for parent in beam
                for proposal in lexical_proposals(
                    parent,
                    target_label,
                    audit=audit,
                    limit=config.lexical_proposals_per_state,
                )
            )
            if not scored:
                break
            beam = best_for_search(scored, width=config.lexical_beam_width)
            if not needs_more():
                break

    # Closures are always tested because one can beat a valid base candidate
    # under the minimum-distance primary rule.
    score_new(ending_closure_proposals(seed_parents, target_label, audit))
    score_new(ending_closure_proposals(seed_parents, target_label, audit, strong=True))

    if needs_more():
        score_new(global_opinion_inversion_proposals(seed_parents, target_label, audit))
    if needs_more():
        score_new(
            verdict_slot_proposals(
                seed_parents,
                target_label,
                audit,
                slot_limit=config.verdict_slot_limit,
            )
        )
    if needs_more():
        parents = best_for_search(seed_parents, width=config.combined_parent_width)
        score_new(combined_distinct_verdict_proposals(parents, target_label, audit))
    if needs_more():
        beam = best_for_search(search_pool, width=config.progressive_beam_width)
        for depth in range(2, config.verdict_fallback_depth + 1):
            scored = score_new(progressive_verdict_proposals(beam, target_label, audit, depth))
            if not scored:
                break
            beam = best_for_search(scored, width=config.progressive_beam_width)
            if not needs_more():
                break
    if needs_more() and config.window_aware_repair:
        repair_parent_width = config.window_repair_parent_width
        repair_parents = [
            original,
            *best_for_search(
                [
                    candidate
                    for candidate in search_pool
                    if candidate.candidate_id != original.candidate_id
                ],
                width=max(0, repair_parent_width - 1),
            ),
        ]
        for copies_per_anchor in range(1, config.window_repair_max_copies + 1):
            score_new(
                distributed_window_verdict_proposals(
                    repair_parents,
                    target_label,
                    backend=oracle.backend,
                    copies_per_anchor=copies_per_anchor,
                    phase_count=config.window_repair_phase_count,
                )
            )
            if not needs_more():
                break
    if needs_more():
        score_new(full_review_proposals(target_label))

    selected = choose_outputs(
        source.orig_text,
        list(accepted.values()),
        audit=audit,
        distance=distance,
        config=config,
    )
    if len(selected) != config.outputs_per_document:
        raise RuntimeError(
            f"only {len(accepted)} candidates reached "
            f"p_target >= {config.target_probability_threshold}"
        )

    independent = []
    for output_index, candidate in enumerate(selected, start=1):
        verified = oracle.score(
            [Proposal(candidate.text)],
            target_label=target_label,
            audit=audit,
            force_forward=True,
        )[0]
        if not meets_target_threshold(verified, config, target_label):
            raise RuntimeError(
                f"output {output_index} failed independent verification: "
                f"p_target={verified.target_probability:.9f}"
            )
        independent.append(verified)

    return [candidate.text for candidate in independent], audit.query_count


RESULTS_FIELDS = ("orig_text", "gen_text", "gen_text_2")


def run_counterfactual_generation(
    *,
    source_rows: Sequence[SourceRow],
    config: Config,
) -> list[dict[str, str]]:
    """The complete paper algorithm, executed document by document."""
    classifier_config = config.classifier
    generation_config = config.generation
    post_config = config.post_processing
    ensure_nltk()
    global POS_WORDS, NEG_WORDS
    POS_WORDS, NEG_WORDS = load_opinion_words()
    seed_everything(generation_config.seed)
    cudnn_state = None
    if hasattr(torch.backends, "cudnn"):
        cudnn_state = (
            bool(torch.backends.cudnn.deterministic),
            bool(torch.backends.cudnn.benchmark),
        )

    distance = CevalTokenDistance()
    sentiment = (
        LocalSentimentConsistency(post_config.vader_compound_margin)
        if post_config.require_sentiment_consistency
        else None
    )
    backend = ClassifierBackend(
        classifier_config.model_name,
        classifier_config.model_revision,
        classifier_config.max_length,
        classifier_config.window_stride,
        classifier_config.window_batch_size,
        classifier_config.long_context_policy,
        classifier_config.long_context_window_step,
    )
    generation_oracle = ClassifierOracle(backend, generation_config.batch_size)
    validate_classifier(generation_oracle)
    post_oracle = TargetClassifier(post_config.classifier_batch_size, backend)
    records = []
    for source_row in source_rows:
        doc_id = source_row.doc_id
        if cudnn_state is not None:
            torch.backends.cudnn.deterministic = cudnn_state[0]
            torch.backends.cudnn.benchmark = cudnn_state[1]
        seed_everything(generation_config.seed)
        document_started_at = time.perf_counter()
        try:
            base_candidates = tuple(
                run_one(doc_id, source_row.orig_text, generation_config, generation_oracle)
            )
            outputs, query_count = run_document(
                source_row,
                base_candidates,
                config=post_config,
                oracle=post_oracle,
                distance=distance,
                sentiment=sentiment,
            )
        except Exception as exc:
            raise RuntimeError(f"document {doc_id} failed: {exc}") from exc
        records.append(
            {"orig_text": source_row.orig_text, "gen_text": outputs[0], "gen_text_2": outputs[1]}
        )
        elapsed_seconds = time.perf_counter() - document_started_at
        print(
            f"[SCALE] {doc_id + 1}/{len(source_rows)} | "
            f"base={len(base_candidates)} | post_queries={query_count} | "
            f"time={elapsed_seconds:.2f}s",
            flush=True,
        )
        distance.clear_cache()
    return records


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="imdb")
    parser.add_argument("--source-csv", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def run_pipeline(
    *,
    config_path: Path | str = DEFAULT_CONFIG,
    experiment: str = "imdb",
    source_csv: Path | str = DEFAULT_SOURCE,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> None:
    """Load configuration and source, run counterfactual generation, then save results."""
    # Resolve paths
    resolved_config = Path(config_path).expanduser().resolve()
    resolved_source = Path(source_csv).expanduser().resolve()
    resolved_output = Path(output_dir).expanduser().resolve()

    # Load configuration and source
    config = load_config(resolved_config, experiment)
    source_rows = load_source_csv(resolved_source)
    
    # Run counterfactual generation
    records = run_counterfactual_generation(source_rows=source_rows, config=config)

    # Save results
    resolved_output.mkdir(parents=True, exist_ok=True)
    results_path = resolved_output / "results.csv"
    with results_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULTS_FIELDS)
        writer.writeheader()
        writer.writerows(records)

    print(f"[SCALE] complete: {results_path}")


# Entry point
def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_pipeline(
        config_path=args.config,
        experiment=args.experiment,
        source_csv=args.source_csv,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
