
"""
Custom Search Engine & Autocomplete Indexer
Course: Data Structures and Algorithms Lab (CSL-221)
Institution: Bahria University, Lahore Campus
Student: Hammad Nadeem | Enrollment: 03-134251-062
Instructor: Ms. Zoobia Fatima

Core Data Structures (Implemented from Scratch):
  1. Trie (Prefix Tree)         -> Instant O(L) prefix autocomplete
  2. Inverted Index (Hash Map + Custom Singly Linked List) -> O(1) average term lookup
  3. Max-Heap (Priority Queue)  -> Efficient Top-K document ranking

Algorithms:
  1. TF-IDF Scoring             -> Relevance ranking
  2. Levenshtein Edit Distance  -> Dynamic Programming spell correction ("Did you mean...?")
  3. Merge Sort                 -> O(n log n) sorting of results & suggestions
"""

import os
import re
import math
import json


# ============================================================
# 1. Custom Singly Linked List (for Inverted Index Postings)
# ============================================================
class PostingNode:
    def __init__(self, doc_id, freq=1):
        self.doc_id = doc_id
        self.freq = freq
        self.next = None


class PostingList:
    def __init__(self):
        self.head = None

    def add_or_increment(self, doc_id):
        curr = self.head
        while curr is not None:
            if curr.doc_id == doc_id:
                curr.freq += 1
                return
            curr = curr.next
        # Insert at head in O(1)
        new_node = PostingNode(doc_id, 1)
        new_node.next = self.head
        self.head = new_node

    def to_list(self):
        result = []
        curr = self.head
        while curr is not None:
            result.append((curr.doc_id, curr.freq))
            curr = curr.next
        return result


# ============================================================
# 2. Trie (Prefix Tree) for Autocomplete
# ============================================================
class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end = False
        self.frequency = 0


class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word):
        node = self.root
        for ch in word:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.is_end = True
        node.frequency += 1

    def _collect(self, node, prefix, results):
        if node.is_end:
            results.append((prefix, node.frequency))
        for ch, child in node.children.items():
            self._collect(child, prefix + ch, results)

    def autocomplete(self, prefix, limit=5):
        node = self.root
        for ch in prefix:
            if ch not in node.children:
                return []
            node = node.children[ch]
        results = []
        self._collect(node, prefix, results)
        # Sort by frequency descending using custom Merge Sort
        results = merge_sort(results, key_index=1, reverse=True)
        return results[:limit]


# ============================================================
# 3. Custom Max-Heap for Top-K Retrieval
# ============================================================
class MaxHeap:
    def __init__(self):
        self.data = []  # stores tuples (score, doc_id)

    def _swap(self, i, j):
        self.data[i], self.data[j] = self.data[j], self.data[i]

    def push(self, score, doc_id):
        self.data.append((score, doc_id))
        self._heapify_up(len(self.data) - 1)

    def pop(self):
        if not self.data:
            return None
        top = self.data[0]
        last = self.data.pop()
        if self.data:
            self.data[0] = last
            self._heapify_down(0)
        return top

    def _heapify_up(self, idx):
        while idx > 0:
            parent = (idx - 1) // 2
            if self.data[idx][0] > self.data[parent][0]:
                self._swap(idx, parent)
                idx = parent
            else:
                break

    def _heapify_down(self, idx):
        n = len(self.data)
        while True:
            largest = idx
            left = 2 * idx + 1
            right = 2 * idx + 2
            if left < n and self.data[left][0] > self.data[largest][0]:
                largest = left
            if right < n and self.data[right][0] > self.data[largest][0]:
                largest = right
            if largest != idx:
                self._swap(idx, largest)
                idx = largest
            else:
                break

    def is_empty(self):
        return len(self.data) == 0


# ============================================================
# 4. Merge Sort (Custom Implementation)
# ============================================================
def merge_sort(arr, key_index=0, reverse=False):
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left = merge_sort(arr[:mid], key_index, reverse)
    right = merge_sort(arr[mid:], key_index, reverse)
    return _merge(left, right, key_index, reverse)


def _merge(left, right, key_index, reverse):
    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        if (left[i][key_index] >= right[j][key_index]) if reverse else (left[i][key_index] <= right[j][key_index]):
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


# ============================================================
# 5. Levenshtein Edit Distance (Dynamic Programming)
# ============================================================
def levenshtein_distance(a, b):
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # deletion
                dp[i][j - 1] + 1,       # insertion
                dp[i - 1][j - 1] + cost # substitution
            )
    return dp[m][n]


# ============================================================
# 6. Search Engine Core (Inverted Index + TF-IDF)
# ============================================================
class SearchEngine:
    STOP_WORDS = {"the", "is", "in", "at", "of", "and", "a", "to", "for", "on", "as", "by", "an", "or"}

    def __init__(self, docs_folder="documents"):
        self.docs_folder = docs_folder
        self.trie = Trie()
        self.inverted_index = {}   # word -> PostingList
        self.doc_lengths = {}      # doc_id -> total tokens
        self.doc_texts = {}        # doc_id -> raw text
        self.vocab = []            # unique words

    def tokenize(self, text):
        words = re.findall(r"[a-zA-Z]+", text.lower())
        return [w for w in words if w not in self.STOP_WORDS and len(w) > 1]

    def index_folder(self):
        if not os.path.isdir(self.docs_folder):
            print(f"[Error] Folder '{self.docs_folder}' not found.")
            return
        files = sorted(f for f in os.listdir(self.docs_folder) if f.endswith(".txt"))
        for fname in files:
            path = os.path.join(self.docs_folder, fname)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            self.doc_texts[fname] = text
            tokens = self.tokenize(text)
            self.doc_lengths[fname] = len(tokens)
            for token in tokens:
                self.trie.insert(token)
                if token not in self.inverted_index:
                    self.inverted_index[token] = PostingList()
                    self.vocab.append(token)
                self.inverted_index[token].add_or_increment(fname)
        print(f"[OK] Indexed {len(files)} documents and {len(self.vocab)} unique terms.")

    def save_index_json(self, filename="index_backup.json"):
        data = {
            "total_documents": len(self.doc_texts),
            "total_unique_terms": len(self.vocab),
            "index": {w: plist.to_list() for w, plist in self.inverted_index.items()}
        }
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"[OK] Saved inverted index to '{filename}'.")

    def spellcheck(self, word, max_dist=2):
        suggestions = []
        for v in self.vocab:
            d = levenshtein_distance(word, v)
            if d <= max_dist:
                suggestions.append((v, d))
        suggestions = merge_sort(suggestions, key_index=1, reverse=False)
        return suggestions[:3]

    def search(self, query, top_k=5):
        tokens = self.tokenize(query)
        if not tokens:
            return [], {}

        N = len(self.doc_texts)
        scores = {}
        corrections = {}

        for term in tokens:
            if term not in self.inverted_index:
                sugg = self.spellcheck(term)
                if sugg:
                    corrections[term] = sugg[0][0]
                    term = sugg[0][0]
                else:
                    continue

            postings = self.inverted_index[term].to_list()
            df = len(postings)
            idf = math.log((N + 1) / (df + 1)) + 1.0  # smoothed IDF

            for doc_id, freq in postings:
                tf = freq / max(self.doc_lengths[doc_id], 1)
                scores[doc_id] = scores.get(doc_id, 0.0) + (tf * idf)

        # Use Max-Heap to retrieve Top-K documents
        heap = MaxHeap()
        for doc_id, score in scores.items():
            heap.push(score, doc_id)

        results = []
        while not heap.is_empty() and len(results) < top_k:
            score, doc_id = heap.pop()
            results.append((doc_id, round(score, 4)))

        return results, corrections


# ============================================================
# 7. Menu-Driven CLI Interface
# ============================================================
def main():
    engine = SearchEngine("documents")
    engine.index_folder()

    while True:
        print("\n" + "=" * 55)
        print("  CUSTOM SEARCH ENGINE & AUTOCOMPLETE INDEXER")
        print("  Hammad Nadeem (03-134251-062) | CSL-221")
        print("=" * 55)
        print("  1. Search Documents (TF-IDF + Max-Heap Top-K)")
        print("  2. Prefix Autocomplete (Trie)")
        print("  3. Spell Check a Word (Levenshtein DP)")
        print("  4. Save Index to JSON (File Handling)")
        print("  5. View Indexed Documents")
        print("  6. Exit")
        choice = input("\nSelect option (1-6): ").strip()

        if choice == "1":
            query = input("Enter search query: ").strip()
            results, corrections = engine.search(query)
            if corrections:
                for wrong, right in corrections.items():
                    print(f"  [Did you mean?] '{wrong}' -> '{right}'")
            if not results:
                print("  No matching documents found.")
            else:
                print(f"\n  Top {len(results)} Result(s):")
                for rank, (doc_id, score) in enumerate(results, 1):
                    snippet = engine.doc_texts[doc_id][:90] + "..."
                    print(f"    {rank}. {doc_id} (TF-IDF Score: {score})")
                    print(f"       {snippet}")

        elif choice == "2":
            prefix = input("Enter word prefix: ").strip().lower()
            matches = engine.trie.autocomplete(prefix)
            if not matches:
                print("  No autocomplete suggestions found.")
            else:
                print("  Suggestions (Word, Frequency):")
                for word, freq in matches:
                    print(f"    - {word} ({freq})")

        elif choice == "3":
            word = input("Enter word to spell-check: ").strip().lower()
            if word in engine.inverted_index:
                print(f"  '{word}' is already correctly spelled in the index.")
            else:
                sugg = engine.spellcheck(word)
                if not sugg:
                    print("  No close matches found.")
                else:
                    print("  Closest matches (Word, Edit Distance):")
                    for w, d in sugg:
                        print(f"    - {w} (distance = {d})")

        elif choice == "4":
            engine.save_index_json()

        elif choice == "5":
            print(f"  Indexed Documents ({len(engine.doc_texts)}):")
            for d in engine.doc_texts:
                print(f"    - {d} ({engine.doc_lengths[d]} tokens)")

        elif choice == "6":
            print("  Exiting Search Engine. Goodbye!")
            break
        else:
            print("  Invalid choice. Please enter 1-6.")


if __name__ == "__main__":
    main()
