import json
import re
import os
from collections import Counter
from nltk.util import ngrams
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
import nltk

# 首次运行需要下载
# nltk.download('stopwords')
# nltk.download('wordnet')
# nltk.download('averaged_perceptron_tagger')

STOPWORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text.split()


def normalize_tokens(tokens):
    result = []
    for word in tokens:
        if word not in STOPWORDS and len(word) > 2:
            lemma = lemmatizer.lemmatize(word)
            result.append(lemma)
    return result


def generate_keyword_file(
        json_path,
        output_path="keywords.txt",
        top_unigram=3000,
        top_bigram=2000,
        top_trigram=1000
):
    print("读取 COCO captions")
    with open(json_path, "r") as f:
        data = json.load(f)

    captions = [ann["caption"] for ann in data["annotations"]]

    unigram_counter = Counter()
    bigram_counter = Counter()
    trigram_counter = Counter()

    for caption in captions:
        tokens = clean_text(caption)
        tokens = normalize_tokens(tokens)

        unigram_counter.update(tokens)
        bigram_counter.update(ngrams(tokens, 2))
        trigram_counter.update(ngrams(tokens, 3))

    categorized = []

    # ===== unigram 分类 =====
    for word, count in unigram_counter.most_common(top_unigram):
        tag = pos_tag([word])[0][1]

        if tag.startswith("NN"):
            category = "object"
        elif tag.startswith("VB"):
            category = "action"
        elif tag.startswith("JJ"):
            category = "attribute"
        else:
            continue

        categorized.append((word, category))

    # ===== bigram =====
    for phrase, count in bigram_counter.most_common(top_bigram):
        phrase_str = " ".join(phrase)
        categorized.append((phrase_str, "phrase"))

    # ===== trigram =====
    for phrase, count in trigram_counter.most_common(top_trigram):
        phrase_str = " ".join(phrase)
        categorized.append((phrase_str, "phrase"))

    print("写入 keywords.txt")

    with open(output_path, "w", encoding="utf-8") as f:
        for word, category in categorized:
            f.write(f"{word},{category}\n")

    print(f"共生成 {len(categorized)} 个关键词")
    print(f"文件位置: {os.path.abspath(output_path)}")


if __name__ == "__main__":
    generate_keyword_file("D:/AI/Annotations/captions_train2017.json")