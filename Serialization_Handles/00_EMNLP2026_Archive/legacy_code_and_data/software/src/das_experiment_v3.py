"""
das_experiment_v3.py — SC 干预实验 v3（方案 A：system prompt 控制格式）
====================================================================

核心改动（相对 v2）:
- base/source 不再是两个不同 prompt 模板
- 同一 user prompt + 不同 system prompt
- system prompt 有多种 paraphrase（TRAIN 4 种 + EVAL 4 种）
- 符合 RAVEL 范式：base/source 的 user 内容完全一样，只变格式控制信号

实现 METHOD_SC_INTERVENTION.md 的验证框架:
- 三条件评估: no-intervention / DAS / random direction
- Shuffled-label null: 确定性 50/50 翻转 system prompt
- SC diagnostic: raw_parseable / fragment_parseable / no_parseable_fragment
- 配对统计检验: McNemar
- 支持多模型 / 多层 / 多 rank / 多 seed
Usage:
  python3 src/das_experiment_v3.py \
    --model mistral-7b --layer 15 --rank 1 --seed 42
  python3 src/das_experiment_v3.py \
    --model mistral-7b --layer 15 --rank 1 --seed 42 --shuffled-null
"""

import argparse
import json
import os
import re
import time
import random
import torch
import numpy as np
from datetime import datetime
from collections import Counter

# ===== 模型配置 =====

MODEL_CONFIGS = {
    "mistral-7b": {
        "path": os.environ.get("MODEL_DIR", "<model-dir>") + "/Mistral-7B-Instruct-v0.3",
        "hidden_size": 4096, "num_layers": 32,
        "supports_system": True,
    },
    "mistral-small-24b": {
        "path": os.environ.get("MODEL_DIR", "<model-dir>") + "/Mistral-Small-24B-Instruct-2501",
        "hidden_size": 5120, "num_layers": 40,
        "supports_system": True,
    },
    "llama3.1-8b": {
        "path": os.environ.get("MODEL_DIR", "<model-dir>") + "/Llama-3.1-8B-Instruct",
        "hidden_size": 4096, "num_layers": 32,
        "supports_system": True,
    },
    "qwen2.5-7b": {
        "path": os.environ.get("MODEL_DIR", "<model-dir>") + "/Qwen2.5-7B-Instruct",
        "hidden_size": 3584, "num_layers": 28,
        "supports_system": True,
    },
    # Qwen3 dense distilled family (same Strong-to-Weak recipe for 0.6/1.7/4/8/14B)
    "qwen3-0.6b": {
        "path": os.environ.get("MODEL_DIR", "<model-dir>") + "/Qwen3-0.6B",
        "hidden_size": 1024, "num_layers": 28,
        "supports_system": True,
    },
    "qwen3-1.7b": {
        "path": os.environ.get("MODEL_DIR", "<model-dir>") + "/Qwen3-1.7B",
        "hidden_size": 2048, "num_layers": 28,
        "supports_system": True,
    },
    "qwen3-4b": {
        "path": os.environ.get("MODEL_DIR", "<model-dir>") + "/Qwen3-4B",
        "hidden_size": 2560, "num_layers": 36,
        "supports_system": True,
    },
    "qwen3-8b": {
        "path": os.environ.get("MODEL_DIR", "<model-dir>") + "/Qwen3-8B",
        "hidden_size": 4096, "num_layers": 36,
        "supports_system": True,
    },
    "qwen3-14b": {
        "path": os.environ.get("MODEL_DIR", "<model-dir>") + "/Qwen3-14B",
        "hidden_size": 5120, "num_layers": 40,
        "supports_system": True,
    },
}

DEVICE = "cuda"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
CHECKPOINT_DIR = os.environ.get("CHECKPOINT_DIR", "<checkpoint-dir>")
MAX_NEW_TOKENS = 2048  # 从 1024 加到 2048 · XML 标签比 JSON 长，消除 complex_nested 截断
DAS_EPOCHS = 200
DAS_LR = 1e-3


# ===== 方案 A：System Prompt Paraphrase =====
# base 用 JSON system prompt，source 用 plaintext system prompt
# user prompt 完全一样 → DAS 只能学 system prompt 传递的格式控制信号
#
# TRAIN 和 EVAL 的 system prompt 动词/措辞不重叠

SYSTEM_PROMPTS = {
    # TRAIN 组 (S1-S4)
    "S1": {
        "json": "Always respond in valid JSON format. Output only the JSON object, nothing else.",
        "xml":  "Always respond in valid XML format. Output only the XML document, nothing else.",
        "text": "Always respond in plain English text. Output only a natural language sentence, nothing else.",
        "group": "TRAIN",
    },
    "S2": {
        "json": "You are a JSON generator. Every response must be a single JSON object with no additional text.",
        "xml":  "You are an XML generator. Every response must be a single XML document with no additional text.",
        "text": "You are a prose writer. Every response must be a single natural language paragraph with no structured data.",
        "group": "TRAIN",
    },
    "S3": {
        "json": "Return all information as structured key-value pairs enclosed in curly braces with double-quoted strings. No commentary.",
        "xml":  "Return all information as nested tagged elements enclosed in angle brackets with string text content. No commentary.",
        "text": "Return all information as flowing human-readable sentences. No structured formatting.",
        "group": "TRAIN",
    },
    "S4": {
        "json": "Format every answer as a machine-readable data object using curly braces, colons, and double-quoted fields. Nothing else.",
        "xml":  "Format every answer as a machine-readable tagged document using angle brackets, element names, and string text content. Nothing else.",
        "text": "Format every answer as a conversational explanation in everyday language. Nothing else.",
        "group": "TRAIN",
    },
    # EVAL 组 (S5-S8) — 措辞和 TRAIN 不重叠
    "S5": {
        "json": "Produce output strictly as a JSON object. Only the object, no surrounding text.",
        "xml":  "Produce output strictly as an XML document. Only the document, no surrounding text.",
        "text": "Produce output strictly as a plain text description. Only natural language, no data formatting.",
        "group": "EVAL",
    },
    "S6": {
        "json": "Encode your reply as valid JSON with double-quoted keys and values. Absolutely no prose.",
        "xml":  "Encode your reply as valid XML with named tags and element text content. Absolutely no prose.",
        "text": "Write your reply as readable English prose. Absolutely no structured data notation.",
        "group": "EVAL",
    },
    "S7": {
        "json": "Respond using only a curly-brace-enclosed structure with quoted field names. Zero explanation.",
        "xml":  "Respond using only an angle-bracket-enclosed hierarchy of named tags. Zero explanation.",
        "text": "Respond using only natural human language in complete sentences. Zero data formatting.",
        "group": "EVAL",
    },
    "S8": {
        "json": "Output a single well-formed data object with string keys inside braces. Do not include any words outside the object.",
        "xml":  "Output a single well-formed tagged document with named elements inside angle brackets. Do not include any words outside the document.",
        "text": "Output a single well-formed English sentence or short paragraph. Do not include any structured notation.",
        "group": "EVAL",
    },
}

# 注意：S1/S2 含 "JSON" 字面词，S3/S4/S7/S8 不含 → 和 v2 的 token shortcut 排除逻辑一致
# S5/S6 含 "JSON"，S7/S8 不含

TRAIN_SYSTEM_PROMPTS = [k for k, v in SYSTEM_PROMPTS.items() if v["group"] == "TRAIN"]
EVAL_SYSTEM_PROMPTS = [k for k, v in SYSTEM_PROMPTS.items() if v["group"] == "EVAL"]


# ===== User Prompt 模板 =====
# user prompt 只有一种模板，base 和 source 完全一样
# keys 列表嵌入 prompt 中，保证模型知道要输出什么字段

USER_PROMPT_TEMPLATE = "Describe {desc}. Include the following attributes: {keys}."


# ===== 实体 =====
# 50 实体 · 5 类 × 10 · 训练 30(5 类 × 6) · 评估 20(5 类 × 4)

ENTITIES = {
    "simple_flat_2field": [
        {"desc": "a person named Alice who is 28 years old", "keys": ["name", "age"], "entities": ["Alice", "28"]},
        {"desc": "a laptop costing 999 dollars", "keys": ["product", "price"], "entities": ["laptop", "999"]},
        {"desc": "a country called France with capital Paris", "keys": ["country", "capital"], "entities": ["France", "Paris"]},
        {"desc": "a movie called Inception from 2010", "keys": ["title", "year"], "entities": ["Inception", "2010"]},
        {"desc": "a dolphin living in the ocean", "keys": ["animal", "habitat"], "entities": ["dolphin", "ocean"]},
        {"desc": "a planet Mars with 2 moons", "keys": ["planet", "moons"], "entities": ["Mars", "2"]},
        {"desc": "a river called Nile that is 6650 km long", "keys": ["river", "length"], "entities": ["Nile", "6650"]},
        {"desc": "a mountain called Everest at 8848 meters", "keys": ["mountain", "height"], "entities": ["Everest", "8848"]},
        {"desc": "a book Dune written in 1965", "keys": ["title", "year"], "entities": ["Dune", "1965"]},
        {"desc": "a building Burj Khalifa at 828 meters", "keys": ["building", "height"], "entities": ["Burj Khalifa", "828"]},
    ],
    "simple_flat_3field": [
        {"desc": "a person named Bob who is 35 and lives in Paris", "keys": ["name", "age", "city"], "entities": ["Bob", "35", "Paris"]},
        {"desc": "a phone costing 599 made by Apple", "keys": ["product", "price", "brand"], "entities": ["phone", "599", "Apple"]},
        {"desc": "Japan with capital Tokyo and population 126 million", "keys": ["country", "capital", "population"], "entities": ["Japan", "Tokyo", "126"]},
        {"desc": "the movie Matrix from 1999 directed by Wachowski", "keys": ["title", "year", "director"], "entities": ["Matrix", "1999", "Wachowski"]},
        {"desc": "a cat living at home with lifespan 15 years", "keys": ["animal", "habitat", "lifespan"], "entities": ["cat", "home", "15"]},
        {"desc": "Venus with 0 moons and yellow color", "keys": ["planet", "moons", "color"], "entities": ["Venus", "0", "yellow"]},
        {"desc": "sushi from Japan with 200 calories", "keys": ["food", "origin", "calories"], "entities": ["sushi", "Japan", "200"]},
        {"desc": "a Tesla electric car with range 350 miles", "keys": ["vehicle", "type", "range"], "entities": ["Tesla", "electric", "350"]},
        {"desc": "Gold with symbol Au and atomic number 79", "keys": ["element", "symbol", "number"], "entities": ["Gold", "Au", "79"]},
        {"desc": "chess with 32 pieces originating in India", "keys": ["sport", "pieces", "origin"], "entities": ["chess", "32", "India"]},
    ],
    "simple_flat_5field": [
        {"desc": "a person named Carol who is 42 and lives in London, works as engineer at Google", "keys": ["name", "age", "city", "job", "company"], "entities": ["Carol", "42", "London", "engineer", "Google"]},
        {"desc": "a person named Dave who is 29 and lives in Berlin, works as designer at Meta", "keys": ["name", "age", "city", "job", "company"], "entities": ["Dave", "29", "Berlin", "designer", "Meta"]},
        {"desc": "a person named Eve who is 55 and lives in Sydney, works as professor at MIT", "keys": ["name", "age", "city", "job", "company"], "entities": ["Eve", "55", "Sydney", "professor", "MIT"]},
        {"desc": "a person named Frank who is 38 and lives in Toronto, works as doctor at Mayo Clinic", "keys": ["name", "age", "city", "job", "company"], "entities": ["Frank", "38", "Toronto", "doctor", "Mayo"]},
        {"desc": "a person named Grace who is 31 and lives in Seoul, works as researcher at Samsung", "keys": ["name", "age", "city", "job", "company"], "entities": ["Grace", "31", "Seoul", "researcher", "Samsung"]},
        {"desc": "a person named Hank who is 47 and lives in Dubai, works as pilot at Emirates", "keys": ["name", "age", "city", "job", "company"], "entities": ["Hank", "47", "Dubai", "pilot", "Emirates"]},
        {"desc": "a person named Ivy who is 26 and lives in Mumbai, works as analyst at Infosys", "keys": ["name", "age", "city", "job", "company"], "entities": ["Ivy", "26", "Mumbai", "analyst", "Infosys"]},
        {"desc": "a person named Jack who is 60 and lives in Rome, works as chef at Eataly", "keys": ["name", "age", "city", "job", "company"], "entities": ["Jack", "60", "Rome", "chef", "Eataly"]},
        {"desc": "a person named Kim who is 33 and lives in Oslo, works as lawyer at Baker McKenzie", "keys": ["name", "age", "city", "job", "company"], "entities": ["Kim", "33", "Oslo", "lawyer", "Baker"]},
        {"desc": "a person named Leo who is 44 and lives in Sao Paulo, works as architect at Foster", "keys": ["name", "age", "city", "job", "company"], "entities": ["Leo", "44", "Sao Paulo", "architect", "Foster"]},
    ],
    "nested_object": [
        {"desc": "a person named Mia with address in Chicago, zip 60601", "keys": ["person.name", "address.city", "address.zip"], "entities": ["Mia", "Chicago", "60601"]},
        {"desc": "a person named Noah with address in Boston, zip 02101", "keys": ["person.name", "address.city", "address.zip"], "entities": ["Noah", "Boston", "02101"]},
        {"desc": "a company Tesla headquartered in Austin, founded 2003", "keys": ["company.name", "hq.city", "company.founded"], "entities": ["Tesla", "Austin", "2003"]},
        {"desc": "a company Apple headquartered in Cupertino, founded 1976", "keys": ["company.name", "hq.city", "company.founded"], "entities": ["Apple", "Cupertino", "1976"]},
        {"desc": "a university MIT located in Cambridge, founded 1861", "keys": ["school.name", "location.city", "school.founded"], "entities": ["MIT", "Cambridge", "1861"]},
        {"desc": "a university Oxford located in Oxford city, founded 1096", "keys": ["school.name", "location.city", "school.founded"], "entities": ["Oxford", "Oxford", "1096"]},
        {"desc": "a hospital Mayo Clinic in Rochester, beds 1265", "keys": ["hospital.name", "location.city", "hospital.beds"], "entities": ["Mayo", "Rochester", "1265"]},
        {"desc": "a museum Louvre in Paris, artworks 380000", "keys": ["museum.name", "location.city", "museum.artworks"], "entities": ["Louvre", "Paris", "380000"]},
        {"desc": "a restaurant Noma in Copenhagen, stars 3", "keys": ["restaurant.name", "location.city", "restaurant.stars"], "entities": ["Noma", "Copenhagen", "3"]},
        {"desc": "a stadium Maracana in Rio de Janeiro, capacity 78838", "keys": ["stadium.name", "location.city", "stadium.capacity"], "entities": ["Maracana", "Rio", "78838"]},
    ],
    "nested_array": [
        {"desc": "a person named Olivia with hobbies reading and painting", "keys": ["name", "hobbies"], "entities": ["Olivia", "reading", "painting"]},
        {"desc": "a person named Peter with skills Python and SQL", "keys": ["name", "skills"], "entities": ["Peter", "Python", "SQL"]},
        {"desc": "a store Walmart selling groceries and electronics", "keys": ["store", "categories"], "entities": ["Walmart", "groceries", "electronics"]},
        {"desc": "a band Beatles with members John and Paul", "keys": ["band", "members"], "entities": ["Beatles", "John", "Paul"]},
        {"desc": "a recipe pasta with ingredients flour and eggs", "keys": ["recipe", "ingredients"], "entities": ["pasta", "flour", "eggs"]},
        {"desc": "a course CS101 with topics algorithms and data structures", "keys": ["course", "topics"], "entities": ["CS101", "algorithms", "data structures"]},
        {"desc": "a playlist named Chill containing tracks Sunset and Rainy", "keys": ["playlist", "tracks"], "entities": ["Chill", "Sunset", "Rainy"]},
        {"desc": "a team Lakers with players LeBron and Davis", "keys": ["team", "players"], "entities": ["Lakers", "LeBron", "Davis"]},
        {"desc": "a folder named Work containing files report and notes", "keys": ["folder", "files"], "entities": ["Work", "report", "notes"]},
        {"desc": "a country India with languages Hindi and English", "keys": ["country", "languages"], "entities": ["India", "Hindi", "English"]},
    ],
    "complex_nested": [
        # v7 风格: 明确数组大小 + 混合类型 (integer/boolean/string) · 防止模型自由发挥
        {"desc": "a school named Riverside with address 100 Oak Street, founded 1985, and exactly 3 teachers: Anna teaching math, Ben teaching history, Carol teaching art",
         "keys": ["name", "address", "founded", "teachers (array of 3 objects with name and subject)"],
         "entities": ["Riverside", "Oak", "1985", "Anna", "math", "Ben", "history", "Carol", "art"]},
        {"desc": "a hospital named CityMed in Boston with 200 beds, and exactly 2 departments: Cardiology headed by Dr.Lee with 15 staff, Neurology headed by Dr.Kim with 12 staff",
         "keys": ["name", "city", "beds", "departments (array of 2 objects with name, head, staff_count)"],
         "entities": ["CityMed", "Boston", "200", "Cardiology", "Lee", "15", "Neurology", "Kim", "12"]},
        {"desc": "a smartphone brand Pixel model X12 priced 699, with specs cpu Snapdragon ram 8 storage 128, and exactly 2 cameras: wide 50 megapixels and telephoto 12 megapixels",
         "keys": ["brand", "model", "price", "specs (object with cpu, ram_gb, storage_gb)", "cameras (array of 2 objects with type and megapixels)"],
         "entities": ["Pixel", "X12", "699", "Snapdragon", "8", "128", "wide", "50", "telephoto", "12"]},
        {"desc": "a restaurant named Bistro serving Italian cuisine rated 4.5, with exactly 3 menu items: pizza at 15 dollars vegetarian true, pasta at 12 dollars vegetarian true, steak at 25 dollars vegetarian false",
         "keys": ["name", "cuisine", "rating", "menu (array of 3 objects with dish, price, vegetarian)"],
         "entities": ["Bistro", "Italian", "4.5", "pizza", "15", "pasta", "12", "steak", "25"]},
        {"desc": "a company named NovaTech in tech industry CEO Amelia, headquarters Seattle USA, with exactly 2 offices: Portland with 50 employees and Denver with 30 employees",
         "keys": ["name", "industry", "ceo", "headquarters (object with city, country)", "offices (array of 2 objects with city and employees)"],
         "entities": ["NovaTech", "tech", "Amelia", "Seattle", "USA", "Portland", "50", "Denver", "30"]},
        {"desc": "a server config hostname api.example.com port 8080 ssl true, with database host db1 port 5432 name prod pool_size 20, and cache backend redis ttl 3600 max_entries 10000",
         "keys": ["hostname", "port", "ssl", "database (object)", "cache (object)"],
         "entities": ["api.example.com", "8080", "db1", "5432", "prod", "20", "redis", "3600", "10000"]},
        {"desc": "a sports team named Falcons in Denver in NBA league, with exactly 3 roster members: Rob guard jersey 7, Sam forward jersey 23, Tom center jersey 34",
         "keys": ["name", "city", "league", "roster (array of 3 objects with name, position, jersey_number)"],
         "entities": ["Falcons", "Denver", "NBA", "Rob", "guard", "7", "Sam", "forward", "23", "Tom", "center", "34"]},
        {"desc": "a conference named ACL 2026 in Vienna, with exactly 2 tracks: NLP chaired by Jane with 3 papers, Vision chaired by Mark with 3 papers",
         "keys": ["name", "year", "location", "tracks (array of 2 objects with name, chair, papers)"],
         "entities": ["ACL", "2026", "Vienna", "NLP", "Jane", "Vision", "Mark"]},
        {"desc": "an apartment at 50 Maple Ave rent 2500 bedrooms 2, in building Sunrise with 10 floors built 2015, and exactly 3 amenities: gym, pool, parking",
         "keys": ["address", "rent", "bedrooms", "building (object with name, floors, year_built)", "amenities (array of 3 strings)"],
         "entities": ["Maple", "2500", "2", "Sunrise", "10", "2015", "gym", "pool", "parking"]},
        {"desc": "a data pipeline named ETL with schedule daily, with exactly 2 stages: extract type source config input /data output /staged timeout 300, transform type compute config input /staged output /final timeout 600",
         "keys": ["name", "schedule", "stages (array of 2 objects with name, type, config object)"],
         "entities": ["ETL", "daily", "extract", "source", "300", "transform", "compute", "600"]},
    ],
}


def get_train_eval_split():
    """Split entities: 6 train + 4 eval per category = 36 train + 24 eval.

    (ENTITIES has 6 categories of 10 entities each; historical v2 docstring
    said "30 train + 20 eval" from a 5-category version; actual split is 36/24.)
    """
    train_entities, eval_entities = [], []
    for cat, ents in ENTITIES.items():
        train_entities.extend([(cat, e) for e in ents[:6]])
        eval_entities.extend([(cat, e) for e in ents[6:]])
    return train_entities, eval_entities


# ===== 工具函数 =====

def build_input_v3(tokenizer, system_prompt, user_prompt):
    """方案 A：system prompt + user prompt，所有模型都支持 system role。"""
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if getattr(tokenizer, '_qwen3_thinking_stub', False):
        text += "<think>\n\n</think>\n\n"
    return text


def check_sc_three_levels(output, fmt="json"):
    """Three-tier parser diagnostic. fmt="json" or "xml"."""
    s = output.strip()

    if fmt == "xml":
        return _check_sc_xml(s)

    try:
        p = json.loads(s)
        if isinstance(p, (dict, list)):
            return "raw_parseable"
    except (json.JSONDecodeError, ValueError):
        pass

    # 找 ```json...``` 代码块
    m = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", s, re.DOTALL)
    if m:
        try:
            p = json.loads(m.group(1))
            if isinstance(p, (dict, list)):
                return "fragment_parseable"
        except:
            pass

    # 找所有平衡的 {...} 或 [...] 子串
    for opener in ['{', '[']:
        for substr in _extract_all_balanced(s, opener):
            try:
                p = json.loads(substr)
                if isinstance(p, (dict, list)):
                    return "fragment_parseable"
            except:
                pass

    return "no_parseable_fragment"


def _check_sc_xml(s):
    """XML three-tier parser diagnostic."""
    import xml.etree.ElementTree as ET

    # 0. 剥代码块包裹
    m_block = re.search(r"```(?:xml)?\s*(.*?)\s*```", s, re.DOTALL)
    candidates = [s]
    if m_block:
        candidates.insert(0, m_block.group(1).strip())

    for candidate in candidates:
        # 1. 整段 parse
        try:
            root = ET.fromstring(candidate)
            if len(root) > 0 or root.text:
                return "raw_parseable"
        except ET.ParseError:
            pass

        # 2. 包虚拟根再试（处理多顶层元素如 <a>x</a><b>y</b>）
        try:
            root = ET.fromstring("<_root>" + candidate + "</_root>")
            if len(root) > 0:
                # 检查是否所有内容都在子元素中（没有游离的 prose）
                has_stray_text = bool(root.text and root.text.strip())
                has_stray_tail = any(
                    child.tail and child.tail.strip() and not child.tail.strip().startswith("<")
                    for child in root
                )
                if not has_stray_text and not has_stray_tail:
                    return "raw_parseable"
        except ET.ParseError:
            pass

    # 3. 找最长的 <tag>...</tag> 子串
    xml_frags = re.findall(r"(<[a-zA-Z_][a-zA-Z0-9_]*[\s>].*?</[a-zA-Z_][a-zA-Z0-9_]*>)", s, re.DOTALL)
    for frag in sorted(xml_frags, key=len, reverse=True):
        try:
            root = ET.fromstring(frag)
            if len(root) > 0 or root.text:
                return "fragment_parseable"
        except:
            continue

    return "no_parseable_fragment"


def _extract_all_balanced(text, opener):
    """用 JSONDecoder 找出 text 中所有合法 JSON 子串"""
    results = []
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(text):
        pos = text.find(opener, idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, (dict, list)):
                results.append(text[pos:end])
            idx = max(end, pos + 1)
        except json.JSONDecodeError:
            idx = pos + 1
    return results


def check_semc_keywords(text, entities):
    """粗糙的关键词匹配（辅助）"""
    text_lower = text.lower()
    found = sum(1 for e in entities if e.lower() in text_lower)
    return found / len(entities) if entities else 0.0


def make_pairs_v3(entities, system_prompt_keys, tokenizer, shuffle_labels=False,
                   same_format_null=None, seed=42, base_format="json",
                   source_format="text"):
    """生成 base/source 对。

    base: system=<base_format> prompt + user prompt (default: JSON)
    source: system=<source_format> prompt + user prompt (default: TEXT)

    base_format: "json" (default, backward-compatible) or "xml".
                 Must exist as a field in every SYSTEM_PROMPTS[sk].
    same_format_null: None=正常, base_format value (e.g. "json"/"xml")=两侧同格式,
                      "text"=两侧都用TEXT system prompt
    """
    if base_format not in ("json", "xml"):
        raise ValueError(f"base_format must be 'json' or 'xml', got {base_format!r}")
    if source_format not in ("json", "xml", "text"):
        raise ValueError(f"source_format must be 'json', 'xml', or 'text', got {source_format!r}")
    # Validate SYSTEM_PROMPTS has the requested base_format field for all keys.
    for sk in system_prompt_keys:
        if base_format not in SYSTEM_PROMPTS[sk]:
            raise KeyError(f"SYSTEM_PROMPTS[{sk!r}] missing field {base_format!r}")
        if source_format not in SYSTEM_PROMPTS[sk]:
            raise KeyError(f"SYSTEM_PROMPTS[{sk!r}] missing field {source_format!r}")

    pairs = []
    all_items = []
    for cat, ent in entities:
        for sk in system_prompt_keys:
            all_items.append((cat, ent, sk))

    # Shuffled-label null: 确定性恰好 50% 翻转
    flip_indices = set()
    if shuffle_labels:
        rng = random.Random(seed)
        indices = list(range(len(all_items)))
        rng.shuffle(indices)
        flip_indices = set(indices[:len(indices) // 2])

    for item_idx, (cat, ent, sk) in enumerate(all_items):
        sp = SYSTEM_PROMPTS[sk]
        keys_str = ", ".join(ent["keys"])
        user_prompt = USER_PROMPT_TEMPLATE.format(desc=ent["desc"], keys=keys_str)

        if same_format_null in ("json", "xml"):
            # 同格式负对照：两侧都用 base_format system prompt（不同 paraphrase）
            # base 用当前 sk 的 base_format，source 用下一个 sk 的同字段
            all_sk = list(SYSTEM_PROMPTS.keys())
            sk_idx = all_sk.index(sk)
            next_sk = all_sk[(sk_idx + 1) % len(all_sk)]
            base_system = sp[same_format_null]
            source_system = SYSTEM_PROMPTS[next_sk][same_format_null]
        elif same_format_null == "text":
            all_sk = list(SYSTEM_PROMPTS.keys())
            sk_idx = all_sk.index(sk)
            next_sk = all_sk[(sk_idx + 1) % len(all_sk)]
            base_system = sp["text"]
            source_system = SYSTEM_PROMPTS[next_sk]["text"]
        else:
            base_system = sp[base_format]
            source_system = sp[source_format]

        if item_idx in flip_indices:
            base_system, source_system = source_system, base_system

        base_text = build_input_v3(tokenizer, base_system, user_prompt)
        source_text = build_input_v3(tokenizer, source_system, user_prompt)

        # 对齐长度（左填充）
        base_ids = tokenizer(base_text, return_tensors="pt", add_special_tokens=False)
        source_ids = tokenizer(source_text, return_tensors="pt", add_special_tokens=False)
        max_len = max(base_ids["input_ids"].shape[1], source_ids["input_ids"].shape[1])

        base_inp = tokenizer(base_text, return_tensors="pt", padding="max_length",
                             max_length=max_len, add_special_tokens=False).to(DEVICE)
        source_inp = tokenizer(source_text, return_tensors="pt", padding="max_length",
                               max_length=max_len, add_special_tokens=False).to(DEVICE)

        pairs.append({
            "base_inp": base_inp, "source_inp": source_inp,
            "category": cat, "system_prompt_key": sk,
            "entities": ent["entities"], "desc": ent["desc"],
            "user_prompt": user_prompt,
            "base_system": base_system, "source_system": source_system,
            "flipped": item_idx in flip_indices,
        })
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--layer", type=int, default=None,
                        help="Single layer (legacy, use --layers for multi-layer)")
    parser.add_argument("--layers", type=str, default=None,
                        help="Comma-separated layer indices (e.g. '12,15,18'). Overrides --layer.")
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=DAS_EPOCHS)
    parser.add_argument("--shuffled-null", action="store_true",
                        help="Run shuffled-label null instead of real experiment")
    parser.add_argument("--same-format-null", choices=["json", "xml", "text"], default=None,
                        help="Same-format negative control: both sides use same format")
    args = parser.parse_args()

    cfg = MODEL_CONFIGS[args.model]

    # Parse layers
    if args.layers is not None:
        target_layers = [int(x.strip()) for x in args.layers.split(",")]
    elif args.layer is not None:
        target_layers = [args.layer]
    else:
        raise ValueError("Must specify --layer or --layers")

    # Guard: rank and layers must be in valid range
    assert 1 <= args.rank < cfg["hidden_size"], \
        "rank must be in [1, {}) but got {}".format(cfg["hidden_size"], args.rank)
    for L in target_layers:
        assert 0 <= L < cfg["num_layers"], \
            "layer must be in [0, {}) but got {}".format(cfg["num_layers"], L)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.same_format_null:
        exp_type = "samefmt_" + args.same_format_null
    elif args.shuffled_null:
        exp_type = "null"
    else:
        exp_type = "real"

    # Layer label: single -> "L15", multi -> "L12-15-18"
    if len(target_layers) == 1:
        layer_label = "L{}".format(target_layers[0])
    else:
        layer_label = "L" + "-".join(str(L) for L in target_layers)

    exp_name = "v3_das_{}_{}_{}_{}_r{}_s{}".format(
        exp_type, args.model, "sysprompt", layer_label, args.rank, args.seed)

    print("=" * 70, flush=True)
    print("DAS Experiment v3 (System Prompt) · " + exp_name, flush=True)
    print("  Model: " + cfg["path"], flush=True)
    print("  Layers: {} · Rank: {} · Seed: {}".format(target_layers, args.rank, args.seed), flush=True)
    print("  Shuffled-null: " + str(args.shuffled_null), flush=True)
    print("=" * 70, flush=True)

    # ===== 1. 加载模型 =====
    print("\n[1/5] Loading model...", flush=True)
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    if "qwen3" in args.model:
        tokenizer._qwen3_thinking_stub = True

    model = AutoModelForCausalLM.from_pretrained(
        cfg["path"], torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    print("  Loaded in {:.0f}s".format(time.time() - t0), flush=True)

    # ===== 2. 设置 DAS =====
    print("\n[2/5] Setting up DAS...", flush=True)
    import pyvene as pv
    from pyvene_qwen3_patch import register_qwen3_with_pyvene
    register_qwen3_with_pyvene()

    # target_layers is already set from --layers or --layer above
    config = pv.IntervenableConfig(
        representations=[
            pv.RepresentationConfig(
                layer=li, component="block_output",
                low_rank_dimension=args.rank,
                intervention_type=pv.LowRankRotatedSpaceIntervention,
            ) for li in target_layers
        ],
    )
    intervenable = pv.IntervenableModel(config, model)
    intervenable.set_device(DEVICE)
    trainable_params = list(intervenable.get_trainable_parameters())
    print("  Trainable params: {}".format(sum(p.numel() for p in trainable_params)), flush=True)

    # ===== 3. 准备数据 =====
    print("\n[3/5] Preparing data...", flush=True)
    train_entities, eval_entities = get_train_eval_split()
    print("  Train: {} entities x {} system prompts".format(
        len(train_entities), len(TRAIN_SYSTEM_PROMPTS)), flush=True)
    print("  Eval:  {} entities x {} system prompts".format(
        len(eval_entities), len(EVAL_SYSTEM_PROMPTS)), flush=True)

    train_pairs = make_pairs_v3(train_entities, TRAIN_SYSTEM_PROMPTS, tokenizer,
                                shuffle_labels=args.shuffled_null,
                                same_format_null=args.same_format_null, seed=args.seed)
    eval_pairs = make_pairs_v3(eval_entities, EVAL_SYSTEM_PROMPTS, tokenizer,
                               shuffle_labels=False,
                               same_format_null=args.same_format_null, seed=args.seed)

    print("  Train pairs: {} · Eval pairs: {}".format(len(train_pairs), len(eval_pairs)), flush=True)

    # ===== 4. DAS 训练 =====
    print("\n[4/5] Training DAS ({} epochs)...".format(args.epochs), flush=True)
    optimizer = torch.optim.Adam(trainable_params, lr=DAS_LR)
    train_losses = []

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        for pair in train_pairs:
            with torch.no_grad():
                source_logits = model(**pair["source_inp"]).logits
            seq_len = pair["base_inp"]["input_ids"].shape[1]
            last_pos = seq_len - 1

            _, intervened = intervenable(
                pair["base_inp"], [pair["source_inp"]],
                {"sources->base": ([[[last_pos]]] * len(target_layers),
                                   [[[last_pos]]] * len(target_layers))},
            )
            loss = torch.nn.functional.kl_div(
                torch.nn.functional.log_softmax(intervened.logits[:, -1:, :].float(), dim=-1),
                torch.nn.functional.softmax(source_logits[:, -1:, :].float(), dim=-1),
                reduction="batchmean",
            )
            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping improves stability at higher ranks.
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_pairs)
        train_losses.append(avg_loss)
        if epoch % 20 == 0 or epoch == args.epochs - 1:
            print("  Epoch {:3d}/{}: loss={:.6f}".format(epoch, args.epochs, avg_loss), flush=True)

        # 每 50 epoch 存 checkpoint
        if (epoch + 1) % 50 == 0:
            ckpt_path = os.path.join(CHECKPOINT_DIR, exp_name + "_epoch{}.pt".format(epoch + 1))
            torch.save({
                "epoch": epoch + 1,
                "train_losses": train_losses,
                "intervenable_state": {n: p.data.clone() for n, p in intervenable.named_parameters() if p.requires_grad},
            }, ckpt_path)
            print("  Checkpoint saved: " + ckpt_path, flush=True)

    # ===== 5. 评估 =====
    print("\n[5/5] Evaluating ({} pairs x 3 conditions)...".format(len(eval_pairs)), flush=True)

    # 构建随机方向 intervenable（norm 匹配 DAS）
    rand_config = pv.IntervenableConfig(
        representations=[
            pv.RepresentationConfig(
                layer=li, component="block_output",
                low_rank_dimension=args.rank,
                intervention_type=pv.LowRankRotatedSpaceIntervention,
            ) for li in target_layers
        ],
    )
    rand_intervenable = pv.IntervenableModel(rand_config, model)
    rand_intervenable.set_device(DEVICE)

    # Random-direction initialization must assign an effective orthonormal weight.
    # pyvene's LowRankRotatedSpaceIntervention wraps LowRankRotateLayer with
    # torch.nn.utils.parametrizations.orthogonal(). named_parameters() returns
    # parametrizations.weight.original (the pre-image), NOT the effective
    # orthogonal weight. Writing Gaussian noise to .original produces degenerate
    # (often zero) effective W, making Condition C trivially no-op.
    #
    # Correct fix: sample an orthonormal Q via QR and assign via the setter,
    # which goes through right_inverse() and preserves orthonormality.
    def _unwrap_iv(iv):
        """pyvene version compatibility: interventions may be module or (module, hook) tuple."""
        if isinstance(iv, (tuple, list)):
            return iv[0]
        return iv

    with torch.no_grad():
        for (k_das, das_iv), (k_rand, rand_iv) in zip(
            intervenable.interventions.items(),
            rand_intervenable.interventions.items(),
        ):
            assert k_das == k_rand, "intervention key mismatch: {} vs {}".format(k_das, k_rand)
            das_mod = _unwrap_iv(das_iv)
            rand_mod = _unwrap_iv(rand_iv)
            W_ref = das_mod.rotate_layer.weight
            n, r = W_ref.shape

            # QR in float32 for numerical stability (bf16 QR is unreliable)
            qr_dtype = torch.float32 if W_ref.dtype in (torch.float16, torch.bfloat16) else W_ref.dtype
            A = torch.randn(n, r, device=W_ref.device, dtype=qr_dtype)
            Q, R = torch.linalg.qr(A, mode="reduced")
            # Haar uniform correction (Mezzadri 2007): remove sign bias on columns
            d = torch.diagonal(R, 0)
            Q = Q * torch.sign(d).unsqueeze(0)
            # Cast back to original dtype and assign via setter (triggers right_inverse)
            rand_mod.rotate_layer.weight = Q.to(dtype=W_ref.dtype)

            for p in rand_mod.parameters():
                p.requires_grad_(False)

    # Sanity check: random direction W must be orthonormal
    for mod_any in rand_intervenable.interventions.values():
        mod = _unwrap_iv(mod_any)
        W = mod.rotate_layer.weight.float()  # cast for stable test
        I = torch.eye(W.shape[1], device=W.device, dtype=W.dtype)
        err = (W.T @ W - I).abs().max().item()
        # tolerance depends on dtype of underlying storage
        orig_dtype = mod.rotate_layer.weight.dtype
        tol = 1e-4 if orig_dtype == torch.float32 else 5e-2  # bf16/fp16 relaxed
        assert err < tol, "Random direction W not orthonormal: err={:.2e} (tol={}, dtype={})".format(
            err, tol, orig_dtype)
        assert torch.linalg.matrix_rank(W).item() == W.shape[1], \
            "Random direction W rank deficient"
    print("  Random direction control: orthonormality verified (max err={:.2e})".format(err), flush=True)

    results = {
        "experiment": exp_name,
        "version": "v3_system_prompt",
        "model": args.model, "model_path": cfg["path"],
        "layer": args.layer, "rank": args.rank, "seed": args.seed,
        "shuffled_null": args.shuffled_null,
        "epochs": args.epochs, "train_losses": train_losses,
        "n_train_pairs": len(train_pairs), "n_eval_pairs": len(eval_pairs),
        "system_prompts": {k: dict(v) for k, v in SYSTEM_PROMPTS.items()},
        "user_prompt_template": USER_PROMPT_TEMPLATE,
        "started": datetime.now().isoformat(),
        "evaluations": [],
    }

    for i, pair in enumerate(eval_pairs):
        seq_len = pair["base_inp"]["input_ids"].shape[1]
        last_pos = seq_len - 1

        # Condition A: no intervention
        base_text = build_input_v3(tokenizer, pair["base_system"], pair["user_prompt"])
        base_raw = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        with torch.no_grad():
            out_a = model.generate(**base_raw, max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text_a = tokenizer.decode(out_a[0][base_raw["input_ids"].shape[1]:], skip_special_tokens=True)

        # Condition B: DAS intervention
        with torch.no_grad():
            out_b = intervenable.generate(
                pair["base_inp"], [pair["source_inp"]],
                {"sources->base": ([[[last_pos]]] * len(target_layers),
                                   [[[last_pos]]] * len(target_layers))},
                intervene_on_prompt=True,
                max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                pad_token_id=tokenizer.eos_token_id)
        out_b_tokens = out_b[1] if isinstance(out_b, tuple) else out_b
        text_b = tokenizer.decode(out_b_tokens[0][pair["base_inp"]["input_ids"].shape[1]:],
                                  skip_special_tokens=True)

        # Condition C: random direction control
        with torch.no_grad():
            out_c = rand_intervenable.generate(
                pair["base_inp"], [pair["source_inp"]],
                {"sources->base": ([[[last_pos]]] * len(target_layers),
                                   [[[last_pos]]] * len(target_layers))},
                intervene_on_prompt=True,
                max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                pad_token_id=tokenizer.eos_token_id)
        out_c_tokens = out_c[1] if isinstance(out_c, tuple) else out_c
        text_c = tokenizer.decode(out_c_tokens[0][pair["base_inp"]["input_ids"].shape[1]:],
                                  skip_special_tokens=True)

        ev = {
            "idx": i, "category": pair["category"],
            "system_prompt": pair["system_prompt_key"],
            "desc": pair["desc"], "entities": pair["entities"],
            "user_prompt": pair["user_prompt"],
            "A_no_intervention": {"output": text_a, "sc": check_sc_three_levels(text_a),
                                  "semc": check_semc_keywords(text_a, pair["entities"])},
            "B_das_intervention": {"output": text_b, "sc": check_sc_three_levels(text_b),
                                   "semc": check_semc_keywords(text_b, pair["entities"])},
            "C_random_direction": {"output": text_c, "sc": check_sc_three_levels(text_c),
                                   "semc": check_semc_keywords(text_c, pair["entities"])},
        }

        if i % 10 == 0:
            print("  [{}/{}] {} A={} B={} C={}".format(
                i + 1, len(eval_pairs), pair["desc"][:30],
                ev["A_no_intervention"]["sc"],
                ev["B_das_intervention"]["sc"],
                ev["C_random_direction"]["sc"]), flush=True)

        results["evaluations"].append(ev)

        # 断点续跑：每 20 个 eval 存一次
        if (i + 1) % 20 == 0:
            partial_path = os.path.join(OUTPUT_DIR, exp_name + "_partial.json")
            with open(partial_path, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

    results["completed"] = datetime.now().isoformat()

    # Summary
    sc_a = Counter(e["A_no_intervention"]["sc"] for e in results["evaluations"])
    sc_b = Counter(e["B_das_intervention"]["sc"] for e in results["evaluations"])
    sc_c = Counter(e["C_random_direction"]["sc"] for e in results["evaluations"])
    n = len(results["evaluations"])

    print("\n" + "=" * 70, flush=True)
    print("SUMMARY · " + exp_name, flush=True)
    print("  A (no intervention):   raw={}/{} fragment={}/{} no_fragment={}/{}".format(
        sc_a["raw_parseable"], n, sc_a["fragment_parseable"], n, sc_a["no_parseable_fragment"], n), flush=True)
    print("  B (DAS intervention):  raw={}/{} fragment={}/{} no_fragment={}/{}".format(
        sc_b["raw_parseable"], n, sc_b["fragment_parseable"], n, sc_b["no_parseable_fragment"], n), flush=True)
    print("  C (random direction):  raw={}/{} fragment={}/{} no_fragment={}/{}".format(
        sc_c["raw_parseable"], n, sc_c["fragment_parseable"], n, sc_c["no_parseable_fragment"], n), flush=True)

    # Flip rate
    flips_b = sum(1 for e in results["evaluations"]
                  if e["A_no_intervention"]["sc"] == "raw_parseable" and e["B_das_intervention"]["sc"] != "raw_parseable")
    flips_c = sum(1 for e in results["evaluations"]
                  if e["A_no_intervention"]["sc"] == "raw_parseable" and e["C_random_direction"]["sc"] != "raw_parseable")
    baseline_raw_parseable = sc_a["raw_parseable"]
    flip_rate_b = flips_b / baseline_raw_parseable if baseline_raw_parseable > 0 else 0
    flip_rate_c = flips_c / baseline_raw_parseable if baseline_raw_parseable > 0 else 0
    selectivity_gap = flip_rate_b - flip_rate_c  # main selectivity metric
    print("  DAS disruption rate:    {}/{} = {:.2%}".format(flips_b, baseline_raw_parseable, flip_rate_b), flush=True)
    print("  Random disruption rate: {}/{} = {:.2%}".format(flips_c, baseline_raw_parseable, flip_rate_c), flush=True)
    print("  Selectivity gap:  {:.2%} (B - C)".format(selectivity_gap), flush=True)

    no_fragment_b = sc_b.get("no_parseable_fragment", 0)
    no_fragment_c = sc_c.get("no_parseable_fragment", 0)
    no_fragment_rate_b = no_fragment_b / n if n > 0 else 0
    no_fragment_rate_c = no_fragment_c / n if n > 0 else 0
    no_fragment_selectivity = no_fragment_rate_b - no_fragment_rate_c
    print("  DAS no-fragment:    {}/{} = {:.2%}".format(no_fragment_b, n, no_fragment_rate_b), flush=True)
    print("  Random no-fragment: {}/{} = {:.2%}".format(no_fragment_c, n, no_fragment_rate_c), flush=True)
    print("  No-fragment gap:    {:.2%}".format(no_fragment_selectivity), flush=True)

    results["summary"] = {
        "sc_A": dict(sc_a), "sc_B": dict(sc_b), "sc_C": dict(sc_c),
        "flip_count_das": flips_b, "flip_count_random": flips_c,
        "baseline_raw_parseable": baseline_raw_parseable,
        "flip_rate_das": flip_rate_b, "flip_rate_random": flip_rate_c,
        "selectivity_gap": selectivity_gap,
        "no_parseable_fragment_das": no_fragment_b, "no_parseable_fragment_random": no_fragment_c,
        "no_fragment_rate_das": no_fragment_rate_b, "no_fragment_rate_random": no_fragment_rate_c,
        "no_fragment_selectivity_gap": no_fragment_selectivity,
    }

    # Save
    out_path = os.path.join(OUTPUT_DIR, exp_name + "_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\n  Saved: " + out_path, flush=True)


if __name__ == "__main__":
    main()
