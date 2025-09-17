import re
from typing import Dict, List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer, util
import torch

class AdvancedProductComparator:
    def __init__(self):
        self.model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
        self.size_mapping = {
            'xs': 'extra small', 's': 'small', 'm': 'medium',
            'l': 'large', 'xl': 'extra large', 'xxl': 'extra extra large'
        }
        self.unit_mapping = {
            'oz': 'ounce', 'ml': 'milliliter', 'g': 'gram',
            'kg': 'kilogram', 'lb': 'pound', 'lbs': 'pound'
        }
        self.color_mapping = {
            'blk': 'black', 'wht': 'white', 'grn': 'green',
            'blu': 'blue', 'red': 'red', 'ylw': 'yellow',
            'gry': 'gray', 'sil': 'silver', 'gld': 'gold'
        }

    def normalize_text(self, text: str) -> str:
        text = text.lower()
        for abbr, full in self.size_mapping.items():
            text = re.sub(rf'\\b{abbr}\\b', full, text)
        for abbr, full in self.unit_mapping.items():
            text = re.sub(rf'\\b{abbr}\\b', full, text)
        for abbr, full in self.color_mapping.items():
            text = re.sub(rf'\\b{abbr}\\b', full, text)
        text = re.sub(r'[^\\w\\s]', ' ', text)
        text = re.sub(r'\\s+', ' ', text).strip()
        return text

    def extract_features(self, text: str) -> Dict:
        features = {
            'brand': '',
            'product_type': '',
            'color': '',
            'size': '',
            'quantity': '',
            'dimensions': '',
            'pack_info': ''
        }
        words = text.split()
        if words:
            features['brand'] = words[0]
        colors = ['black', 'white', 'red', 'blue', 'green', 'yellow',
                 'gray', 'silver', 'gold', 'purple', 'orange', 'pink']
        for color in colors:
            if color in text:
                features['color'] = color
                break
        sizes = ['extra small', 'small', 'medium', 'large', 'extra large', 'extra extra large']
        for size in sizes:
            if size in text:
                features['size'] = size
                break
        quantity_patterns = [
            r'(\\d+)\\s*(?:count|pack|piece|pc|pcs|ct)',
            r'pack\\s+of\\s+(\\d+)',
            r'(\\d+)\\s*\\-?\\s*pack',
            r'(\\d+)\\s*x\\s*\\d',
        ]
        for pattern in quantity_patterns:
            match = re.search(pattern, text)
            if match:
                features['pack_info'] = match.group(1)
                break
        measurement_pattern = r'(\\d+)\\s*(?:oz|ounce|ml|milliliter|g|gram|kg|kilogram|lb|pound)'
        match = re.search(measurement_pattern, text)
        if match:
            features['quantity'] = match.group(1)
        return features

    def compare_features(self, features1: Dict, features2: Dict) -> float:
        score = 0
        total_weight = 0
        if features1['brand'] and features2['brand']:
            weight = 0.3
            total_weight += weight
            if features1['brand'] == features2['brand']:
                score += weight
            else:
                score -= weight * 0.5
        if features1['color'] and features2['color']:
            weight = 0.2
            total_weight += weight
            if features1['color'] == features2['color']:
                score += weight
            else:
                score -= weight * 0.7
        if features1['size'] and features2['size']:
            weight = 0.15
            total_weight += weight
            if features1['size'] == features2['size']:
                score += weight
            else:
                score -= weight
        if features1['quantity'] and features2['quantity']:
            weight = 0.1
            total_weight += weight
            if features1['quantity'] == features2['quantity']:
                score += weight
        if features1['pack_info'] and features2['pack_info']:
            weight = 0.2
            total_weight += weight
            if features1['pack_info'] == features2['pack_info']:
                score += weight
            else:
                score -= weight * 0.8
        if total_weight > 0:
            feature_similarity = max(0, score / total_weight)
        else:
            feature_similarity = 0.5
        return feature_similarity

    def semantic_similarity(self, text1: str, text2: str) -> float:
        norm1 = self.normalize_text(text1)
        norm2 = self.normalize_text(text2)
        embeddings = self.model.encode([norm1, norm2])
        similarity = util.cos_sim(embeddings[0], embeddings[1])
        return similarity.item()

    def compare_products(self, product1: str, product2: str) -> float:
        features1 = self.extract_features(self.normalize_text(product1))
        features2 = self.extract_features(self.normalize_text(product2))
        feature_similarity = self.compare_features(features1, features2)
        semantic_sim = self.semantic_similarity(product1, product2)
        final_score = 0.4 * feature_similarity + 0.6 * semantic_sim
        return final_score * 100

comparator = AdvancedProductComparator()

product1 = input("Введите название первого товара: ")
product2 = input("Введите название второго товара: ")

similarity = comparator.compare_products(product1, product2)

print(f"\\nПроцент схожести: {similarity:.2f}%")
