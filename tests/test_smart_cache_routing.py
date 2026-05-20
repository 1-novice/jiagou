import pytest
import asyncio
from semantic_cache.cache_manager import SemanticCacheManager, LRUCache
from routing.complexity_classifier import ComplexityClassifier

@pytest.mark.asyncio
async def test_lru_cache():
    cache = LRUCache(max_size=3)
    
    cache.put("key1", {"data": "value1"})
    cache.put("key2", {"data": "value2"})
    cache.put("key3", {"data": "value3"})
    
    assert cache.size() == 3
    
    result = cache.get("key1")
    assert result is not None
    assert result["data"] == "value1"
    
    cache.put("key4", {"data": "value4"})
    
    assert cache.size() == 3
    
    result = cache.get("key2")
    assert result is None
    
    result = cache.get("key1")
    assert result is not None

@pytest.mark.asyncio
async def test_semantic_cache_initialization():
    cache_manager = SemanticCacheManager(cache_ttl=3600, similarity_threshold=0.9)
    
    assert cache_manager.cache_ttl == 3600
    assert cache_manager.similarity_threshold == 0.9
    assert cache_manager.hit_count == 0
    assert cache_manager.miss_count == 0

@pytest.mark.asyncio
async def test_cache_ttl_by_task_type():
    cache_manager = SemanticCacheManager()
    
    assert cache_manager.get_cache_ttl("text_classification") == 7200
    assert cache_manager.get_cache_ttl("information_extraction") == 3600
    assert cache_manager.get_cache_ttl("code_explanation") == 1800
    assert cache_manager.get_cache_ttl("general") == 3600
    assert cache_manager.get_cache_ttl("unknown_task") == 3600

def test_complexity_classifier_initialization():
    classifier = ComplexityClassifier()
    
    assert classifier.vectorizer is not None
    assert classifier.classifier is not None

def test_complexity_classifier_prediction():
    classifier = ComplexityClassifier()
    
    is_complex, probability = classifier.predict_complexity(["What is Python?"], "general")
    assert isinstance(is_complex, bool)
    assert 0 <= probability <= 1
    
    is_complex, probability = classifier.predict_complexity(
        ["Explain this complex code snippet with multiple functions"],
        "code_explanation"
    )
    assert is_complex == True

def test_request_classification():
    classifier = ComplexityClassifier()
    
    simple_texts = ["What is AI?", "Is this spam?"]
    model_choice = classifier.classify_request(simple_texts, "text_classification")
    assert model_choice == "small_model"
    
    complex_texts = ["Explain this complex code", "Debug this function"] * 5
    model_choice = classifier.classify_request(complex_texts, "code_explanation")
    assert model_choice == "large_model"

@pytest.mark.asyncio
async def test_cache_stats():
    cache_manager = SemanticCacheManager()
    
    cache_manager.hit_count = 40
    cache_manager.miss_count = 60
    
    stats = cache_manager.get_cache_stats()
    
    assert stats["hit_count"] == 40
    assert stats["miss_count"] == 60
    assert stats["hit_rate"] == "40.00%"

@pytest.mark.asyncio
async def test_semantic_cache_clear():
    cache_manager = SemanticCacheManager()
    
    cache_manager.hit_count = 10
    cache_manager.miss_count = 5
    
    cache_manager.clear_cache()
    
    assert cache_manager.hit_count == 0
    assert cache_manager.miss_count == 0

def test_task_type_routing():
    classifier = ComplexityClassifier()
    
    model_choice = classifier.classify_request(["simple question"], "text_classification")
    assert model_choice == "small_model"
    
    model_choice = classifier.classify_request(["complex code"], "code_explanation")
    assert model_choice == "large_model"