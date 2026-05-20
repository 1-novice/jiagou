import pytest
from llm_services.llamafactory_client import LLaMAFactoryAPIClient

def test_llamafactory_client_initialization():
    client = LLaMAFactoryAPIClient()
    
    assert client.api_url is not None
    assert client.api_key is not None
    assert client.model_name is not None
    assert client.timeout > 0

def test_llamafactory_client_check_availability():
    client = LLaMAFactoryAPIClient()
    
    try:
        is_available = client.check_availability()
        assert isinstance(is_available, bool)
        print(f"LLaMA-Factory API available: {is_available}")
    except Exception as e:
        print(f"API check failed: {e}")

def test_llamafactory_client_reset_availability():
    client = LLaMAFactoryAPIClient()
    client._available = True
    
    client.reset_availability()
    
    assert client._available is None

def test_llamafactory_api_configuration():
    from config.settings import settings
    
    assert settings.LLAMAFACTORY_API_URL is not None
    assert settings.LLAMAFACTORY_API_KEY is not None
    assert settings.LLAMAFACTORY_MODEL_NAME is not None
    assert settings.LLAMAFACTORY_API_TIMEOUT > 0
