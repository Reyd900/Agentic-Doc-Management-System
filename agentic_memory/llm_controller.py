"""
Improved LLM Controller with enhanced error handling, configuration, and reliability features.

Key improvements:
- Configurable retry logic and timeouts
- Circuit breaker pattern to prevent cascading failures
- Better error propagation with options for silent vs. loud failures
- Temperature validation with warnings
- Comprehensive logging
- Support for batch operations
"""

from typing import Dict, Optional, Literal, Any, List
import os
import json
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
import time
from enum import Enum

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    """Circuit breaker states"""
    CLOSED = "closed"  # Normal operation
    OPEN = "open"      # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing if service recovered


class CircuitBreaker:
    """Circuit breaker to prevent cascading failures from LLM service issues"""
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: int = 60,
        expected_exception: type = Exception
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        self.failure_count = 0
        self.last_failure_time = None
        self.state = CircuitState.CLOSED
        
    def call(self, func, *args, **kwargs):
        """Execute function with circuit breaker protection"""
        if self.state == CircuitState.OPEN:
            if self._should_attempt_reset():
                self.state = CircuitState.HALF_OPEN
                logger.info("Circuit breaker entering HALF_OPEN state")
            else:
                raise Exception(
                    f"Circuit breaker OPEN. Service unavailable. "
                    f"Retry after {self.recovery_timeout}s"
                )
        
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except self.expected_exception as e:
            self._on_failure()
            raise e
    
    def _should_attempt_reset(self) -> bool:
        """Check if enough time has passed to attempt recovery"""
        return (
            self.last_failure_time is not None and
            datetime.now() - self.last_failure_time > timedelta(seconds=self.recovery_timeout)
        )
    
    def _on_success(self):
        """Reset circuit breaker on successful call"""
        self.failure_count = 0
        if self.state == CircuitState.HALF_OPEN:
            self.state = CircuitState.CLOSED
            logger.info("Circuit breaker CLOSED - service recovered")
    
    def _on_failure(self):
        """Record failure and potentially open circuit"""
        self.failure_count += 1
        self.last_failure_time = datetime.now()
        
        if self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN
            logger.error(
                f"Circuit breaker OPEN after {self.failure_count} failures"
            )


class LLMConfig:
    """Configuration for LLM controller"""
    
    def __init__(
        self,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        timeout: int = 60,
        temperature_warning: bool = True,
        silent_failures: bool = False,
        enable_circuit_breaker: bool = True,
        circuit_breaker_threshold: int = 5,
        circuit_breaker_timeout: int = 60
    ):
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.temperature_warning = temperature_warning
        self.silent_failures = silent_failures
        self.enable_circuit_breaker = enable_circuit_breaker
        self.circuit_breaker_threshold = circuit_breaker_threshold
        self.circuit_breaker_timeout = circuit_breaker_timeout
        
        self._validate()
    
    def _validate(self):
        """Validate configuration values"""
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if self.retry_delay < 0:
            raise ValueError("retry_delay must be non-negative")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        if self.circuit_breaker_threshold <= 0:
            raise ValueError("circuit_breaker_threshold must be positive")


class BaseLLMController(ABC):
    """Base class for LLM controllers with common functionality"""
    
    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self.circuit_breaker = None
        
        if self.config.enable_circuit_breaker:
            self.circuit_breaker = CircuitBreaker(
                failure_threshold=self.config.circuit_breaker_threshold,
                recovery_timeout=self.config.circuit_breaker_timeout
            )
    
    @abstractmethod
    def _make_api_call(
        self,
        prompt: str,
        response_format: dict,
        temperature: float
    ) -> str:
        """Make the actual API call - implemented by subclasses"""
        pass
    
    def get_completion(
        self,
        prompt: str,
        response_format: Optional[dict] = None,
        temperature: float = 0.7
    ) -> str:
        """Get completion with retry logic, validation, and circuit breaker"""
        
        # Input validation
        if not prompt or not prompt.strip():
            logger.warning("Empty prompt provided")
            if self.config.silent_failures:
                return self._generate_empty_response(response_format)
            raise ValueError("Prompt cannot be empty")
        
        # Validate and clamp temperature
        original_temp = temperature
        temperature = max(0.0, min(1.0, temperature))
        if self.config.temperature_warning and temperature != original_temp:
            logger.warning(
                f"Temperature clamped from {original_temp} to {temperature}"
            )
        
        # Default response format
        if response_format is None:
            response_format = {"type": "json_object"}
        
        # Execute with circuit breaker if enabled
        if self.circuit_breaker:
            try:
                return self.circuit_breaker.call(
                    self._get_completion_with_retry,
                    prompt,
                    response_format,
                    temperature
                )
            except Exception as e:
                logger.error(f"Circuit breaker rejected request: {e}")
                if self.config.silent_failures:
                    return self._generate_empty_response(response_format)
                raise
        else:
            return self._get_completion_with_retry(
                prompt, response_format, temperature
            )
    
    def _get_completion_with_retry(
        self,
        prompt: str,
        response_format: dict,
        temperature: float
    ) -> str:
        """Execute API call with retry logic"""
        last_exception = None
        
        for attempt in range(self.config.max_retries):
            try:
                result = self._make_api_call(prompt, response_format, temperature)
                
                # Validate JSON response
                try:
                    json.loads(result)
                    logger.debug(
                        f"Successfully got completion (attempt {attempt + 1})"
                    )
                    return result
                except json.JSONDecodeError as e:
                    logger.warning(
                        f"Invalid JSON returned (attempt {attempt + 1}): {e}"
                    )
                    last_exception = e
                    
                    if attempt == self.config.max_retries - 1:
                        if self.config.silent_failures:
                            return self._generate_empty_response(response_format)
                        raise
                    
                    time.sleep(self.config.retry_delay * (attempt + 1))
                    continue
                    
            except Exception as api_error:
                logger.warning(
                    f"API error (attempt {attempt + 1}): {api_error}"
                )
                last_exception = api_error
                
                if attempt == self.config.max_retries - 1:
                    if self.config.silent_failures:
                        return self._generate_empty_response(response_format)
                    raise
                
                time.sleep(self.config.retry_delay * (attempt + 1))
                continue
        
        # Should not reach here, but just in case
        if self.config.silent_failures:
            return self._generate_empty_response(response_format)
        raise last_exception or Exception("Unknown error in completion")
    
    def _generate_empty_response(self, response_format: dict) -> str:
        """Generate an empty response matching the expected JSON schema format"""
        try:
            if "json_schema" not in response_format:
                return json.dumps({})
            
            schema = response_format["json_schema"]["schema"]
            result = {}
            
            if "properties" in schema:
                for prop_name, prop_schema in schema["properties"].items():
                    result[prop_name] = self._generate_empty_value(
                        prop_schema.get("type", "string"),
                        prop_schema.get("items")
                    )
            
            return json.dumps(result)
        except Exception as e:
            logger.error(f"Error generating empty response: {e}")
            return json.dumps({})
    
    def _generate_empty_value(
        self,
        schema_type: str,
        schema_items: dict = None
    ) -> Any:
        """Generate an empty value based on JSON schema type"""
        type_defaults = {
            "array": [],
            "string": "",
            "object": {},
            "number": 0,
            "integer": 0,
            "boolean": False
        }
        return type_defaults.get(schema_type, None)


class OpenAIController(BaseLLMController):
    """OpenAI API controller with improved error handling"""
    
    def __init__(
        self,
        model: str = "gpt-4",
        api_key: Optional[str] = None,
        config: Optional[LLMConfig] = None
    ):
        super().__init__(config)
        
        try:
            from openai import OpenAI
            
            self.model = model
            if api_key is None:
                api_key = os.getenv('OPENAI_API_KEY')
            if api_key is None:
                raise ValueError(
                    "OpenAI API key not found. "
                    "Set OPENAI_API_KEY environment variable."
                )
            
            self.client = OpenAI(
                api_key=api_key,
                timeout=self.config.timeout
            )
            
            logger.info(
                f"Successfully initialized OpenAI controller with model: {model}"
            )
            
        except ImportError:
            logger.error("OpenAI package not found")
            raise ImportError(
                "OpenAI package not found. Install it with: pip install openai"
            )
        except Exception as e:
            logger.error(f"Error initializing OpenAI controller: {e}")
            raise
    
    def _make_api_call(
        self,
        prompt: str,
        response_format: dict,
        temperature: float
    ) -> str:
        """Make OpenAI API call"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You must respond with a valid JSON object."
                },
                {"role": "user", "content": prompt}
            ],
            response_format=response_format,
            temperature=temperature,
            timeout=self.config.timeout
        )
        
        return response.choices[0].message.content


class AzureOpenAIController(BaseLLMController):
    """Azure OpenAI API controller with improved error handling"""
    
    def __init__(
        self,
        deployment_name: Optional[str] = None,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        api_version: Optional[str] = None,
        config: Optional[LLMConfig] = None
    ):
        super().__init__(config)
        
        try:
            from openai import AzureOpenAI
            
            self.deployment_name = (
                deployment_name or
                os.getenv('AZURE_OPENAI_API_DEPLOYMENT_NAME')
            )
            api_key = api_key or os.getenv('AZURE_OPENAI_API_KEY')
            endpoint = (
                endpoint or
                os.getenv('AZURE_OPENAI_ENDPOINT',
                         "https://openaisk123.openai.azure.com/")
            )
            api_version = (
                api_version or
                os.getenv('AZURE_OPENAI_API_VERSION', '2025-03-01-preview')
            )
            
            # Validate required parameters
            missing = []
            if not self.deployment_name:
                missing.append('AZURE_OPENAI_API_DEPLOYMENT_NAME')
            if not api_key:
                missing.append('AZURE_OPENAI_API_KEY')
            if not endpoint:
                missing.append('AZURE_OPENAI_ENDPOINT')
            
            if missing:
                raise ValueError(
                    f"Missing required Azure OpenAI configuration: "
                    f"{', '.join(missing)}"
                )
            
            self.client = AzureOpenAI(
                api_key=api_key,
                api_version=api_version,
                azure_endpoint=endpoint,
                timeout=self.config.timeout
            )
            
            logger.info(
                f"Successfully initialized Azure OpenAI controller with "
                f"deployment: {self.deployment_name}"
            )
            
        except ImportError:
            raise ImportError(
                "OpenAI package not found. Install it with: pip install openai"
            )
        except Exception as e:
            logger.error(f"Error initializing Azure OpenAI controller: {e}")
            raise
    
    def _make_api_call(
        self,
        prompt: str,
        response_format: dict,
        temperature: float
    ) -> str:
        """Make Azure OpenAI API call"""
        response = self.client.chat.completions.create(
            model=self.deployment_name,
            messages=[
                {
                    "role": "system",
                    "content": "You must respond with a valid JSON object."
                },
                {"role": "user", "content": prompt}
            ],
            response_format=response_format,
            temperature=temperature,
            timeout=self.config.timeout
        )
        
        return response.choices[0].message.content


class OllamaController(BaseLLMController):
    """Ollama API controller with improved error handling"""
    
    def __init__(
        self,
        model: str = "llama2",
        config: Optional[LLMConfig] = None
    ):
        super().__init__(config)
        
        try:
            from litellm import completion
            self.completion = completion
            self.model = model
            
            logger.info(
                f"Successfully initialized Ollama controller with model: {model}"
            )
            
        except ImportError:
            logger.error("litellm package not found")
            raise ImportError(
                "litellm package not found. Install it with: pip install litellm"
            )
        except Exception as e:
            logger.error(f"Error initializing Ollama controller: {e}")
            raise
    
    def _make_api_call(
        self,
        prompt: str,
        response_format: dict,
        temperature: float
    ) -> str:
        """Make Ollama API call via litellm"""
        response = self.completion(
            model=f"ollama_chat/{self.model}",
            messages=[
                {
                    "role": "system",
                    "content": "You must respond with a valid JSON object."
                },
                {"role": "user", "content": prompt}
            ],
            response_format=response_format,
            temperature=temperature,
            timeout=self.config.timeout
        )
        
        return response.choices[0].message.content


class GroqController(BaseLLMController):
    """Groq API controller with improved error handling"""
    
    def __init__(
        self,
        model: str = "mixtral-8x7b-32768",
        api_key: Optional[str] = None,
        config: Optional[LLMConfig] = None
    ):
        super().__init__(config)
        
        try:
            from groq import Groq
            
            self.model = model
            if api_key is None:
                api_key = os.getenv('GROQ_API_KEY')
            if api_key is None:
                raise ValueError(
                    "Groq API key not found. "
                    "Set GROQ_API_KEY environment variable."
                )
            
            self.client = Groq(
                api_key=api_key,
                timeout=self.config.timeout
            )
            
            logger.info(
                f"Successfully initialized Groq controller with model: {model}"
            )
            
        except ImportError:
            logger.error("Groq package not found")
            raise ImportError(
                "Groq package not found. Install it with: pip install groq"
            )
        except Exception as e:
            logger.error(f"Error initializing Groq controller: {e}")
            raise
    
    def _make_api_call(
        self,
        prompt: str,
        response_format: dict,
        temperature: float
    ) -> str:
        """Make Groq API call"""
        # Build messages
        messages = [
            {
                "role": "system",
                "content": "You must respond with a valid JSON object."
            },
            {"role": "user", "content": prompt}
        ]
        
        # Groq API call parameters
        call_params = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "timeout": self.config.timeout
        }
        
        # Add response_format if it's json_object type
        # Groq supports JSON mode for compatible models
        if response_format and response_format.get("type") == "json_object":
            call_params["response_format"] = {"type": "json_object"}
        
        response = self.client.chat.completions.create(**call_params)
        
        return response.choices[0].message.content


class LLMController:
    """Main LLM controller factory with configuration management"""
    
    def __init__(
        self,
        backend: Literal["openai", "azure", "ollama", "groq"] = "openai",
        model: str = "gpt-4",
        api_key: Optional[str] = None,
        config: Optional[LLMConfig] = None,
        **backend_kwargs
    ):
        """
        Initialize LLM controller with specified backend.
        
        Args:
            backend: LLM backend to use (openai/azure/ollama/groq)
            model: Model name or deployment name
            api_key: API key for the service
            config: LLMConfig object for advanced configuration
            **backend_kwargs: Additional backend-specific parameters
        """
        try:
            self.config = config or LLMConfig()
            
            if backend == "openai":
                self.llm = OpenAIController(model, api_key, self.config)
            elif backend == "azure":
                deployment_name = backend_kwargs.get('deployment_name') or model
                self.llm = AzureOpenAIController(
                    deployment_name=deployment_name,
                    api_key=api_key,
                    endpoint=backend_kwargs.get('endpoint'),
                    api_version=backend_kwargs.get('api_version'),
                    config=self.config
                )
            elif backend == "ollama":
                self.llm = OllamaController(model, self.config)
            elif backend == "groq":
                self.llm = GroqController(model, api_key, self.config)
            else:
                raise ValueError(
                    f"Backend must be one of: 'openai', 'azure', 'ollama', 'groq'. "
                    f"Got: {backend}"
                )
            
            self.backend = backend
            self.model = model
            
            logger.info(
                f"Successfully initialized LLMController with backend: {backend}, "
                f"model: {model}"
            )
            
        except Exception as e:
            logger.error(f"Error initializing LLMController: {e}")
            raise
    
    def get_completion(
        self,
        prompt: str,
        response_format: Optional[dict] = None,
        temperature: float = 0.7
    ) -> str:
        """
        Get completion from the configured LLM backend.
        
        Args:
            prompt: The input prompt
            response_format: JSON schema for structured output
            temperature: Sampling temperature (0.0 to 1.0)
        
        Returns:
            str: JSON string response from the LLM
        """
        return self.llm.get_completion(prompt, response_format, temperature)
    
    def batch_completions(
        self,
        prompts: List[str],
        response_format: Optional[dict] = None,
        temperature: float = 0.7
    ) -> List[str]:
        """
        Get completions for multiple prompts (sequential for now).
        
        Args:
            prompts: List of prompts
            response_format: JSON schema for structured output
            temperature: Sampling temperature
        
        Returns:
            List[str]: List of JSON string responses
        """
        results = []
        for prompt in prompts:
            try:
                result = self.get_completion(prompt, response_format, temperature)
                results.append(result)
            except Exception as e:
                logger.error(f"Error in batch completion: {e}")
                if self.config.silent_failures:
                    results.append(self.llm._generate_empty_response(response_format))
                else:
                    raise
        
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the controller"""
        stats = {
            "backend": self.backend,
            "model": self.model,
            "config": {
                "max_retries": self.config.max_retries,
                "timeout": self.config.timeout,
                "silent_failures": self.config.silent_failures,
                "circuit_breaker_enabled": self.config.enable_circuit_breaker
            }
        }
        
        if self.llm.circuit_breaker:
            stats["circuit_breaker"] = {
                "state": self.llm.circuit_breaker.state.value,
                "failure_count": self.llm.circuit_breaker.failure_count
            }
        
        return stats