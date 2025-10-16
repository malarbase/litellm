from typing import Any, Dict, Optional, Tuple, Union

import httpx

from litellm.llms.gemini.count_tokens.handler import GoogleAIStudioTokenCounter
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase


class VertexAITokenCounter(GoogleAIStudioTokenCounter, VertexBase):
    async def acount_tokens(
        self,
        contents: Any,
        model: str,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        timeout: Optional[Union[float, httpx.Timeout]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Override to use local tokenizer for Claude models instead of API calls.
        This is faster, free, and works offline.
        
        For Gemini models, falls back to parent implementation which makes API calls.
        """
        # Extract messages from kwargs if provided
        messages = kwargs.get("messages")
        
        # Check if this is a Claude model
        is_claude = (
            model and (
                model.startswith("claude") or 
                "claude" in model.lower() or 
                "anthropic" in model.lower()
            )
        )
        
        # For Claude models with messages, use local tokenizer
        if is_claude and messages:
            import litellm
            # Use LiteLLM's built-in token counter (uses Claude's tokenizer)
            token_count = litellm.token_counter(model=model, messages=messages)
            return {"totalTokens": token_count}
        
        # For Gemini or when we have contents, use parent implementation
        if contents:
            return await super().acount_tokens(
                contents=contents,
                model=model,
                api_key=api_key,
                api_base=api_base,
                timeout=timeout,
                **kwargs,
            )
        
        return {"totalTokens": 0}
    
    async def validate_environment(
        self,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        headers: Optional[Dict[str, Any]] = None,
        model: str = "",
        litellm_params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], str]:
        """
        Returns a Tuple of headers and url for the Vertex AI countTokens endpoint.
        """
        litellm_params = litellm_params or {}
        vertex_credentials = self.get_vertex_ai_credentials(litellm_params=litellm_params)
        vertex_project = self.get_vertex_ai_project(litellm_params=litellm_params)
        vertex_location = self.get_vertex_ai_location(litellm_params=litellm_params)
        should_use_v1beta1_features = self.is_using_v1beta1_features(litellm_params)
        _auth_header, vertex_project = await self._ensure_access_token_async(
            credentials=vertex_credentials,
            project_id=vertex_project,
            custom_llm_provider="vertex_ai",
        )

        auth_header, api_base = self._get_token_and_url(
            model=model,
            gemini_api_key=None,
            auth_header=_auth_header,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_credentials=vertex_credentials,
            stream=False,
            custom_llm_provider="vertex_ai",
            api_base=None,
            should_use_v1beta1_features=should_use_v1beta1_features,
            mode="count_tokens",
        )
        headers = {
            "Authorization": f"Bearer {auth_header}",
        }
        return headers, api_base