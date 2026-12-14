"""Cloud Gemini endpoint configuration and lazy Application Default Credentials."""
from dataclasses import asdict, dataclass
import os
import re


def block_legacy_paid_cloud():
    from .gpt_adapter import InferenceError

    raise InferenceError('Live Cloud execution requires an authorized project budget and a budgeted runner',
                         code='cloud_budget_unavailable')


def cloud_session(project):
    from google.auth import default
    from google.auth.exceptions import GoogleAuthError
    from google.auth.transport.requests import AuthorizedSession
    from .gpt_adapter import InferenceError

    try:
        credentials, _ = default(scopes=['https://www.googleapis.com/auth/cloud-platform'], quota_project_id=project)
    except GoogleAuthError:
        raise InferenceError('Cloud Gemini requires valid Application Default Credentials', code='authentication') from None
    return AuthorizedSession(credentials, max_refresh_attempts=0)


@dataclass(frozen=True)
class CloudSettings:
    project: str
    location: str = 'global'
    tier: str = 'flex'
    timeout_seconds: int = 600

    def __post_init__(self):
        if not re.fullmatch(r'[a-z][a-z0-9-]{4,28}[a-z0-9]|[0-9]+', self.project):
            raise ValueError('Set RAG_CLOUD_PROJECT to an explicit Google Cloud project ID or number')
        if not re.fullmatch(r'global|[a-z][a-z0-9]*(?:-[a-z0-9]+)*', self.location):
            raise ValueError('Invalid Cloud Gemini location')
        if self.tier not in ('flex', 'standard') or (self.tier == 'flex' and self.location != 'global'):
            raise ValueError('Cloud Gemini tier must be flex or standard, and Flex requires global')
        if not 1 <= self.timeout_seconds <= 1800:
            raise ValueError('RAG_CLOUD_TIMEOUT_SECONDS must be between 1 and 1800')

    @classmethod
    def from_env(cls):
        return cls(os.getenv('RAG_CLOUD_PROJECT', ''), os.getenv('RAG_CLOUD_LOCATION', 'global'),
                   os.getenv('RAG_CLOUD_TIER', 'flex'), int(os.getenv('RAG_CLOUD_TIMEOUT_SECONDS', '600')))

    @property
    def endpoint(self):
        prefix = '' if self.location == 'global' else f'{self.location}-'
        return f'https://{prefix}aiplatform.googleapis.com/v1'

    @property
    def resource(self):
        return f'projects/{self.project}/locations/{self.location}'

    def identity(self):
        return asdict(self)

    def headers(self):
        headers = {'X-Vertex-AI-LLM-Request-Type': 'shared', 'X-Server-Timeout': str(self.timeout_seconds)}
        if self.tier == 'flex':
            headers['X-Vertex-AI-LLM-Shared-Request-Type'] = 'flex'
        return headers


def gemini_request(items, instructions, schema, max_output_tokens):
    contents = [{'role': 'model' if message['role'] == 'assistant' else 'user',
                 'parts': [{'text': message['content']}]} for message in items]
    config = {'maxOutputTokens': max_output_tokens}
    if schema is not None:
        config.update(responseMimeType='application/json', responseJsonSchema=schema)
    request = {'contents': contents, 'generationConfig': config}
    if instructions:
        request['systemInstruction'] = {'parts': [{'text': instructions}]}
    return request


def gemini_usage(data):
    raw = data.get('usageMetadata') or {}
    thinking = raw.get('thoughtsTokenCount', 0)
    return {'input_tokens': raw.get('promptTokenCount', 0),
            'output_tokens': raw.get('candidatesTokenCount', 0) + thinking,
            'total_tokens': raw.get('totalTokenCount', 0), 'thinking_tokens': thinking,
            'cached_input_tokens': raw.get('cachedContentTokenCount', 0),
            'traffic_type': raw.get('trafficType')}


def gemini_text(data):
    from .gpt_adapter import InferenceError

    candidates = data.get('candidates') or []
    finish_reason = candidates[0].get('finishReason') if candidates else None
    if finish_reason == 'MAX_TOKENS':
        raise InferenceError('Gemini exhausted its output token limit', code='output_token_limit')
    if finish_reason != 'STOP':
        raise InferenceError('Gemini response incomplete or blocked', code='incomplete_response')
    parts = candidates[0].get('content', {}).get('parts', [])
    text = ''.join(part.get('text', '') for part in parts if not part.get('thought'))
    if not text.strip():
        raise InferenceError('Gemini returned no answer text', code='empty_response')
    return text


def cloud_quota_failure(response):
    """Inspect Google structured errors without exposing their text or metadata."""
    try:
        details = response.json()['error']['details']
    except (KeyError, TypeError, ValueError):
        return False
    return isinstance(details, list) and any(
        isinstance(detail, dict) and detail.get('@type') == 'type.googleapis.com/google.rpc.QuotaFailure'
        for detail in details
    )
