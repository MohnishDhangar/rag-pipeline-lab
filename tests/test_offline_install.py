"""A local reader does not need OAuth. An OAuth session always needs real RS256 support."""
import builtins
from pathlib import Path
from types import SimpleNamespace
import tomllib

import pytest


def test_package_separates_offline_dependencies_from_oauth():
    project = tomllib.loads(Path('pyproject.toml').read_text())['project']
    extras = project['optional-dependencies']
    for dep in project['dependencies'] + extras['search']:
        assert 'jwt' not in dep.lower() and 'cryptography' not in dep.lower()
    for extra in ('oauth', 'rag', 'dev'):
        assert 'PyJWT[crypto]>=2.8' in extras[extra]


@pytest.mark.parametrize('mode', ['absent', 'symmetric_only'])
def test_missing_signature_backend_fails_before_credentials_or_transport(monkeypatch, mode):
    from rag_lab.llms import chatgpt_oauth as auth

    def fail(*args):
        pytest.fail('Touched credentials or HTTP without a usable signature backend')

    real = builtins.__import__

    def without_crypto(name, *args, **kwargs):
        if name == 'jwt' or name.startswith('jwt.'):
            if mode == 'absent':
                raise ModuleNotFoundError('jwt')
            return SimpleNamespace(algorithms=SimpleNamespace(get_default_algorithms=lambda: {'HS256': object()}))
        return real(name, *args, **kwargs)

    monkeypatch.setattr(auth, 'CredentialStore', fail)
    monkeypatch.setattr(auth.requests, 'Session', fail)
    monkeypatch.setattr(builtins, '__import__', without_crypto)
    with pytest.raises(auth.AuthenticationError, match='oauth'):
        auth.OAuthSession()


def test_oauth_extra_keeps_the_crypto_backend_in_the_development_environment():
    from rag_lab.llms.chatgpt_oauth import OAuthSession
    session = OAuthSession(store=object(), http=object())
    assert 'RS256' in session.jwt.algorithms.get_default_algorithms()
