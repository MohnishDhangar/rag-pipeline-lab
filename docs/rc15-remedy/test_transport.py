"""No sockets or judge required. Run with the paired study/second.py."""
import http.client
import json
import runpy
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.mark.parametrize('text', ['batch size', 'café ± 4', 'β₂ × 10−9 → Δ', '条件付きの精度'])
def test_unicode_wire(monkeypatch, tmp_path, text):
    script = Path(__file__).resolve().parent/'evaluation/study/second.py'
    monkeypatch.chdir(tmp_path)
    Path('key.json').write_text('[]')
    namespace = runpy.run_path(str(script))
    client = MagicMock()
    response = client.getresponse.return_value
    response.status = 200
    response.read.return_value = b'{"ok":true}'
    payload = namespace['payload']({'question':text})
    with patch.object(http.client,'HTTPConnection',return_value=client):
        assert namespace['call']('generate',payload)=={'ok':True}
        method, path, body, headers = client.request.call_args.args
        assert method=='POST' and path=='/api/generate'
        assert body==namespace['dump'](payload).encode('utf-8')
        assert json.loads(body.decode('utf-8'))==payload
        assert 'charset=utf-8' in headers['Content-Type']
        client.close.assert_called_once()
        namespace['call']('tags')
        assert client.request.call_args.args[:3]==('GET','/api/tags',None)
