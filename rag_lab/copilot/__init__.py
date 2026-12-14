"""Private, question-only retrieval. Importing this package does not initialize inference."""
from typing import Literal, get_args


SearchBackend = Literal['bm25', 'colbert', 'comparison', 'adjacent', 'sections',
                        'windows', 'bm25-windows', 'focused', 'evidence']
BACKENDS = get_args(SearchBackend)
WINDOW_BACKENDS = ('windows', 'bm25-windows', 'focused', 'evidence')
