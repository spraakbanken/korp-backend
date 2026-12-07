"""Tree query translation plugin based on CQP/Tree (https://github.com/Niklas-Deworetzki/cqp-tree).

Enable with PLUGINS=["plugins.tree_query_translation"].
"""

import re
from collections.abc import Mapping
from typing import Any
from pathlib import Path

from cqp_tree import translate as tree_translate, default_configuration, known_translators
from cqp_tree.translation import InputError, ParsingFailed, NotSupported, UnableToGuessTranslatorError

from korp.dependencies import Ctx

class TreeQueryTranslator:
    """Tree query translator supporting Grew, dep_search, deptreepy and more.

    Korp shares this instance across concurrent requests. Keep per-query parser and compilation state local to
    each call, and treat any configuration stored on the instance as read-only during translation.
    """

    languages =  frozenset(known_translators.keys())
    cqptree_config = default_configuration()

    async def translate(self, ctx: Ctx, language: str, query: str) -> str:  # ruff: ignore[no-self-use, unused-method-argument]
        """Translate a tree query in one of the languages supported by CQP/Tree into a CQP expression.

        Returns:
            One CQP expression.

        Raises:
            ValueError: If the input cannot be parsed in any of the languages supported by CQP/Tree.
        """

        try: 
            translation = tree_translate(query, self.cqptree_config, prohibit_recipes=True)
        except Exception as error:
            raise ValueError("{}".format(error))

        # Return one non-empty CQP expression without a trailing semicolon or outer within clause.
        return translation


def create_translator(config: Mapping[str, Any]) -> TreeQueryTranslator:  # ruff: ignore[unused-function-argument]
    """Create a query translator provider for this plugin.

    Korp calls this factory at app creation with this plugin's `PLUGINS_CONFIG` entry (or an empty mapping).
    Validate settings and initialize reusable library configuration here.

    Returns:
        The configured provider.
    """
    return TreeQueryTranslator()


QUERY_TRANSLATOR_FACTORY = create_translator

