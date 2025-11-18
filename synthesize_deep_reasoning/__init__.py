"""Package initializer for the synthesize_deep_reasoning package.

Making this directory a proper package allows imports like
`from synthesize_deep_reasoning import helper` or
`python -m synthesize_deep_reasoning.synthesize` to work reliably.
"""

# Expose common symbols at package level if desired (optional).
__all__ = [
    # modules
    'helper', 'model_utils', 'synthesize',
]
