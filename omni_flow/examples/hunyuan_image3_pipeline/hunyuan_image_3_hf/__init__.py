"""Vendored HunyuanImage-3 model components.

Import the required submodule explicitly. Importing the complete model here
creates a package -> model -> processor -> tokenizer cycle when independent
request callbacks first import processor and tokenizer on different threads.
VAE and prompt-processing callers also do not need the language model's
optional attention dependencies.
"""

# Initialize the shared lazy tokenizer dependency under the package import lock
# before independent processor and tokenizer imports enter it concurrently.
from transformers import PreTrainedTokenizerFast as _PreTrainedTokenizerFast
