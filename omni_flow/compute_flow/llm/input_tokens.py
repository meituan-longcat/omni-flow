"""Startup-only model input namespace; output vocabulary stays independent."""
from dataclasses import dataclass


@dataclass(frozen=True)
class InputTokenDomain:
    """Sorted disjoint half-open ranges of model-decodable nonnegative int32 IDs.

    A model declaring IDs outside its output vocabulary must decode or replace
    them before embedding lookup. This declaration never enlarges output logits
    or changes MM content identities. Input logprobs for such IDs are undefined.
    """

    ranges: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if not isinstance(self.ranges, tuple) or not 1 <= len(self.ranges) <= 64:
            raise ValueError("input token domain requires 1..64 immutable ranges")
        previous = 0
        for pair in self.ranges:
            if (not isinstance(pair, tuple) or len(pair) != 2
                    or any(type(value) is not int for value in pair)):
                raise ValueError("input token ranges must be integer pairs")
            start, end = pair
            if not previous <= start < end <= 2**31:
                raise ValueError("input token ranges must be ordered, disjoint and int32")
            previous = end


def model_input_token_domain(model, vocab_size):
    """Only the loaded model can declare an alternate input encoding."""
    getter = getattr(model, "get_input_token_domain", None)
    domain = InputTokenDomain(((0, int(vocab_size)),)) if getter is None else getter()
    if not isinstance(domain, InputTokenDomain):
        raise TypeError("get_input_token_domain must return InputTokenDomain")
    if domain.ranges[0][0] != 0 or domain.ranges[0][1] < vocab_size:
        raise ValueError("input token domain must include the complete output vocabulary")
    return {"ranges": [list(pair) for pair in domain.ranges]}


def agreed_input_token_domain(descriptors, vocab_size):
    """Freeze the same namespace across all serving workers before admission."""
    domains = [row.get("input_token_domain") for row in descriptors]
    if not domains or any(domain is None or domain != domains[0] for domain in domains):
        raise ValueError("SGLang workers did not agree on the model input token domain")
    value = domains[0]
    if not isinstance(value, dict) or set(value) != {"ranges"}:
        raise ValueError("invalid worker input token domain")
    domain = InputTokenDomain(tuple(tuple(pair) for pair in value["ranges"]))
    if domain.ranges[0][0] != 0 or domain.ranges[0][1] < vocab_size:
        raise ValueError("worker input token domain excludes output vocabulary")
    return value
