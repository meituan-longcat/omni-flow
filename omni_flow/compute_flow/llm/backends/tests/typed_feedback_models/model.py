"""A token-local embedding contract on the ordinary tiny hybrid compute model."""
from sglang.srt.models.qwen3_5_text import Qwen3_5MoeForCausalLM as BaseModel
from omni_flow.compute_flow.llm.backends.sglang.speculative_feedback import TokenLocalFeedback
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY


class Qwen3_5MoeForCausalLM(BaseModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.speculative_feedback_contract = TokenLocalFeedback(
            self._candidate_embeddings, self._accepted_outputs)

    def _candidate_embeddings(self, tokens, positions):
        return {SEQUENCE_INPUT_EMBS_KEY: self.get_input_embeddings()(tokens)}

    def _accepted_outputs(self, tokens, positions):
        # The shared standard-output adapter materializes exact token embeddings.
        return {}


EntryClass = Qwen3_5MoeForCausalLM
