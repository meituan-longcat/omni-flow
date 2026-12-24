# Dense text input embeddings

Set `input_embedding_lookup: true` on an LLM role to populate its existing
embedding history column from the actual engine embedding lookup. The default
is `false`; the previous sparse text-input behavior is unchanged.

The role must declare a persisted embedding field with one positive width and
a floating dtype. The shared backend derives the actual field names, dtype and
width from that declaration. No model, architecture, request or session identity
selects this implementation. Existing native prompt/business hooks conflict and
fail at startup. Requests must contain unique `full_text_ids` and no supplied
modality facets or preassembled history identities; conflicts fail before lookup.

The original HTTP Entry, parser, graph nodes, admission, model sampler,
RequestCache, history/KV preparation, asynchronous publication and final receipts
remain in use. After admission, the native business adapter materializes current
parsed IDs through the original output service. It invokes the existing
`EmbeddingInput` transaction with its declared `input_ids`, `input_ids_offset`
and `embs` outputs. The original writer checks their schema and joins physical
completion. The adapter verifies returned IDs against the parsed IDs, then
passes the original tensor source to the existing `ext_emb` facet assembler.
Aligned model/hash vectors preserve plain-text identity exactly; scalar pad
replacement is not used. Generated-token embedding feedback still comes from
the original model sample implementation.

These values are **token embeddings**, not final transformer hidden states.
The current embedding service completes GPU-to-CPU output writes before
returning CPU source descriptors. History subsequently copies from those CPU
sources. Both operations belong to main-request TTFT. This mode does not claim
direct GPU-to-history copying. `OMNI_FLOW_RPC_STAGE_DIAGNOSTICS=lifecycle`
records `input_embedding_lookup` phases `begin`, `ids_ready`,
`embedding_complete`, `identity_validated`, and `facet_ready`, so the initial
ID materialization, lookup/physical completion, and returned-ID materialization
remain distinguishable. These nested windows must not be added to total TTFT.

Only current rows are looked up. To test a 61440-row prefix plus a 4096-row
increment, issue an actual seed on the session with `step: 0`, await its original
completion/receipts, then issue only the 4096 new IDs with `step: 61440`. Seed
generation may have stored an extra sampled row; the explicit append step uses
the original truncate contract to remove it. Record seed cost separately. Do
not prepend a second BOS to the dense appended facet: the existing assembler
rejects the text-only BOS-stripping rule for a dense facet. Never fake a cursor,
publication, prefix hit, or input tensor using JSON metadata.

Cancellation and Finish use the existing GenerateOwner ordering: accepted
Prepare futures are never dropped, and Finish follows their physical return;
admission failure can call Cancel/Finish without Prepare and never calls a late
Prepare afterward. The adapter records only cancellation, accepted IO drain and
uncertainty for that original activation. Output cannot create an entry. It
does not implement a second activation scheduler or accept fabricated callbacks
after Finish. An uncertain embedding/read error remains a Finish failure;
the original GenerateOwner quarantines and retains its lifecycle. A future
shared typed BusinessReply error would avoid losing the initial error kind at
the Prepare ABI boundary; this patch does not expand that ABI.

Protocol fixtures cover multiple dtypes/widths, exact IDs/hash identity, 60K seed
versus 4K current rows, original source projection, cancellation during accepted
IO, pre-Prepare cancellation, repeated Finish, and uncertainty retention. They
do not replace a real engine/MM correctness run. Dense acceptance also requires
reading the published 4096 history rows through the original provider and
comparing them with the actual embedding service output. Numerical forward
masking does not read input embedding values, so successful generation alone
cannot prove a correct dense copy. Disable all value readbacks/digests during
performance measurements.

For the C1 readback, also set `input_embedding_lookup_verify: true`. This requires
an explicit nonnegative `request_step` so the intended published interval is
unambiguous. It uses the original output service's bounded binary reads to hash
the actual completed embedding source. On successful Finish, after original
publication receipts have joined, the original provider obtains a fresh
read-only snapshot with `create: false`, checks the published token IDs, reads
exactly the new interval, compares dtype/shape and BLAKE3 bytes, and closes that
snapshot. The request must still be admitted; a missing/closing request fails
instead of being resurrected. Cancellation or an earlier Finish failure skips
the readback. Unknown read/close completion fails the original Finish and retains
the original snapshot owner.

Each `[detail.input_embedding.verify]` record contains original owner/request and
snapshot operation, interval, actual history length, byte digest and nonzero-byte
count. Compare the seed's `input_ids_blake3` with the append's
`prefix_ids_blake3` to prove the 61440-row prefix IDs remain unchanged. The
append must report `[61440,65536)`, source/history byte digests equal, expected
BF16 `[4096,2048]` layout, and a nonzero source for this fixture. Probe IO and
hashing are correctness-only overhead; both configuration flags and the precise
measurement boundary must accompany results. Accept a new composition only after
these actual records and the original final receipts have been inspected.

The production C1 on 2026-11-24 completed both intervals with exact source/history
byte matches, preserved prefix IDs, observed `input_len=65536` and
`cached_input_len=61440`, successful original Finish and normal Role/MM process
drain. This correctness run included diagnostics and source/history digests;
it is not a performance claim or transformer hidden-state validation. The
relocatable entry and acceptance steps are in
`benchmark/framework/production/README.md`.

The subsequent native embedding-control change replaces embedding entries in
the Python scheduler RPC pending list with the original native transaction's
preparation/compute/close continuation. It uses the shared owned Future executor
and CompletionPort. Python at the SGLang boundary only performs existing TP
agreement, synchronous model/tensor computation and the existing engine reply
send. Actual stream capture, phase acknowledgement and grant drain are native;
unknown completion retains the original phase/grant and never yields an ACK.
Custom asynchronous business RPCs keep their original callback owner. This
later composition requires its own protocol tests and real C1; the earlier C1
does not validate it.

The embedding control capacity bounds all accepted, unretired transactions as well as outstanding CompletionPort observations. Draining a Prepared/Reply notification does not reopen transaction admission; only original reply transfer and retirement do. The compute stream is captured inside the original forward stream context before it is restored.

Native embedding continuation completion is bound at startup to the exact original scheduler NativeAsyncLoop instance. Native IO only signals its shared progress generation/ConditionVariable; no Python callback or new executor advances it. A retained ready observation prevents completion in the poll-to-wait gap from being lost. Snapshot consumption detaches that notification only; original phase/grant completion remains authoritative. Loop close rejects undelivered native observations. The shared observer API is same-extension Rust binding, not a cross-cdylib trait/object ABI.

Unknown completions retained directly after notification failure or an interrupted native continuation are also observed by the next snapshot. That consumes only their wake-up observation, so the original host can wait again; the transaction, physical handles and uncertainty remain retained, and compute, reply and retirement remain forbidden. Consuming an error notification never authorizes resource release.
