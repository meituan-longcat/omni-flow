# CI capability coverage

Valid: `True` · Complete: `False` · Models: `18` · Tasks: `99` · Strict issues: `0`

Baseline ready: `False` · Active: `0/61` · Missing: `61` · Catalog errors: `0`

Benchmark ready: `False` · Tasks: `18/96` · Issues: `80` · Policy: sources≥2, accuracy cases≥16, performance concurrency≥4

| Model | Task | Input signature | Output | Accuracy | Functional | Performance | Data sources | Blocker |
|---|---|---|---|---|---|---|---|---|
| bagel_pipeline | image_understanding | text×1+image×1 (raw) | text×1 | covered (dataset) | planned | covered (dataset) | dataset:mmmu, dataset:realworldqa | functional:missing_request_case |
| bagel_pipeline | text_to_image | text×1 (raw) | image×1 | planned (dataset) | planned | planned | dataset:bagel_benchmark_prompts | accuracy:missing_evaluator; functional:missing_request_case; performance:uncertified_path |
| bagel_pipeline | image_editing | text×1+image×1 (raw) | image×1 | planned (dataset) | planned | planned | dataset:bagel_benchmark_prompts, dataset:gedit_bench | accuracy:missing_evaluator; functional:missing_request_case; performance:uncertified_path |
| cosmos3 | edge_image_reasoning | text×1+image×1 (raw) | text×1 | covered (dataset) | covered (synthetic_workload) | planned (synthetic_workload) | dataset:mmmu, dataset:realworldqa, reference:workloads/cosmos3-edge-reasoner-image, reference:workloads/cosmos3-reasoner-image-50in-100out | performance:missing_baseline |
| cosmos3 | edge_video_reasoning | text×1+video×1 (raw) | text×1 | planned (dataset) | covered (synthetic_workload) | planned (synthetic_workload) | dataset:videomme, reference:workloads/cosmos3-edge-reasoner-video, reference:workloads/cosmos3-reasoner-video-2fps-50in-100out | accuracy:license_review; performance:missing_baseline |
| cosmos3 | nano_image_reasoning | text×1+image×1 (raw) | text×1 | covered (dataset) | covered (synthetic_workload) | planned (synthetic_workload) | dataset:mmmu, dataset:realworldqa, reference:workloads/cosmos3-nano-reasoner-image, reference:workloads/cosmos3-reasoner-image-50in-100out | performance:missing_baseline |
| cosmos3 | nano_video_reasoning | text×1+video×1 (raw) | text×1 | planned (dataset) | covered (synthetic_workload) | planned (synthetic_workload) | dataset:videomme, reference:workloads/cosmos3-nano-reasoner-video, reference:workloads/cosmos3-reasoner-video-2fps-50in-100out | accuracy:license_review; performance:missing_baseline |
| cosmos3 | edge_text_to_video | text×1 (raw) | video×1 | planned (dataset) | planned (synthetic_workload) | planned | dataset:vbench_prompts, reference:workloads/cosmos3-edge-t2v-smoke | accuracy:missing_evaluator; functional:uncertified_path; performance:missing_baseline |
| cosmos3 | edge_image_to_video | text×1+image×1 (raw) | video×1 | planned | planned (synthetic_workload) | planned | reference:workloads/cosmos3-edge-i2v-smoke | accuracy:missing_dataset; functional:uncertified_path; performance:missing_request_case |
| cosmos3 | edge_image_policy | text×1+image×1 (raw) | action×1[horizon=1..120,dimension=1..64] | planned | covered (synthetic_workload) | planned | reference:workloads/cosmos3-edge-image-policy-smoke | accuracy:missing_dataset; performance:missing_request_case |
| cosmos3 | edge_video_policy | text×1+video×1 (raw) | action×1[horizon=1..120,dimension=1..64] | planned | covered (synthetic_workload) | planned | reference:workloads/cosmos3-edge-video-policy-smoke | accuracy:missing_dataset; performance:missing_request_case |
| cosmos3 | edge_inverse_dynamics | text×1+video×1 (raw) | action×1[horizon=1..120,dimension=1..64] | planned | covered (synthetic_workload) | planned | reference:workloads/cosmos3-edge-inverse-smoke | accuracy:missing_dataset; performance:missing_request_case |
| cosmos3 | edge_image_forward_dynamics | text×1+image×1+action×1[horizon=1..120,dimension=1..64] (raw) | video×1 | planned | covered (synthetic_workload) | planned | reference:workloads/cosmos3-edge-image-forward-smoke | accuracy:missing_dataset; performance:missing_request_case |
| cosmos3 | edge_video_forward_dynamics | text×1+video×1+action×1[horizon=1..120,dimension=1..64] (raw) | video×1 | planned | planned (synthetic_workload) | planned | reference:workloads/cosmos3-edge-video-forward-smoke | accuracy:missing_dataset; functional:uncertified_path; performance:missing_request_case |
| cosmos3 | nano_text_to_video | text×1 (raw) | video×1 | planned (dataset) | planned (synthetic_workload) | planned (synthetic_workload) | dataset:vbench_prompts, reference:cosmos/inference_benchmarks.md, reference:vllm-omni/tests/dfx/perf/tests/test_cosmos3_vllm_omni.json, reference:workloads/cosmos3-nano-t2v-smoke | accuracy:missing_evaluator; functional:uncertified_path; performance:missing_baseline |
| cosmos3 | nano_image_to_video | text×1+image×1 (raw) | video×1 | planned | planned (synthetic_workload) | planned (synthetic_workload) | reference:cosmos/inference_benchmarks.md, reference:vllm-omni/tests/dfx/perf/tests/test_cosmos3_vllm_omni.json, reference:workloads/cosmos3-nano-i2v-smoke | accuracy:missing_dataset; functional:uncertified_path; performance:missing_baseline |
| cosmos3 | nano_image_policy | text×1+image×1 (raw) | action×1[horizon=1..120,dimension=1..64] | planned | covered (synthetic_workload) | planned | reference:workloads/cosmos3-nano-image-policy-smoke | accuracy:missing_dataset; performance:missing_request_case |
| cosmos3 | nano_video_policy | text×1+video×1 (raw) | action×1[horizon=1..120,dimension=1..64] | planned | covered (synthetic_workload) | planned | reference:workloads/cosmos3-nano-video-policy-smoke | accuracy:missing_dataset; performance:missing_request_case |
| cosmos3 | nano_inverse_dynamics | text×1+video×1 (raw) | action×1[horizon=1..120,dimension=1..64] | not_applicable | not_applicable | not_applicable | - | - |
| cosmos3 | nano_image_forward_dynamics | text×1+image×1+action×1[horizon=1..120,dimension=1..64] (raw) | video×1 | planned | covered (synthetic_workload) | planned | reference:workloads/cosmos3-nano-image-forward-smoke | accuracy:missing_dataset; performance:missing_request_case |
| cosmos3 | nano_video_forward_dynamics | text×1+video×1+action×1[horizon=1..120,dimension=1..64] (raw) | video×1 | planned | planned (synthetic_workload) | planned | reference:workloads/cosmos3-nano-video-forward-smoke | accuracy:missing_dataset; functional:uncertified_path; performance:missing_request_case |
| deepseek_v2_llm_only | text_accuracy | text×1 (raw) | text×1 | covered (dataset) | not_applicable | covered (synthetic_workload) | dataset:gsm8k, dataset:mmlu_pro, reference:workloads/deepseek-non-pd | - |
| deepseek_v2_llm_only | long_form_generation | text×1 (raw) | text×1 | planned (dataset) | planned | planned | dataset:longwriter | accuracy:missing_evaluator; functional:missing_request_case; performance:missing_request_case |
| deepseek_v2_llm_only | local_pd_generation | text×1 (raw) | text×1 | covered (dataset) | planned | covered (synthetic_workload) | dataset:gsm8k, dataset:mmlu_pro, reference:workloads/deepseek-local-pd | functional:missing_request_case |
| deepseek_v2_llm_only | remote_pd_generation | text×1 (raw) | text×1 | covered (dataset) | planned | covered (synthetic_workload) | dataset:gsm8k, dataset:mmlu_pro, reference:workloads/deepseek-remote-pd | functional:uncertified_path |
| fish_speech_s2_pro | text_to_speech | text×1 (raw) | audio×1 | planned (model_judge) | covered | covered (synthetic_workload) | reference:workloads/fish-speech-s2-pro-tts-performance-v1, reference:workloads/fish-speech-s2-pro-tts-roundtrip-v1 | accuracy:missing_evaluator |
| fish_speech_s2_pro | precomputed_vq_voice_clone | text×2+audio×1 (precomputed_embedding) | audio×1 | planned | planned | planned | - | accuracy:missing_evaluator; functional:missing_request_case; performance:missing_request_case |
| fish_speech_s2_pro | raw_audio_voice_clone | text×2+audio×1 (raw) | audio×1 | not_applicable | not_applicable | not_applicable | - | - |
| hunyuan_image3_e2e | image_understanding | text×1+image×1 (raw) | text×1 | covered (dataset) | planned | covered (dataset) | dataset:mmmu, dataset:realworldqa | functional:missing_request_case |
| hunyuan_image3_e2e | text_to_image | text×1 (raw) | image×1 | planned (model_judge) | planned | covered (synthetic_workload) | dataset:geneval2, reference:vllm-omni/hunyuan-image3-1024-steps8, reference:workloads/hunyuan-image3-t2i-red-square | accuracy:license_review; functional:missing_request_case |
| hunyuan_image3_e2e | multi_image_edit | text×1+image×2 (raw) | image×1 | planned | planned (curated_fixture) | planned (synthetic_workload) | asset:image/animal-fridge-magnets, asset:image/blue-round-logo, reference:workloads/hunyuan-image3-two-image-edit | accuracy:missing_dataset; functional:missing_provenance; performance:missing_provenance |
| lance_pipeline | image_understanding | text×1+image×1 (raw) | text×1 | covered (dataset) | planned | covered (dataset) | dataset:mmmu, dataset:realworldqa | functional:missing_request_case |
| lance_pipeline | video_generation | text×1 (raw) | video×1 | planned (dataset) | planned | planned | dataset:lance_benchmark_prompts | accuracy:missing_evaluator; functional:missing_request_case; performance:missing_request_case |
| lance_pipeline | video_understanding | text×1+video×1 (raw) | text×1 | planned | covered (curated_fixture) | covered (synthetic_workload) | asset:video/synthetic-motion-v1, reference:workloads/lance-video-understanding-load | accuracy:missing_dataset |
| lance_pipeline | image_generation | text×1 (raw) | image×1 | planned (dataset) | planned | covered (synthetic_workload) | dataset:lance_benchmark_prompts, reference:workloads/lance-t2i-768-steps30 | accuracy:missing_evaluator; functional:missing_request_case |
| lance_pipeline | image_editing | text×1+image×1 (raw) | image×1 | planned (dataset) | planned (curated_fixture) | planned (synthetic_workload) | asset:image/golden-retriever-puppy, dataset:gedit_bench, dataset:lance_benchmark_prompts, reference:workloads/lance-image-edit-load | accuracy:missing_evaluator; functional:missing_provenance; performance:missing_provenance |
| lance_pipeline | video_editing | text×1+video×1 (raw) | video×1 | planned | covered (curated_fixture) | covered (synthetic_workload) | asset:video/synthetic-motion-v1, reference:workloads/lance-video-edit-load | accuracy:missing_dataset |
| lance_pipeline | image_to_video | text×1+image×1 (raw) | video×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |
| llama_moe_asr | gpu_asr | audio×1 (raw) | text×1 | covered (dataset) | planned (curated_fixture) | covered (dataset) | asset:audio/speech-question, dataset:fleurs_en_zh, dataset:librispeech_asr | functional:missing_provenance |
| llama_moe_asr | npu_asr | audio×1 (raw) | text×1 | covered (dataset) | planned (curated_fixture) | planned | asset:audio/speech-question, dataset:fleurs_en_zh, dataset:librispeech_asr | functional:missing_provenance; performance:missing_baseline |
| longcat_lion | text_generation | text×1 (raw) | text×1 | planned | covered | covered (synthetic_workload) | reference:workloads/longcat-lion-text-stream | accuracy:missing_dataset |
| longcat_lion | interrupt_rollback | text×1+image×1 (precomputed_embedding) | text×1 | not_applicable | planned | not_applicable | external:OMNI_FLOW_LONGCAT_LION_EMB_ROOT | functional:uncertified_path |
| longcat_lion | precomputed_audio_embedding_protocol | text×1+audio×1 (precomputed_embedding) | text×1 | planned | planned | not_applicable | external:OMNI_FLOW_LONGCAT_LION_EMB_ROOT | accuracy:missing_provenance; functional:uncertified_path |
| longcat_lion | raw_audio_understanding | text×1+audio×1 (raw) | text×1 | covered (dataset) | covered (dataset) | covered (dataset) | dataset:fleurs_en_zh, dataset:librispeech_asr | - |
| longcat_lion | raw_image_understanding | text×1+image×1 (raw) | text×1 | covered (dataset) | covered (dataset) | covered (dataset) | dataset:realworldqa | - |
| longcat_lion | precomputed_video_embedding_protocol | text×1+video×1 (precomputed_embedding) | text×1 | planned | planned | not_applicable | external:OMNI_FLOW_LONGCAT_LION_EMB_ROOT | accuracy:missing_labels; functional:uncertified_path |
| longcat_lion | raw_video_understanding | text×1+video×1 (raw) | text×1 | not_applicable | not_applicable | not_applicable | - | - |
| longcat_next | image_understanding | text×1+image×1 (raw) | text×1 | planned | covered | planned | - | accuracy:missing_dataset; performance:missing_request_case |
| longcat_next | image_audio_combination | text×1+image×1+audio×1 (raw) | text×1 | planned | planned (curated_fixture) | planned (synthetic_workload) | asset:audio/speech-question, asset:image/bilingual-library-plaque, reference:workloads/longcat-next-image-audio-load | accuracy:missing_labels; functional:missing_provenance; performance:missing_provenance |
| longcat_next | image_generation | text×1 (raw) | image×1 | planned | covered (model_judge) | covered (synthetic_workload) | reference:workloads/longcat-next-image-generation-load, reference:workloads/longcat-next-image-generation-smoke | accuracy:missing_dataset |
| longcat_next | speech_generation | text×1+audio×1 (raw) | audio×1 | planned | planned (curated_fixture) | planned (synthetic_workload) | asset:audio/speaker-reference, reference:workloads/longcat-next-voice-clone-load | accuracy:missing_evaluator; functional:missing_provenance; performance:missing_provenance |
| longcat_next | text_chat | text×1 (raw) | text×1 | planned | covered | planned | - | accuracy:missing_dataset; performance:missing_request_case |
| longcat_next | audio_understanding | audio×1 (raw) | text×1 | planned | covered | planned | - | accuracy:missing_labels; performance:missing_request_case |
| longcat_next | text_audio_dialog | text×1+audio×1 (raw) | text×1 | covered (dataset) | planned | planned (dataset) | dataset:voicebench | functional:missing_request_case; performance:missing_baseline |
| longcat_next | text_to_speech | text×1 (raw) | audio×1 | planned | planned | planned | - | accuracy:missing_evaluator; functional:missing_request_case; performance:missing_request_case |
| minicpmo_4_5 | image_understanding | text×1+image×1 (raw) | text×1 | covered (dataset) | planned | planned | dataset:mmmu | functional:missing_request_case; performance:missing_request_case |
| minicpmo_4_5 | image_understanding_fixture | text×1+image×1 (raw) | text×1 | planned (curated_fixture) | not_applicable | not_applicable | asset:image/woman-and-dog-on-beach | accuracy:missing_provenance |
| minicpmo_4_5 | image_audio_reference_response | text×1+image×1+audio×2 (raw) | text×1+audio×1 | planned | planned (curated_fixture) | planned | asset:audio/speaker-reference, asset:audio/speech-question, asset:image/woman-and-dog-on-beach | accuracy:missing_evaluator; functional:missing_provenance; performance:missing_request_case |
| minicpmo_4_5 | image_audio_response | text×1+image×1+audio×1 (raw) | text×1+audio×1 | planned | planned | planned (synthetic_workload) | asset:audio/speech-question, asset:image/woman-and-dog-on-beach, reference:workloads/minicpmo-image-audio-load | accuracy:missing_evaluator; functional:missing_request_case; performance:missing_provenance |
| minicpmo_4_5 | video_input | text×1+video×1 (raw) | text×1+audio×1 | planned | covered (curated_fixture) | covered (synthetic_workload) | asset:video/synthetic-motion-v1, reference:workloads/minicpmo-video-response-load | accuracy:missing_dataset |
| minicpmo_4_5 | text_response | text×1 (raw) | text×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |
| minicpmo_4_5 | text_speech_response | text×1 (raw) | text×1+audio×1 | planned (synthetic_workload) | planned | planned | reference:workloads/minicpmo-audio-ab-fixed16-c8-distinct-v1 | accuracy:missing_evaluator; functional:missing_request_case; performance:missing_request_case |
| minicpmo_4_5 | image_speech_response | text×1+image×1 (raw) | text×1+audio×1 | planned | planned | planned | - | accuracy:missing_evaluator; functional:missing_request_case; performance:missing_request_case |
| minicpmo_4_5 | audio_text_response | text×1+audio×1 (raw) | text×1 | covered (dataset) | planned | planned (dataset) | dataset:voicebench | functional:missing_request_case; performance:missing_baseline |
| minicpmo_4_5 | audio_speech_response | text×1+audio×1 (raw) | text×1+audio×1 | planned | planned | planned | - | accuracy:missing_evaluator; functional:missing_request_case; performance:missing_request_case |
| minicpmo_4_5 | video_text_response | text×1+video×1 (raw) | text×1 | planned (dataset) | planned | planned | dataset:videomme | accuracy:license_review; functional:missing_request_case; performance:missing_request_case |
| openvla | vanilla_bridge_policy | text×1+image×1+state×1[dimension=1..64] (raw) | action×1[horizon=1,dimension=7] | planned | covered (synthetic_workload) | planned (synthetic_workload) | reference:openvla/experiments/robot/bridge/run_bridgev2_eval.py, reference:workloads/openvla-vanilla-fixed-observation, reference:workloads/openvla-vanilla-one-observation | accuracy:missing_dataset; performance:missing_baseline |
| openvla | oft_libero_goal_policy | text×1+image×2+state×1[dimension=8] (raw) | action×1[horizon=8,dimension=7] | planned | covered (synthetic_workload) | planned (synthetic_workload) | reference:openvla/experiments/robot/libero/run_libero_eval.py, reference:workloads/openvla-oft-fixed-observation, reference:workloads/openvla-oft-one-observation | accuracy:missing_dataset; performance:missing_baseline |
| personaplex | realtime_audio_dialogue | text×1+audio×1 (raw) | text×1+audio×1 | planned (curated_fixture) | planned (curated_fixture) | planned (synthetic_workload) | asset:audio/speech-question, reference:workloads/personaplex-audio-ab-fixed16-c8-distinct-v1, reference:workloads/personaplex-realtime-performance-v1 | accuracy:missing_evaluator; functional:missing_provenance; performance:missing_provenance |
| personaplex | full_duplex_benchmark_fixed16 | text×1+audio×1 (raw) | text×1+audio×16 | planned (dataset) | not_applicable | not_applicable | dataset:full_duplex_bench | accuracy:license_review |
| qwen3_asr | speech_recognition | audio×1 (raw) | text×1 | covered (dataset) | covered | covered (dataset) | dataset:fleurs_en_zh, dataset:librispeech_asr | - |
| qwen3_omni | text_to_text | text×1 (raw) | text×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |
| qwen3_omni | text_to_audio | text×1 (raw) | audio×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |
| qwen3_omni | text_to_text_audio | text×1 (raw) | text×1+audio×1 | planned (synthetic_workload) | planned | planned | reference:workloads/qwen3-omni-audio-ab-fixed16-c8-distinct-v1 | accuracy:missing_evaluator; functional:missing_request_case; performance:missing_request_case |
| qwen3_omni | text_image_to_text | text×1+image×1 (raw) | text×1 | covered (dataset) | planned | planned (dataset) | dataset:mmmu | functional:missing_request_case; performance:missing_baseline |
| qwen3_omni | text_image_to_audio | text×1+image×1 (raw) | audio×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |
| qwen3_omni | text_image_to_text_audio | text×1+image×1 (raw) | text×1+audio×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |
| qwen3_omni | text_audio_to_text | text×1+audio×1 (raw) | text×1 | covered (dataset) | planned | planned (dataset) | dataset:voicebench | functional:missing_request_case; performance:missing_baseline |
| qwen3_omni | text_audio_to_audio | text×1+audio×1 (raw) | audio×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |
| qwen3_omni | text_audio_to_text_audio | text×1+audio×1 (raw) | text×1+audio×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |
| qwen3_omni | text_video_to_text | text×1+video×1 (raw) | text×1 | planned (dataset) | planned | planned (dataset) | dataset:videomme | accuracy:license_review; functional:missing_request_case; performance:license_review |
| qwen3_omni | text_video_to_audio | text×1+video×1 (raw) | audio×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |
| qwen3_omni | text_video_to_text_audio | text×1+video×1 (raw) | text×1+audio×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |
| qwen3_omni | text_image_audio_to_text_audio | text×1+image×1+audio×1 (raw) | text×1+audio×2 | planned (curated_fixture) | planned | planned | asset:audio/speech-question, asset:image/woman-and-dog-on-beach | accuracy:missing_evaluator; functional:missing_request_case; performance:missing_request_case |
| qwen3_omni | all_inputs_to_text | text×1+image×1+audio×1+video×1 (raw) | text×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |
| qwen3_omni | all_inputs_to_audio | text×1+image×1+audio×1+video×1 (raw) | audio×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |
| qwen3_omni | all_inputs_to_text_audio | text×1+image×1+audio×1+video×1 (raw) | text×1+audio×1 | planned | planned (curated_fixture) | planned (synthetic_workload) | asset:audio/speech-question, asset:image/woman-and-dog-on-beach, asset:video/synthetic-motion-v1, reference:workloads/qwen3-omni-all-inputs-v1 | accuracy:missing_dataset; functional:missing_provenance; performance:missing_provenance |
| qwen3_omni | all_inputs_streaming_text_audio | text×1+image×1+audio×1+video×1 (raw) | text×1+audio×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_evaluator |
| qwen3_tts | text_to_speech | text×1 (raw) | audio×1 | planned (model_judge) | covered | covered (synthetic_workload) | reference:workloads/qwen3-tts-performance-v1, reference:workloads/qwen3-tts-roundtrip-v1 | accuracy:missing_evaluator |
| qwen3_tts | voice_design | text×2 (raw) | audio×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |
| qwen3_tts | base_voice_clone | text×2+audio×1 (raw) | audio×1 | planned | planned | planned | - | accuracy:missing_evaluator; functional:missing_request_case; performance:missing_request_case |
| qwen3_vl | image_understanding_benchmark | text×1+image×1 (raw) | text×1 | covered (dataset) | planned | planned (synthetic_workload) | asset:image/woman-and-dog-on-beach, dataset:mathvision, dataset:mmmu, dataset:realworldqa, reference:workloads/qwen3-vl-image-prompt-load | functional:missing_request_case; performance:missing_provenance |
| qwen3_vl | multi_image_understanding_benchmark | text×1+image×1..7 (raw) | text×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_dataset |
| qwen3_vl | image_understanding_fixture | text×1+image×1 (raw) | text×1 | planned (curated_fixture) | not_applicable | not_applicable | asset:image/woman-and-dog-on-beach | accuracy:missing_provenance |
| qwen3_vl | video_understanding | text×1+video×1 (raw) | text×1 | planned | covered (curated_fixture) | covered (synthetic_workload) | asset:video/synthetic-motion-v1, reference:workloads/qwen3-vl-video-prompt-load | accuracy:missing_dataset |
| qwen3_vl | text_understanding | text×1 (raw) | text×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |
| smolvla | so100_visual_policy | text×1+image×3+state×1[dimension=6] (raw) | action×1[horizon=50,dimension=6] | planned | covered (synthetic_workload) | planned (synthetic_workload) | reference:lerobot/scripts/ci/parse_eval_metrics.py, reference:workloads/smolvla-fixed-so100-observation, reference:workloads/smolvla-three-camera-one-observation | accuracy:missing_dataset; performance:missing_baseline |
| whisper_asr | speech_recognition | audio×1 (raw) | text×1 | covered (dataset) | planned | planned (synthetic_workload) | asset:audio/speech-question, dataset:fleurs_en_zh, dataset:librispeech_asr, reference:workloads/whisper-asr-performance-v1 | functional:missing_request_case; performance:missing_provenance |
| whisper_asr | speech_translation_to_english | audio×1 (raw) | text×1 | planned | planned | planned | - | accuracy:missing_dataset; functional:missing_request_case; performance:missing_request_case |

## Baseline readiness

| Model | Tier | Covered run | Status | Catalog | Active key |
|---|---|---|---|---|---|
| bagel_pipeline | accuracy | image_understanding_quality/realworldqa_scored_subset | planned | omni_flow/examples/bagel_pipeline/ci/baselines/index.json | - |
| bagel_pipeline | accuracy | image_understanding_quality/mmmu_scored_subset | planned | omni_flow/examples/bagel_pipeline/ci/baselines/index.json | - |
| bagel_pipeline | performance | understanding_perf/realworldqa_load | planned | omni_flow/examples/bagel_pipeline/ci/baselines/index.json | - |
| cosmos3 | accuracy | edge_reasoner_quality/realworldqa | planned | omni_flow/examples/cosmos3/ci/baselines/index.json | - |
| cosmos3 | accuracy | edge_reasoner_quality/mmmu | planned | omni_flow/examples/cosmos3/ci/baselines/index.json | - |
| cosmos3 | accuracy | nano_reasoner_quality/realworldqa | planned | omni_flow/examples/cosmos3/ci/baselines/index.json | - |
| cosmos3 | accuracy | nano_reasoner_quality/mmmu | planned | omni_flow/examples/cosmos3/ci/baselines/index.json | - |
| deepseek_v2_llm_only | accuracy | deterministic_accuracy/gsm8k_rule_accuracy | provisional | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| deepseek_v2_llm_only | accuracy | deterministic_accuracy/mmlu_pro_accuracy | provisional | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| deepseek_v2_llm_only | performance | deterministic_accuracy/non_pd_load | missing | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| deepseek_v2_llm_only | accuracy | local_pd_concurrency/gsm8k_rule_accuracy | provisional | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| deepseek_v2_llm_only | accuracy | local_pd_concurrency/mmlu_pro_accuracy | provisional | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| deepseek_v2_llm_only | performance | local_pd_concurrency/pd_load | provisional | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| deepseek_v2_llm_only | accuracy | remote_pd_p1d1/gsm8k_rule_accuracy | provisional | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| deepseek_v2_llm_only | accuracy | remote_pd_p1d1/mmlu_pro_accuracy | provisional | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| deepseek_v2_llm_only | accuracy | remote_pd_p1d2/gsm8k_rule_accuracy | provisional | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| deepseek_v2_llm_only | accuracy | remote_pd_p1d2/mmlu_pro_accuracy | provisional | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| deepseek_v2_llm_only | accuracy | remote_pd_p2d1/gsm8k_rule_accuracy | missing | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| deepseek_v2_llm_only | accuracy | remote_pd_p2d1/mmlu_pro_accuracy | missing | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| deepseek_v2_llm_only | performance | remote_pd_p1d1/pd_stress | missing | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| deepseek_v2_llm_only | performance | remote_pd_p1d2/pd_stress | missing | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| deepseek_v2_llm_only | performance | remote_pd_p2d1/pd_stress | missing | omni_flow/examples/deepseek_v2_llm_only/ci/baselines/index.json | - |
| fish_speech_s2_pro | performance | tts_perf/synthesis_latency | provisional | omni_flow/examples/fish_speech_s2_pro/ci/baselines/index.json | - |
| hunyuan_image3_e2e | accuracy | multimodal_quality/realworldqa_scored_subset | planned | omni_flow/examples/hunyuan_image3_pipeline/ci/baselines/index.json | - |
| hunyuan_image3_e2e | accuracy | multimodal_quality/mmmu_scored_subset | planned | omni_flow/examples/hunyuan_image3_pipeline/ci/baselines/index.json | - |
| hunyuan_image3_e2e | performance | understanding_perf/realworldqa_load | planned | omni_flow/examples/hunyuan_image3_pipeline/ci/baselines/index.json | - |
| hunyuan_image3_e2e | performance | generation_perf/t2i_vllm_shape_c4 | planned | omni_flow/examples/hunyuan_image3_pipeline/ci/baselines/index.json | - |
| lance_pipeline | accuracy | understanding_quality/realworldqa_scored_subset | planned | omni_flow/examples/lance_pipeline/ci/baselines/index.json | - |
| lance_pipeline | accuracy | understanding_quality/mmmu_scored_subset | planned | omni_flow/examples/lance_pipeline/ci/baselines/index.json | - |
| lance_pipeline | performance | image_understanding_perf/realworldqa_load | planned | omni_flow/examples/lance_pipeline/ci/baselines/index.json | - |
| lance_pipeline | performance | video_input_perf/synthetic_video_load | provisional | omni_flow/examples/lance_pipeline/ci/baselines/index.json | - |
| lance_pipeline | performance | image_generation_perf/t2i_upstream_shape_c4 | planned | omni_flow/examples/lance_pipeline/ci/baselines/index.json | - |
| lance_pipeline | performance | editing_perf/video_edit_load | missing | omni_flow/examples/lance_pipeline/ci/baselines/index.json | - |
| llama_moe_asr | accuracy | gpu_asr_quality/librispeech_test_clean | provisional | omni_flow/examples/llama_moe_asr/ci/baselines/index.json | - |
| llama_moe_asr | accuracy | gpu_asr_quality/fleurs_en_zh | provisional | omni_flow/examples/llama_moe_asr/ci/baselines/index.json | - |
| llama_moe_asr | performance | gpu_asr_perf/concurrent_audio | missing | omni_flow/examples/llama_moe_asr/ci/baselines/index.json | - |
| llama_moe_asr | accuracy | npu_asr_quality/librispeech_test_clean | missing | omni_flow/examples/llama_moe_asr/ci/baselines/index.json | - |
| llama_moe_asr | accuracy | npu_asr_quality/fleurs_en_zh | missing | omni_flow/examples/llama_moe_asr/ci/baselines/index.json | - |
| longcat_lion | performance | stream_perf/text_stream_latency | provisional | omni_flow/examples/longcat_lion/ci/baselines/index.json | - |
| longcat_lion | accuracy | chunk_multimodal_accuracy/librispeech_test_clean | provisional | omni_flow/examples/longcat_lion/ci/baselines/index.json | - |
| longcat_lion | accuracy | chunk_multimodal_accuracy/fleurs_en_zh | provisional | omni_flow/examples/longcat_lion/ci/baselines/index.json | - |
| longcat_lion | performance | chunk_multimodal_perf/librispeech_segmented_stream | missing | omni_flow/examples/longcat_lion/ci/baselines/index.json | - |
| longcat_lion | accuracy | chunk_multimodal_accuracy/realworldqa_scored_subset | provisional | omni_flow/examples/longcat_lion/ci/baselines/index.json | - |
| longcat_lion | performance | chunk_multimodal_perf/realworldqa_segmented_stream | missing | omni_flow/examples/longcat_lion/ci/baselines/index.json | - |
| longcat_next | performance | media_generation_perf/image_generation_load | missing | omni_flow/examples/longcat_next/ci/baselines/index.json | - |
| longcat_next | accuracy | image_quality/voicebench_mmsu | provisional | omni_flow/examples/longcat_next/ci/baselines/index.json | - |
| minicpmo_4_5 | accuracy | multimodal_quality/mmmu_single_image | provisional | omni_flow/examples/minicpmo_4_5/ci/baselines/index.json | - |
| minicpmo_4_5 | performance | multimodal_perf/synthetic_video_load | missing | omni_flow/examples/minicpmo_4_5/ci/baselines/index.json | - |
| minicpmo_4_5 | accuracy | multimodal_quality/voicebench_mmsu | provisional | omni_flow/examples/minicpmo_4_5/ci/baselines/index.json | - |
| qwen3_asr | accuracy | asr_quality/librispeech_test_clean | provisional | omni_flow/examples/qwen3_asr/ci/baselines/index.json | - |
| qwen3_asr | accuracy | asr_quality/fleurs_en_zh | provisional | omni_flow/examples/qwen3_asr/ci/baselines/index.json | - |
| qwen3_asr | performance | asr_perf/concurrent_audio | missing | omni_flow/examples/qwen3_asr/ci/baselines/index.json | - |
| qwen3_omni | accuracy | combined_quality/mmmu_single_image | provisional | omni_flow/examples/qwen3_omni/ci/baselines/index.json | - |
| qwen3_omni | accuracy | combined_quality/voicebench_mmsu | provisional | omni_flow/examples/qwen3_omni/ci/baselines/index.json | - |
| qwen3_tts | performance | tts_perf/synthesis_latency | provisional | omni_flow/examples/qwen3_tts/ci/baselines/index.json | - |
| qwen3_vl | accuracy | realworldqa_quality/scored_subset | missing | omni_flow/examples/qwen3_vl/ci/baselines/index.json | - |
| qwen3_vl | accuracy | realworldqa_quality/mathvision_scored_subset | missing | omni_flow/examples/qwen3_vl/ci/baselines/index.json | - |
| qwen3_vl | accuracy | realworldqa_quality/mmmu_scored_subset | missing | omni_flow/examples/qwen3_vl/ci/baselines/index.json | - |
| qwen3_vl | performance | vlm_perf/video_prompt | provisional | omni_flow/examples/qwen3_vl/ci/baselines/index.json | - |
| whisper_asr | accuracy | asr_quality/librispeech_test_clean | provisional | omni_flow/examples/whisper_asr/ci/baselines/index.json | - |
| whisper_asr | accuracy | asr_quality/fleurs_en_zh | provisional | omni_flow/examples/whisper_asr/ci/baselines/index.json | - |

## Benchmark readiness

| Model | Task | Tier | Run | Code | Detail |
|---|---|---|---|---|---|
| bagel_pipeline | text_to_image | - | - | insufficient_benchmark_sources | bagel_pipeline/text_to_image: covered benchmark sources 0 are below the required 2 |
| bagel_pipeline | image_editing | - | - | insufficient_benchmark_sources | bagel_pipeline/image_editing: covered benchmark sources 0 are below the required 2 |
| cosmos3 | edge_video_reasoning | - | - | insufficient_benchmark_sources | cosmos3/edge_video_reasoning: covered benchmark sources 1 are below the required 2 |
| cosmos3 | nano_video_reasoning | - | - | insufficient_benchmark_sources | cosmos3/nano_video_reasoning: covered benchmark sources 1 are below the required 2 |
| cosmos3 | edge_text_to_video | - | - | insufficient_benchmark_sources | cosmos3/edge_text_to_video: covered benchmark sources 0 are below the required 2 |
| cosmos3 | edge_image_to_video | - | - | insufficient_benchmark_sources | cosmos3/edge_image_to_video: covered benchmark sources 0 are below the required 2 |
| cosmos3 | edge_image_policy | - | - | insufficient_benchmark_sources | cosmos3/edge_image_policy: covered benchmark sources 1 are below the required 2 |
| cosmos3 | edge_video_policy | - | - | insufficient_benchmark_sources | cosmos3/edge_video_policy: covered benchmark sources 1 are below the required 2 |
| cosmos3 | edge_inverse_dynamics | - | - | insufficient_benchmark_sources | cosmos3/edge_inverse_dynamics: covered benchmark sources 1 are below the required 2 |
| cosmos3 | edge_image_forward_dynamics | - | - | insufficient_benchmark_sources | cosmos3/edge_image_forward_dynamics: covered benchmark sources 1 are below the required 2 |
| cosmos3 | edge_video_forward_dynamics | - | - | insufficient_benchmark_sources | cosmos3/edge_video_forward_dynamics: covered benchmark sources 0 are below the required 2 |
| cosmos3 | nano_text_to_video | - | - | insufficient_benchmark_sources | cosmos3/nano_text_to_video: covered benchmark sources 0 are below the required 2 |
| cosmos3 | nano_image_to_video | - | - | insufficient_benchmark_sources | cosmos3/nano_image_to_video: covered benchmark sources 0 are below the required 2 |
| cosmos3 | nano_image_policy | - | - | insufficient_benchmark_sources | cosmos3/nano_image_policy: covered benchmark sources 1 are below the required 2 |
| cosmos3 | nano_video_policy | - | - | insufficient_benchmark_sources | cosmos3/nano_video_policy: covered benchmark sources 1 are below the required 2 |
| cosmos3 | nano_image_forward_dynamics | - | - | insufficient_benchmark_sources | cosmos3/nano_image_forward_dynamics: covered benchmark sources 1 are below the required 2 |
| cosmos3 | nano_video_forward_dynamics | - | - | insufficient_benchmark_sources | cosmos3/nano_video_forward_dynamics: covered benchmark sources 0 are below the required 2 |
| deepseek_v2_llm_only | long_form_generation | - | - | insufficient_benchmark_sources | deepseek_v2_llm_only/long_form_generation: covered benchmark sources 0 are below the required 2 |
| deepseek_v2_llm_only | remote_pd_generation | performance | remote_pd_p1d1/pd_stress | insufficient_performance_concurrency | deepseek_v2_llm_only/remote_pd_generation performance run remote_pd_p1d1/pd_stress: concurrency unverifiable is below the required 4 |
| deepseek_v2_llm_only | remote_pd_generation | performance | remote_pd_p1d2/pd_stress | insufficient_performance_concurrency | deepseek_v2_llm_only/remote_pd_generation performance run remote_pd_p1d2/pd_stress: concurrency unverifiable is below the required 4 |
| deepseek_v2_llm_only | remote_pd_generation | performance | remote_pd_p2d1/pd_stress | insufficient_performance_concurrency | deepseek_v2_llm_only/remote_pd_generation performance run remote_pd_p2d1/pd_stress: concurrency unverifiable is below the required 4 |
| fish_speech_s2_pro | text_to_speech | - | - | insufficient_benchmark_sources | fish_speech_s2_pro/text_to_speech: covered benchmark sources 1 are below the required 2 |
| fish_speech_s2_pro | precomputed_vq_voice_clone | - | - | insufficient_benchmark_sources | fish_speech_s2_pro/precomputed_vq_voice_clone: covered benchmark sources 0 are below the required 2 |
| hunyuan_image3_e2e | text_to_image | - | - | insufficient_benchmark_sources | hunyuan_image3_e2e/text_to_image: covered benchmark sources 1 are below the required 2 |
| hunyuan_image3_e2e | multi_image_edit | - | - | insufficient_benchmark_sources | hunyuan_image3_e2e/multi_image_edit: covered benchmark sources 0 are below the required 2 |
| lance_pipeline | video_generation | - | - | insufficient_benchmark_sources | lance_pipeline/video_generation: covered benchmark sources 0 are below the required 2 |
| lance_pipeline | image_generation | - | - | insufficient_benchmark_sources | lance_pipeline/image_generation: covered benchmark sources 1 are below the required 2 |
| lance_pipeline | image_editing | - | - | insufficient_benchmark_sources | lance_pipeline/image_editing: covered benchmark sources 0 are below the required 2 |
| lance_pipeline | image_to_video | - | - | insufficient_benchmark_sources | lance_pipeline/image_to_video: covered benchmark sources 0 are below the required 2 |
| longcat_lion | text_generation | - | - | insufficient_benchmark_sources | longcat_lion/text_generation: covered benchmark sources 1 are below the required 2 |
| longcat_lion | interrupt_rollback | - | - | insufficient_benchmark_sources | longcat_lion/interrupt_rollback: covered benchmark sources 0 are below the required 2 |
| longcat_lion | precomputed_audio_embedding_protocol | - | - | insufficient_benchmark_sources | longcat_lion/precomputed_audio_embedding_protocol: covered benchmark sources 0 are below the required 2 |
| longcat_lion | raw_image_understanding | - | - | insufficient_benchmark_sources | longcat_lion/raw_image_understanding: covered benchmark sources 1 are below the required 2 |
| longcat_lion | precomputed_video_embedding_protocol | - | - | insufficient_benchmark_sources | longcat_lion/precomputed_video_embedding_protocol: covered benchmark sources 0 are below the required 2 |
| longcat_next | image_understanding | - | - | insufficient_benchmark_sources | longcat_next/image_understanding: covered benchmark sources 0 are below the required 2 |
| longcat_next | image_audio_combination | - | - | insufficient_benchmark_sources | longcat_next/image_audio_combination: covered benchmark sources 0 are below the required 2 |
| longcat_next | speech_generation | - | - | insufficient_benchmark_sources | longcat_next/speech_generation: covered benchmark sources 0 are below the required 2 |
| longcat_next | text_chat | - | - | insufficient_benchmark_sources | longcat_next/text_chat: covered benchmark sources 0 are below the required 2 |
| longcat_next | audio_understanding | - | - | insufficient_benchmark_sources | longcat_next/audio_understanding: covered benchmark sources 0 are below the required 2 |
| longcat_next | text_audio_dialog | - | - | insufficient_benchmark_sources | longcat_next/text_audio_dialog: covered benchmark sources 1 are below the required 2 |
| longcat_next | text_to_speech | - | - | insufficient_benchmark_sources | longcat_next/text_to_speech: covered benchmark sources 0 are below the required 2 |
| minicpmo_4_5 | image_understanding | - | - | insufficient_benchmark_sources | minicpmo_4_5/image_understanding: covered benchmark sources 1 are below the required 2 |
| minicpmo_4_5 | image_understanding_fixture | - | - | insufficient_benchmark_sources | minicpmo_4_5/image_understanding_fixture: covered benchmark sources 0 are below the required 2 |
| minicpmo_4_5 | image_audio_reference_response | - | - | insufficient_benchmark_sources | minicpmo_4_5/image_audio_reference_response: covered benchmark sources 0 are below the required 2 |
| minicpmo_4_5 | image_audio_response | - | - | insufficient_benchmark_sources | minicpmo_4_5/image_audio_response: covered benchmark sources 0 are below the required 2 |
| minicpmo_4_5 | text_response | - | - | insufficient_benchmark_sources | minicpmo_4_5/text_response: covered benchmark sources 0 are below the required 2 |
| minicpmo_4_5 | text_speech_response | - | - | insufficient_benchmark_sources | minicpmo_4_5/text_speech_response: covered benchmark sources 0 are below the required 2 |
| minicpmo_4_5 | image_speech_response | - | - | insufficient_benchmark_sources | minicpmo_4_5/image_speech_response: covered benchmark sources 0 are below the required 2 |
| minicpmo_4_5 | audio_text_response | - | - | insufficient_benchmark_sources | minicpmo_4_5/audio_text_response: covered benchmark sources 1 are below the required 2 |
| minicpmo_4_5 | audio_speech_response | - | - | insufficient_benchmark_sources | minicpmo_4_5/audio_speech_response: covered benchmark sources 0 are below the required 2 |
| minicpmo_4_5 | video_text_response | - | - | insufficient_benchmark_sources | minicpmo_4_5/video_text_response: covered benchmark sources 0 are below the required 2 |
| openvla | vanilla_bridge_policy | - | - | insufficient_benchmark_sources | openvla/vanilla_bridge_policy: covered benchmark sources 1 are below the required 2 |
| openvla | oft_libero_goal_policy | - | - | insufficient_benchmark_sources | openvla/oft_libero_goal_policy: covered benchmark sources 1 are below the required 2 |
| personaplex | realtime_audio_dialogue | - | - | insufficient_benchmark_sources | personaplex/realtime_audio_dialogue: covered benchmark sources 0 are below the required 2 |
| personaplex | full_duplex_benchmark_fixed16 | - | - | insufficient_benchmark_sources | personaplex/full_duplex_benchmark_fixed16: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | text_to_text | - | - | insufficient_benchmark_sources | qwen3_omni/text_to_text: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | text_to_audio | - | - | insufficient_benchmark_sources | qwen3_omni/text_to_audio: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | text_to_text_audio | - | - | insufficient_benchmark_sources | qwen3_omni/text_to_text_audio: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | text_image_to_text | - | - | insufficient_benchmark_sources | qwen3_omni/text_image_to_text: covered benchmark sources 1 are below the required 2 |
| qwen3_omni | text_image_to_audio | - | - | insufficient_benchmark_sources | qwen3_omni/text_image_to_audio: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | text_image_to_text_audio | - | - | insufficient_benchmark_sources | qwen3_omni/text_image_to_text_audio: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | text_audio_to_text | - | - | insufficient_benchmark_sources | qwen3_omni/text_audio_to_text: covered benchmark sources 1 are below the required 2 |
| qwen3_omni | text_audio_to_audio | - | - | insufficient_benchmark_sources | qwen3_omni/text_audio_to_audio: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | text_audio_to_text_audio | - | - | insufficient_benchmark_sources | qwen3_omni/text_audio_to_text_audio: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | text_video_to_text | - | - | insufficient_benchmark_sources | qwen3_omni/text_video_to_text: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | text_video_to_audio | - | - | insufficient_benchmark_sources | qwen3_omni/text_video_to_audio: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | text_video_to_text_audio | - | - | insufficient_benchmark_sources | qwen3_omni/text_video_to_text_audio: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | text_image_audio_to_text_audio | - | - | insufficient_benchmark_sources | qwen3_omni/text_image_audio_to_text_audio: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | all_inputs_to_text | - | - | insufficient_benchmark_sources | qwen3_omni/all_inputs_to_text: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | all_inputs_to_audio | - | - | insufficient_benchmark_sources | qwen3_omni/all_inputs_to_audio: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | all_inputs_to_text_audio | - | - | insufficient_benchmark_sources | qwen3_omni/all_inputs_to_text_audio: covered benchmark sources 0 are below the required 2 |
| qwen3_omni | all_inputs_streaming_text_audio | - | - | insufficient_benchmark_sources | qwen3_omni/all_inputs_streaming_text_audio: covered benchmark sources 0 are below the required 2 |
| qwen3_tts | text_to_speech | - | - | insufficient_benchmark_sources | qwen3_tts/text_to_speech: covered benchmark sources 1 are below the required 2 |
| qwen3_tts | voice_design | - | - | insufficient_benchmark_sources | qwen3_tts/voice_design: covered benchmark sources 0 are below the required 2 |
| qwen3_tts | base_voice_clone | - | - | insufficient_benchmark_sources | qwen3_tts/base_voice_clone: covered benchmark sources 0 are below the required 2 |
| qwen3_vl | multi_image_understanding_benchmark | - | - | insufficient_benchmark_sources | qwen3_vl/multi_image_understanding_benchmark: covered benchmark sources 0 are below the required 2 |
| qwen3_vl | image_understanding_fixture | - | - | insufficient_benchmark_sources | qwen3_vl/image_understanding_fixture: covered benchmark sources 0 are below the required 2 |
| qwen3_vl | text_understanding | - | - | insufficient_benchmark_sources | qwen3_vl/text_understanding: covered benchmark sources 0 are below the required 2 |
| smolvla | so100_visual_policy | - | - | insufficient_benchmark_sources | smolvla/so100_visual_policy: covered benchmark sources 1 are below the required 2 |
| whisper_asr | speech_translation_to_english | - | - | insufficient_benchmark_sources | whisper_asr/speech_translation_to_english: covered benchmark sources 0 are below the required 2 |
