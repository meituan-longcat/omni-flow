#include "provider_abi.h"
#include <onnxruntime_c_api.h>
#include <ten_vad.h>
#include <torch/script.h>
#include <torch/version.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <ATen/Parallel.h>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
void error_text(char* dst, size_t capacity, const char* text) noexcept {
  if (!dst || !capacity) return;
  const size_t n = std::min(capacity - 1, std::strlen(text));
  std::memcpy(dst, text, n); dst[n] = 0;
}
struct LoadError : std::runtime_error { using std::runtime_error::runtime_error; };
struct InitAssertion : std::runtime_error { using std::runtime_error::runtime_error; };
struct Library {
  void* handle = nullptr;
  explicit Library(const std::string& path) {
    handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) { const char* e = dlerror(); throw LoadError(e ? e : "native library load failed"); }
  }
  Library(const Library&) = delete;
  ~Library() { if (handle) dlclose(handle); }
  template<class F> F symbol(const char* name) {
    dlerror(); void* p = dlsym(handle, name); const char* e = dlerror();
    if (e || !p) throw LoadError(e ? e : name);
    return reinterpret_cast<F>(p);
  }
};
std::string file_bytes(const char* path) {
  if (!path || !*path) throw LoadError("missing explicit VAD checkpoint path");
  std::ifstream f(path, std::ios::binary);
  if (!f) throw LoadError("cannot open explicit VAD checkpoint");
  std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (!f.eof() && f.fail()) throw LoadError("VAD checkpoint read failed");
  if (bytes.empty()) throw LoadError("empty VAD checkpoint");
  return bytes;
}
struct Assets {
  std::string ort, ten, onnx, jit;
  Assets(const char* o, const char* t, const char* n, const char* j, int threads)
      : ort(o ? o : ""), ten(t ? t : ""), onnx(file_bytes(n)), jit(file_bytes(j)) {
    if (threads != 1) throw std::invalid_argument("Silero requires the original one Torch CPU thread");
  }
};
void initialize_silero_runtime() {
  // Match the first silero_vad.model import, including its process-global
  // effect. Explicit TEN / successful auto-TEN never change Torch threads.
  static std::once_flag imported;
  std::call_once(imported, [] { at::set_num_threads(1); });
}
struct Detector {
  // All exported operations use this same lock. No thread-local Python state,
  // execution queue or lifecycle registry exists in this ABI component.
  std::mutex mutex;
  virtual ~Detector() = default;
  virtual double probability(const std::vector<int16_t>& pcm) = 0;
  virtual void reset() = 0;
  virtual void close() {}
};
struct Ten final : Detector {
  Library library;
  // Exact published TEN header types; no guessed calling convention or table.
  using Create = decltype(&ten_vad_create);
  using Process = decltype(&ten_vad_process);
  using Destroy = decltype(&ten_vad_destroy);
  Process process; Destroy destroy;
  ten_vad_handle_t handle = nullptr; float probability_value = 0; int flag = 0;
  explicit Ten(const Assets& a) : library(a.ten) {
    const auto create = library.symbol<Create>("ten_vad_create");
    process = library.symbol<Process>("ten_vad_process");
    destroy = library.symbol<Destroy>("ten_vad_destroy");
    create_function = create;
  }
  Create create_function = nullptr;
  bool initialize(float threshold) { return create_function(&handle, 256, threshold) == 0; }
  bool has_handle() const { return handle != nullptr; }
  ~Ten() override = default; // close succeeds before the owner deletes us.
  void close() override {
    if (handle && destroy(&handle) != 0) throw std::runtime_error("TEN destroy did not confirm native handle release");
    handle = nullptr;
  }
  double probability(const std::vector<int16_t>& pcm) override {
    if (pcm.size() != 256) throw std::invalid_argument("TEN requires exactly 256 PCM16 samples");
    // Preserve the installed 1.0.6.9 wrapper: process writes cached out values;
    // its return status is not used as an automatic provider fallback.
    process(handle, pcm.data(), pcm.size(), &probability_value, &flag);
    return probability_value;
  }
  void reset() override {} // Original TenVad has no reset_states method.
};
struct SileroOnnx final : Detector {
  Library library;
  const OrtApi* api = nullptr;
  OrtEnv* env = nullptr; OrtSessionOptions* options = nullptr;
  OrtSession* session = nullptr; OrtMemoryInfo* memory = nullptr;
  std::vector<float> state = std::vector<float>(256, 0), context = std::vector<float>(64, 0);
  std::array<std::string, 2> output_names;
  void check(OrtStatus* status) {
    if (!status) return;
    std::string message = api->GetErrorMessage(status); api->ReleaseStatus(status);
    throw std::runtime_error(message);
  }
  SileroOnnx(const Assets& a) : library(a.ort) {
    initialize_silero_runtime();
    auto base = library.symbol<const OrtApiBase* (*)()>("OrtGetApiBase")();
    api = base->GetApi(ORT_API_VERSION);
    if (!api) throw LoadError("deployed ONNX Runtime does not support the compiled official API header");
    try {
      check(api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "omni-realtime", &env));
      check(api->CreateSessionOptions(&options));
      check(api->SetIntraOpNumThreads(options, 1)); check(api->SetInterOpNumThreads(options, 1));
      // No accelerator provider is appended: native ORT uses its CPU provider,
      // matching load_silero_vad(... force_onnx_cpu=True).
      check(api->CreateSessionFromArray(env, a.onnx.data(), a.onnx.size(), options, &session));
      check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory));
      size_t count = 0; check(api->SessionGetOutputCount(session, &count));
      if (count != 2) throw std::invalid_argument("Silero ONNX must expose probability and recurrent state");
      OrtAllocator* allocator = nullptr; check(api->GetAllocatorWithDefaultOptions(&allocator));
      for (size_t i = 0; i < 2; ++i) {
        char* name = nullptr; check(api->SessionGetOutputName(session, i, allocator, &name));
        output_names[i] = name; allocator->Free(allocator, name);
      }
    } catch (...) { release(); throw; }
  }
  void release() noexcept {
    if (memory) api->ReleaseMemoryInfo(memory);
    if (session) api->ReleaseSession(session);
    if (options) api->ReleaseSessionOptions(options);
    if (env) api->ReleaseEnv(env);
    memory = nullptr; session = nullptr; options = nullptr; env = nullptr;
  }
  ~SileroOnnx() override { release(); }
  size_t float_count(OrtValue* value) {
    OrtTensorTypeAndShapeInfo* shape = nullptr;
    check(api->GetTensorTypeAndShape(value, &shape));
    try {
      ONNXTensorElementDataType dtype;
      check(api->GetTensorElementType(shape, &dtype));
      if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("Silero returned a non-float tensor");
      size_t count = 0; check(api->GetTensorShapeElementCount(shape, &count));
      api->ReleaseTensorTypeAndShapeInfo(shape); return count;
    } catch (...) { api->ReleaseTensorTypeAndShapeInfo(shape); throw; }
  }
  double probability(const std::vector<int16_t>& pcm) override {
    if (pcm.size() != 512) throw std::invalid_argument("Silero requires exactly 512 PCM16 samples");
    std::vector<float> input(576);
    std::copy(context.begin(), context.end(), input.begin());
    for (size_t i = 0; i < 512; ++i) input[i + 64] = static_cast<float>(pcm[i]) / 32768.0f;
    int64_t sr = 16000; const int64_t input_shape[] = {1, 576}, state_shape[] = {2, 1, 128};
    OrtValue* inputs[3] = {}; OrtValue* outputs[2] = {};
    try {
      check(api->CreateTensorWithDataAsOrtValue(memory, input.data(), input.size() * sizeof(float), input_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inputs[0]));
      check(api->CreateTensorWithDataAsOrtValue(memory, state.data(), state.size() * sizeof(float), state_shape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inputs[1]));
      check(api->CreateTensorWithDataAsOrtValue(memory, &sr, sizeof(sr), nullptr, 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &inputs[2]));
      const char* names[] = {"input", "state", "sr"};
      const OrtValue* values[] = {inputs[0], inputs[1], inputs[2]};
      const char* out[] = {output_names[0].c_str(), output_names[1].c_str()};
      check(api->Run(session, nullptr, names, values, 3, out, 2, outputs));
      if (float_count(outputs[1]) != 256) throw std::runtime_error("Silero returned incompatible recurrent state");
      float* next_state = nullptr; check(api->GetTensorMutableData(outputs[1], reinterpret_cast<void**>(&next_state)));
      state.assign(next_state, next_state + 256);
      context.assign(input.end() - 64, input.end());
      // Match the original state/context update before scalar extraction;
      // validate the ABI buffer before dereferencing element zero.
      if (float_count(outputs[0]) == 0) throw std::runtime_error("Silero returned an empty probability tensor");
      float* probability = nullptr; check(api->GetTensorMutableData(outputs[0], reinterpret_cast<void**>(&probability)));
      double result = probability[0];
      for (auto* value : inputs) api->ReleaseValue(value);
      for (auto* value : outputs) api->ReleaseValue(value);
      return result;
    } catch (...) {
      for (auto* value : inputs) if (value) api->ReleaseValue(value);
      for (auto* value : outputs) if (value) api->ReleaseValue(value);
      throw;
    }
  }
  void reset() override { std::fill(state.begin(), state.end(), 0); std::fill(context.begin(), context.end(), 0); }
};
struct SileroJit final : Detector {
  torch::jit::Module module;
  explicit SileroJit(const Assets& a) : module([&] {
    initialize_silero_runtime();
    std::istringstream source(a.jit); return torch::jit::load(source, torch::kCPU);
  }()) { module.eval(); }
  double probability(const std::vector<int16_t>& pcm) override {
    if (pcm.size() != 512) throw std::invalid_argument("Silero requires exactly 512 PCM16 samples");
    std::vector<float> samples(512);
    for (size_t i = 0; i < 512; ++i) samples[i] = static_cast<float>(pcm[i]) / 32768.0f;
    auto input = torch::from_blob(samples.data(), {512}, torch::TensorOptions().dtype(torch::kFloat32));
    auto output = module.forward({input, int64_t(16000)}).toTensor().detach().to(torch::kFloat32).reshape({-1});
    return output[0].item<float>();
  }
  void reset() override { module.get_method("reset_states")({}); }
};
}
#define OMNI_RT_STRINGIFY_INNER(x) #x
#define OMNI_RT_STRINGIFY(x) OMNI_RT_STRINGIFY_INNER(x)
extern "C" uint32_t omni_rt_abi_version() { return 2; }
extern "C" const char* omni_rt_build_description() {
  return "VAD_ABI=2;LibTorch=" TORCH_VERSION ";ORT_API=" OMNI_RT_STRINGIFY(ORT_API_VERSION)
      ";CXX11_ABI=" OMNI_RT_STRINGIFY(_GLIBCXX_USE_CXX11_ABI);
}
extern "C" void* omni_rt_assets_create(const char* ort, const char* ten, const char* onnx, const char* jit, int threads, char* error, size_t capacity) {
  try { return new Assets(ort, ten, onnx, jit, threads); }
  catch (const std::exception& e) { error_text(error, capacity, e.what()); return nullptr; }
}
extern "C" void omni_rt_assets_destroy(void* assets) { delete static_cast<Assets*>(assets); }
extern "C" void* omni_rt_detector_create(void* assets, uint32_t backend, float threshold, uint32_t* kind, char* error, size_t capacity) {
  try {
    auto& a = *static_cast<Assets*>(assets);
    switch (backend) {
      case 1: return new SileroOnnx(a);
      case 2: return new SileroJit(a);
      case 3: {
        auto detector = std::make_unique<Ten>(a);
        if (!detector->initialize(threshold)) {
          if (detector->has_handle()) {
            try { detector->close(); }
            catch (const std::exception& e) {
              *kind = 5; error_text(error, capacity, e.what());
              return detector.release(); // original Rust instance retains it.
            }
          }
          throw InitAssertion("TEN VAD create handler failure");
        }
        return detector.release();
      }
      default: throw std::invalid_argument("unsupported native detector backend");
    }
  } catch (const LoadError& e) { *kind = 1; error_text(error, capacity, e.what()); }
    catch (const InitAssertion& e) { *kind = 4; error_text(error, capacity, e.what()); }
    catch (const std::invalid_argument& e) { *kind = 3; error_text(error, capacity, e.what()); }
    catch (const std::exception& e) { *kind = 2; error_text(error, capacity, e.what()); }
  return nullptr;
}
extern "C" int omni_rt_probability(void* detector, const uint8_t* bytes, size_t length, double* value, char* error, size_t capacity) {
  try {
    if (length % 2) throw std::invalid_argument("PCM16 bytes must be aligned");
    std::vector<int16_t> pcm(length / 2);
    for (size_t i = 0; i < pcm.size(); ++i) pcm[i] = static_cast<int16_t>(uint16_t(bytes[2*i]) | (uint16_t(bytes[2*i+1]) << 8));
    auto& d = *static_cast<Detector*>(detector); std::lock_guard<std::mutex> lock(d.mutex);
    *value = d.probability(pcm); return 0;
  } catch (const std::exception& e) { error_text(error, capacity, e.what()); return -1; }
}
extern "C" int omni_rt_reset(void* detector, char* error, size_t capacity) {
  try { auto& d = *static_cast<Detector*>(detector); std::lock_guard<std::mutex> lock(d.mutex); d.reset(); return 0; }
  catch (const std::exception& e) { error_text(error, capacity, e.what()); return -1; }
}
extern "C" int omni_rt_detector_destroy(void* detector, char* error, size_t capacity) {
  try { auto* d = static_cast<Detector*>(detector); d->close(); delete d; return 0; }
  catch (const std::exception& e) { error_text(error, capacity, e.what()); return -1; }
}
