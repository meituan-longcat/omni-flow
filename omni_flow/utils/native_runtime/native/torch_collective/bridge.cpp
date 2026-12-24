#include "abi.h"
#include <ATen/ATen.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#if __has_include(<torch/csrc/distributed/c10d/py/PyProcessGroup.hpp>)
#include <torch/csrc/distributed/c10d/py/PyProcessGroup.hpp>
#else
#include <torch/csrc/distributed/c10d/PyProcessGroup.hpp>
#endif
#include <torch/csrc/utils/pybind.h>
#include <torch/headeronly/version.h>
#include <unistd.h>
#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <typeinfo>

namespace {
// Official headers expose these as protected members. This reads the actual
// hook containers without a layout cast, invoking hooks, or fabricating a PG.
struct HookInspector : c10d::ProcessGroup {
  template <typename T = HookInspector>
  static bool has(const c10d::ProcessGroup& group) {
    if constexpr (requires { &T::preHooks_; &T::postHooks_; }) {
      const auto pre = &T::preHooks_;
      const auto post = &T::postHooks_;
      return !(group.*pre).empty() || !(group.*post).empty();
    } else if constexpr (requires(const T& g) { g.hasHooks(); }) {
      return group.hasHooks();
    } else {
      return false;
    }
  }
};
struct Operation;
struct Group {
  c10::intrusive_ptr<c10d::ProcessGroup> group;
  c10::intrusive_ptr<c10d::Backend> backend;
  pid_t pid;
  int64_t rank, size;
  std::mutex lock;
  bool unknown = false;
  std::vector<std::shared_ptr<Operation>> quarantine;
  void check() {
    if (pid != getpid()) throw std::runtime_error("collective group inherited across fork");
    if (unknown) throw std::runtime_error("collective group has unconfirmed work");
    if (group->getRank() != rank || group->getSize() != size ||
        group->getBackend(c10::DeviceType::CPU).get() != backend.get())
      throw std::runtime_error("original collective group identity changed");
    if (HookInspector::has(*group) || backend->hasHooks())
      throw std::runtime_error("native collective cannot bypass process-group hooks");
  }
};
struct Operation : std::enable_shared_from_this<Operation> {
  std::shared_ptr<Group> group;
  c10::intrusive_ptr<c10d::Work> work;
  std::vector<at::Tensor> input;
  at::Tensor contiguous_output;
  std::vector<std::vector<at::Tensor>> output;
  void* context;
  OmniTorchDone done;
  uint32_t kind;
  void complete(uint32_t status, const uint8_t* bytes, size_t length) noexcept {
    auto notify = done; done = nullptr;
    if (notify) notify(context, status, bytes, length);
  }
  void unknown(const std::string& message) noexcept {
    // Preserve the original native work after a failed/unsupported completion.
    // The deliberate same-group cycle prevents destructor/destroy from becoming
    // an invented drain. The original framework owner remains quarantined.
    try {
      std::lock_guard<std::mutex> guard(group->lock);
      group->unknown = true;
      group->quarantine.push_back(shared_from_this());
    } catch (...) { std::terminate(); }
    complete(2, reinterpret_cast<const uint8_t*>(message.data()), message.size());
  }
};
void copy_error(char* target, size_t capacity, const char* error) noexcept {
  if (capacity) { const auto count=std::min(capacity-1, std::strlen(error));
    std::memcpy(target, error, count); target[count]=0; }
}
void* bind_group(void* object, int64_t rank, int64_t size, char* error, size_t capacity) noexcept {
  try {
    if (!object || !PyGILState_Check()) throw std::runtime_error("collective startup binding requires GIL");
    const uint16_t endian=1;
    if (*reinterpret_cast<const uint8_t*>(&endian)!=1) throw std::runtime_error("collective ABI currently requires little-endian host");
    auto torch=py::module_::import("torch");
    const auto version=py::str(torch.attr("__version__")).cast<std::string>();
    if (version.substr(0, version.find('+')) != TORCH_VERSION)
      throw std::runtime_error("collective bridge headers differ from loaded torch version");
#ifdef _GLIBCXX_USE_CXX11_ABI
    if (py::cast<bool>(torch.attr("_C").attr("_GLIBCXX_USE_CXX11_ABI")) != bool(_GLIBCXX_USE_CXX11_ABI))
      throw std::runtime_error("collective bridge C++ ABI differs from loaded torch");
#else
    throw std::runtime_error("collective bridge requires the selected libstdc++ ABI");
#endif
    if (!py::detail::get_type_info(typeid(c10d::ProcessGroup), false))
      throw std::runtime_error(
          "collective bridge cannot find libtorch's ProcessGroup registration; "
          "build with the pybind11 headers matching the loaded torch binary (bridge registry: "
          PYBIND11_INTERNALS_ID ")");
    auto pg=py::reinterpret_borrow<py::object>(static_cast<PyObject*>(object))
      .cast<c10::intrusive_ptr<c10d::ProcessGroup>>();
    if (!pg || typeid(*pg) != typeid(c10d::ProcessGroup))
      throw std::runtime_error("only original native ProcessGroup is supported; Python/derived group rejected");
    auto backend=pg->getBackend(c10::DeviceType::CPU);
    // Gloo's C++ registered type is obtained from libtorch's own pybind table;
    // no unavailable gloo headers, backend-name-only check or RTTI layout guess.
    auto cls=py::module_::import("torch._C._distributed_c10d").attr("ProcessGroupGloo");
    if (!PyType_Check(cls.ptr())) throw std::runtime_error("registered Gloo class is not a native type");
    auto expected=py::detail::get_type_info(reinterpret_cast<PyTypeObject*>(cls.ptr()));
    if (!expected || !expected->cpptype || typeid(*backend) != *expected->cpptype ||
        std::string(expected->type->tp_name) != "torch._C._distributed_c10d.ProcessGroupGloo" ||
        backend->getBackendName() != "gloo")
      throw std::runtime_error("original CPU backend is not the registered native Gloo implementation");
    auto group=std::make_shared<Group>();
    group->group=std::move(pg); group->backend=std::move(backend);
    group->pid=getpid(); group->rank=rank; group->size=size; group->quarantine.reserve(1);
    if (size <= 0 || rank < 0 || rank >= size) throw std::runtime_error("invalid original group rank/size");
    group->check();
    return new std::shared_ptr<Group>(std::move(group));
  } catch (const std::exception& exception) { copy_error(error, capacity, exception.what()); }
    catch (...) { copy_error(error, capacity, "unknown collective startup failure"); }
  return nullptr;
}
void release_group(void* context) noexcept {
  auto value=static_cast<std::shared_ptr<Group>*>(context);
  if ((*value)->pid != getpid()) return; // inherited objects must never destruct native PG
  delete value;
}
void submit(void* context, uint32_t kind, const uint8_t* data, size_t length,
            void* callback_context, OmniTorchDone done) noexcept {
  auto group=*static_cast<std::shared_ptr<Group>*>(context);
  std::shared_ptr<Operation> operation;
  try {
    // Fork check must precede touching inherited mutexes.
    if (group->pid != getpid()) throw std::runtime_error("collective group inherited across fork");
    operation=std::make_shared<Operation>();
    operation->group=group; operation->context=callback_context; operation->done=done; operation->kind=kind;
    {
      std::lock_guard<std::mutex> guard(group->lock); group->check();
      if (length > OMNI_TORCH_MAX_FRAME_BYTES) throw std::runtime_error("native collective input exceeds frame bound");
      if (kind == OMNI_TORCH_GATHER_U8 &&
          length > OMNI_TORCH_MAX_FRAME_BYTES / static_cast<size_t>(group->size))
        throw std::runtime_error("native collective output exceeds frame bound");
      if (length && !data) throw std::runtime_error("native collective input pointer is null");
      if (kind != OMNI_TORCH_GATHER_U8 && kind != OMNI_TORCH_MAX_I64)
        throw std::runtime_error("unsupported native collective kind");
      if (kind == OMNI_TORCH_MAX_I64 && length % sizeof(int64_t))
        throw std::runtime_error("unaligned native max input bytes");
      const auto dtype=kind == OMNI_TORCH_GATHER_U8 ? at::kByte : at::kLong;
      const auto count=kind == OMNI_TORCH_GATHER_U8 ? length : length/sizeof(int64_t);
      auto tensor=at::empty({static_cast<int64_t>(count)}, at::TensorOptions().device(at::kCPU).dtype(dtype));
      if (length) std::memcpy(tensor.data_ptr(), data, length);
      operation->input.push_back(std::move(tensor));
      if (kind == OMNI_TORCH_GATHER_U8) {
        operation->contiguous_output = at::empty(
            {group->size, static_cast<int64_t>(count)},
            at::TensorOptions().device(at::kCPU).dtype(dtype));
        std::vector<at::Tensor> rows;
        rows.reserve(static_cast<size_t>(group->size));
        for (int64_t i=0;i<group->size;++i)
          rows.push_back(operation->contiguous_output.select(0, i));
        operation->output.push_back(std::move(rows));
        operation->work=group->backend->allgather(operation->output, operation->input);
      } else {
        c10d::AllreduceOptions options; options.reduceOp=c10d::ReduceOp::MAX;
        operation->work=group->backend->allreduce(operation->input, options);
      }
    }
    if (!operation->work || dynamic_cast<c10d::PyProcessGroup::PyWork*>(operation->work.get()) ||
        dynamic_cast<c10d::PyProcessGroup::PyWorkHolder*>(operation->work.get()))
      throw std::runtime_error("native collective returned unsupported/Python Work");
    auto future=operation->work->getFuture();
    if (!future) throw std::runtime_error("native collective lacks completion Future");
    future->addCallback([operation](c10::ivalue::Future& result) noexcept {
      try {
        if (result.hasError()) std::rethrow_exception(result.exception_ptr());
        operation->work.reset(); // callback follows the actual Gloo Future completion
        if (operation->kind == OMNI_TORCH_GATHER_U8) {
          const auto length = operation->contiguous_output.nbytes();
          const auto* begin = static_cast<const uint8_t*>(operation->contiguous_output.data_ptr());
          operation->complete(0, begin, length);
        } else {
          auto& tensor = operation->input[0];
          const auto length = tensor.nbytes();
          const auto* begin = static_cast<const uint8_t*>(tensor.data_ptr());
          operation->complete(0, begin, length);
        }
      } catch (const std::exception& error) { operation->unknown(error.what()); }
        catch (...) { operation->unknown("unknown native collective completion failure"); }
    }, false);
  } catch (const std::exception& error) {
    if (operation) operation->unknown(error.what());
    else done(callback_context, 2, reinterpret_cast<const uint8_t*>(error.what()), std::strlen(error.what()));
  } catch (...) {
    const char* message="unknown native collective submission failure";
    if (operation) operation->unknown(message);
    else done(callback_context, 2, reinterpret_cast<const uint8_t*>(message), std::strlen(message));
  }
}
const OmniTorchCollectiveV1 api={OMNI_TORCH_COLLECTIVE_ABI,sizeof(OmniTorchCollectiveV1),
  TORCH_ABI_VERSION,OMNI_TORCH_MAX_FRAME_BYTES,bind_group,release_group,submit};
} // namespace
extern "C" const OmniTorchCollectiveV1* omni_torch_collective_v1(void) { return &api; }
