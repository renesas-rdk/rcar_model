// ********************************************************************************************************************
// Copyright [2026] Renesas Electronics Corporation and/or its licensors. All Rights Reserved.
//
// The contents of this file (the "contents") are proprietary and confidential to Renesas Electronics Corporation
// and/or its licensors ("Renesas") and subject to statutory and contractual protections.
//
// Unless otherwise expressly agreed in writing between Renesas and you: 1) you may not use, copy, modify, distribute,
// display, or perform the contents; 2) you may not use any name or mark of Renesas for advertising or publicity
// purposes or in connection with your use of the contents; 3) RENESAS MAKES NO WARRANTY OR REPRESENTATIONS ABOUT THE
// SUITABILITY OF THE CONTENTS FOR ANY PURPOSE; THE CONTENTS ARE PROVIDED "AS IS" WITHOUT ANY EXPRESS OR IMPLIED
// WARRANTY, INCLUDING THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND
// NON-INFRINGEMENT; AND 4) RENESAS SHALL NOT BE LIABLE FOR ANY DIRECT, INDIRECT, SPECIAL, OR CONSEQUENTIAL DAMAGES,
// INCLUDING DAMAGES RESULTING FROM LOSS OF USE, DATA, OR PROJECTS, WHETHER IN AN ACTION OF CONTRACT OR TORT, ARISING
// OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE CONTENTS. Third-party contents included in this file may
// be subject to different terms.
// ********************************************************************************************************************
#include "rcar_model/tvm_model.hpp"

#include <cstring>
#include <sstream>
#include <stdexcept>

#include <tvm/runtime/module.h>
#include <tvm/runtime/ndarray.h>
#include <tvm/runtime/packed_func.h>

namespace rcar_model
{

namespace
{
void require_float32(const DLTensor * t, const char * what)
{
  if (t->dtype.code != kDLFloat || t->dtype.bits != 32 || t->dtype.lanes != 1) {
    throw std::runtime_error(std::string(what) + " is not a scalar float32 tensor");
  }
}

std::size_t numel(const DLTensor * t)
{
  std::size_t n = 1;
  for (int i = 0; i < t->ndim; ++i) {
    n *= static_cast<std::size_t>(t->shape[i]);
  }
  return n;
}
}  // namespace

class TvmModel::Impl
{
public:
  explicit Impl(const std::string & so_path) : so_path_(so_path)
  {
    lib_ = tvm::runtime::Module::LoadFromFile(so_path_);
    tvm::runtime::PackedFunc default_fn = lib_.GetFunction("default");
    if (default_fn == nullptr) {
      throw std::runtime_error("no GraphExecutorFactory 'default' function in " + so_path_);
    }
    mod_ = default_fn(dev_);

    get_input_ = mod_.GetFunction("get_input");
    get_output_ = mod_.GetFunction("get_output");
    get_num_inputs_ = mod_.GetFunction("get_num_inputs");
    get_num_outputs_ = mod_.GetFunction("get_num_outputs");
    get_input_index_ = mod_.GetFunction("get_input_index");
    run_ = mod_.GetFunction("run");

    if (get_input_ == nullptr || get_output_ == nullptr || run_ == nullptr) {
      throw std::runtime_error("graph executor missing get_input/get_output/run in " + so_path_);
    }
  }

  int num_inputs() const
  {
    if (get_num_inputs_ == nullptr) return -1;
    return static_cast<int>(static_cast<int64_t>(get_num_inputs_()));
  }

  int num_outputs() const
  {
    if (get_num_outputs_ == nullptr) return -1;
    return static_cast<int>(static_cast<int64_t>(get_num_outputs_()));
  }

  int input_index(const std::string & name) const
  {
    if (get_input_index_ == nullptr) return -1;
    return static_cast<int>(static_cast<int64_t>(get_input_index_(name)));
  }

  std::vector<int64_t> input_shape(int idx) const
  {
    tvm::runtime::NDArray nd = get_input_(idx);
    const DLTensor * t = nd.operator->();
    return std::vector<int64_t>(t->shape, t->shape + t->ndim);
  }

  std::vector<int64_t> output_shape(int idx) const
  {
    tvm::runtime::NDArray nd = get_output_(idx);
    const DLTensor * t = nd.operator->();
    return std::vector<int64_t>(t->shape, t->shape + t->ndim);
  }

  std::size_t input_numel(int idx) const
  {
    tvm::runtime::NDArray nd = get_input_(idx);
    return numel(nd.operator->());
  }

  std::size_t output_numel(int idx) const
  {
    tvm::runtime::NDArray nd = get_output_(idx);
    return numel(nd.operator->());
  }

  void set_input_float(int idx, const float * src, std::size_t count)
  {
    // get_input returns the executor's internal input NDArray (not a copy);
    // writing into its data buffer populates the tensor consumed by run().
    tvm::runtime::NDArray nd = get_input_(idx);
    DLTensor * t = const_cast<DLTensor *>(nd.operator->());
    require_float32(t, "input slot");
    const std::size_t n = numel(t);
    if (n != count) {
      std::ostringstream os;
      os << "input slot " << idx << " expects " << n << " float elements but got " << count;
      throw std::runtime_error(os.str());
    }
    std::memcpy(t->data, src, count * sizeof(float));
  }

  void get_output_float(int idx, float * dst, std::size_t count) const
  {
    tvm::runtime::NDArray nd = get_output_(idx);
    const DLTensor * t = nd.operator->();
    require_float32(t, "output slot");
    const std::size_t n = numel(t);
    if (n != count) {
      std::ostringstream os;
      os << "output slot " << idx << " has " << n << " float elements but caller wants " << count;
      throw std::runtime_error(os.str());
    }
    std::memcpy(dst, t->data, count * sizeof(float));
  }

  void run() { run_(); }

  const std::string & path() const { return so_path_; }

private:
  std::string so_path_;
  DLDevice dev_{kDLCPU, 0};
  tvm::runtime::Module lib_;
  tvm::runtime::Module mod_;
  tvm::runtime::PackedFunc get_input_;
  tvm::runtime::PackedFunc get_output_;
  tvm::runtime::PackedFunc get_num_inputs_;
  tvm::runtime::PackedFunc get_num_outputs_;
  tvm::runtime::PackedFunc get_input_index_;
  tvm::runtime::PackedFunc run_;
};

TvmModel::TvmModel(const std::string & so_path) : impl_(std::make_unique<Impl>(so_path)) {}
TvmModel::~TvmModel() = default;
TvmModel::TvmModel(TvmModel &&) noexcept = default;
TvmModel & TvmModel::operator=(TvmModel &&) noexcept = default;

int TvmModel::num_inputs() const { return impl_->num_inputs(); }
int TvmModel::num_outputs() const { return impl_->num_outputs(); }
int TvmModel::input_index(const std::string & name) const { return impl_->input_index(name); }

std::vector<int64_t> TvmModel::input_shape(int idx) const { return impl_->input_shape(idx); }
std::vector<int64_t> TvmModel::output_shape(int idx) const { return impl_->output_shape(idx); }
std::size_t TvmModel::input_numel(int idx) const { return impl_->input_numel(idx); }
std::size_t TvmModel::output_numel(int idx) const { return impl_->output_numel(idx); }

void TvmModel::set_input_float(int idx, const float * src, std::size_t count)
{
  impl_->set_input_float(idx, src, count);
}

void TvmModel::get_output_float(int idx, float * dst, std::size_t count) const
{
  impl_->get_output_float(idx, dst, count);
}

void TvmModel::run() { impl_->run(); }

const std::string & TvmModel::path() const { return impl_->path(); }

}  // namespace rcar_model
