// Check https://github.com/intel/torch-xpu-ops/tree/main/src/ATen/native/xpu/sycl for more XPU Kernels of activations

#include <ATen/Dispatch.h>
#include <ATen/NumericUtils.h>
#include <ATen/native/Activation.h>
#include <ATen/native/TensorIterator.h>
#include <comm/xpu_aten.h>

#include <ATen/native/xpu/sycl/Loops.h>
#include <comm/XPUMathCompat.h>


namespace at::native::xpu {


template <typename scalar_t>
struct GoLUForwardFunctor {
  using opmath_t = at::opmath_type<scalar_t>;
  scalar_t operator()(scalar_t x) const {
    opmath_t xop = static_cast<opmath_t>(x);
    return xop * alpha_ * std::exp(-beta_ * std::exp(-gamma_ * xop));
  }
  GoLUForwardFunctor(opmath_t alpha, opmath_t beta, opmath_t gamma)
      : alpha_(alpha), beta_(beta), gamma_(gamma) {}
 private:
  opmath_t alpha_;
  opmath_t beta_;
  opmath_t gamma_;
};


template <typename scalar_t>
struct GoLUBackwardFunctor {
  using opmath_t = at::opmath_type<scalar_t>;
  scalar_t operator()(scalar_t dy, scalar_t x) const {
    const opmath_t dyop = static_cast<opmath_t>(dy);
    const opmath_t xop = static_cast<opmath_t>(x);
    const opmath_t inner = std::exp(-gamma_ * xop);
    return dyop * alpha_ * std::exp(-beta_ * inner) * (opmath_t(1.) + beta_ * gamma_ * xop * inner);
  }
  GoLUBackwardFunctor(opmath_t alpha, opmath_t beta, opmath_t gamma)
      : alpha_(alpha), beta_(beta), gamma_(gamma) {}
 private:
  opmath_t alpha_;
  opmath_t beta_;
  opmath_t gamma_;
};


// GoLU Forward XPU Kernel Implementation
void GoLUForwardXPUKernelImpl(
    TensorIteratorBase& iter,
    const Scalar& alpha_,
    const Scalar& beta_,
    const Scalar& gamma_) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      iter.dtype(),
      "golu_forward_xpu",
      [&]() {
        using opmath_t = at::opmath_type<scalar_t>;
        auto alpha = alpha_.to<opmath_t>();
        auto beta = beta_.to<opmath_t>();
        auto gamma = gamma_.to<opmath_t>();
        GoLUForwardFunctor<scalar_t> f(alpha, beta, gamma);
        gpu_kernel(iter, f);
      });
}


// GoLU Backward XPU Kernel Implementation
void GoLUBackwardXPUKernelImpl(
    TensorIteratorBase& iter,
    const Scalar& alpha_,
    const Scalar& beta_,
    const Scalar& gamma_) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      iter.dtype(),
      "golu_backward_xpu",
      [&]() {
        using opmath_t = at::opmath_type<scalar_t>;
        auto alpha = alpha_.to<opmath_t>();
        auto beta = beta_.to<opmath_t>();
        auto gamma = gamma_.to<opmath_t>();
        GoLUBackwardFunctor<scalar_t> f(alpha, beta, gamma);
        gpu_kernel(iter, f);
      });
}


} // namespace at::native::xpu
