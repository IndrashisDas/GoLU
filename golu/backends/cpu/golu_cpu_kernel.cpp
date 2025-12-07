// Check https://github.com/pytorch/pytorch/tree/main/aten/src/ATen/native/cpu/Activation.cpp for more CPU Kernels of activations

#define TORCH_ASSERT_NO_OPERATORS
#define _USE_MATH_DEFINES

#include <cmath>
#include <functional>

#include <ATen/native/Activation.h>
#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>
#include <ATen/OpMathType.h>
#include <ATen/core/TensorBase.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/cpu/Loops.h>
#include <ATen/cpu/vec/functional.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/Parallel.h>

#include <c10/core/Scalar.h>

using namespace at;
using namespace at::native;
using namespace at::vec;


extern "C" {


// GoLU Forward CPU Kernel Implementation
void GoLUForwardCPUKernelImpl(TensorIteratorBase& iter, double alpha, double beta, double gamma) {
  if (at::isReducedFloatingType(iter.dtype())) {
    AT_DISPATCH_REDUCED_FLOATING_TYPES(iter.dtype(), "golu_forward_cpu", [&]() {
      using f_t = float;
      const Vectorized<f_t> kAlphaVec(static_cast<f_t>(alpha));
      const Vectorized<f_t> kBetaVec(static_cast<f_t>(beta));
      const Vectorized<f_t> kGammaVec(static_cast<f_t>(gamma));
      cpu_kernel_vec(
          iter,
          [alpha, beta, gamma](scalar_t x) -> scalar_t {
            return static_cast<f_t>(x) * static_cast<f_t>(alpha) * std::exp(-static_cast<f_t>(beta) * std::exp(-static_cast<f_t>(gamma) * static_cast<f_t>(x)));
          },
          [kAlphaVec, kBetaVec, kGammaVec](Vectorized<scalar_t> x_vec) -> Vectorized<scalar_t> {
            auto [x_vec0, x_vec1] = convert_to_float<scalar_t>(x_vec);
            return convert_from_float<scalar_t>(
                x_vec0 * kAlphaVec * ( (kBetaVec * (kGammaVec * x_vec0).neg().exp()).neg().exp() ),
                x_vec1 * kAlphaVec * ( (kBetaVec * (kGammaVec * x_vec1).neg().exp()).neg().exp() )
            );
          });
    });
  } else {
    AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES(iter.dtype(), "golu_forward_cpu", [&]() {
      const Vectorized<scalar_t> kAlphaVec(static_cast<scalar_t>(alpha));
      const Vectorized<scalar_t> kBetaVec(static_cast<scalar_t>(beta));
      const Vectorized<scalar_t> kGammaVec(static_cast<scalar_t>(gamma));
      cpu_kernel_vec(
          iter,
          [alpha, beta, gamma](scalar_t x) -> scalar_t {
            return x * static_cast<scalar_t>(alpha) * std::exp(-static_cast<scalar_t>(beta) * std::exp(-static_cast<scalar_t>(gamma) * x));
          },
          [kAlphaVec, kBetaVec, kGammaVec](Vectorized<scalar_t> x_vec) -> Vectorized<scalar_t> {
            return x_vec * kAlphaVec * (kBetaVec * (kGammaVec * x_vec).neg().exp()).neg().exp();
          });
    });
  }
}


// GoLU Backward CPU Kernel Implementation
void GoLUBackwardCPUKernelImpl(TensorIteratorBase& iter, double alpha, double beta, double gamma) {
  if (at::isReducedFloatingType(iter.dtype())) {
    AT_DISPATCH_REDUCED_FLOATING_TYPES(iter.dtype(), "golu_backward_cpu", [&]() {
      using f_t = float;
      const Vectorized<f_t> kAlphaVec(static_cast<f_t>(alpha));
      const Vectorized<f_t> kBetaVec(static_cast<f_t>(beta));
      const Vectorized<f_t> kGammaVec(static_cast<f_t>(gamma));
      const Vectorized<f_t> kOneVec(static_cast<f_t>(1));
      const Vectorized<f_t> kZeroVec(static_cast<f_t>(0));
      cpu_kernel_vec(
          iter,
          [alpha, beta, gamma](scalar_t dy, scalar_t x) -> scalar_t {
            const f_t inner = std::exp(-static_cast<f_t>(gamma) * static_cast<f_t>(x));
            return static_cast<scalar_t>(
              static_cast<f_t>(dy) * static_cast<f_t>(alpha) * std::exp(-static_cast<f_t>(beta) * inner) * (f_t(1) + static_cast<f_t>(beta) * static_cast<f_t>(gamma) * static_cast<f_t>(x) * inner)
            );
          },
          [kAlphaVec, kBetaVec, kGammaVec, kOneVec, kZeroVec](Vectorized<scalar_t> dy_vec, Vectorized<scalar_t> x_vec) -> Vectorized<scalar_t> {
            auto [x_vec0, x_vec1]  = convert_to_float<scalar_t>(x_vec);
            auto [dy_vec0, dy_vec1]= convert_to_float<scalar_t>(dy_vec);
            const auto inner0 = (kGammaVec * x_vec0).neg().exp();
            const auto inner1 = (kGammaVec * x_vec1).neg().exp();
            return convert_from_float<scalar_t>(
              dy_vec0 * kAlphaVec * (kBetaVec * inner0).neg().exp() * (kOneVec + kBetaVec * kGammaVec * x_vec0 * inner0),
              dy_vec1 * kAlphaVec * (kBetaVec * inner1).neg().exp() * (kOneVec + kBetaVec * kGammaVec * x_vec1 * inner1)
            );
          });
    });
  } else {
    AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES(iter.dtype(), "golu_backward_cpu", [&]() {
      const Vectorized<scalar_t> kAlphaVec(static_cast<scalar_t>(alpha));
      const Vectorized<scalar_t> kBetaVec(static_cast<scalar_t>(beta));
      const Vectorized<scalar_t> kGammaVec(static_cast<scalar_t>(gamma));
      const Vectorized<scalar_t> kOneVec(static_cast<scalar_t>(1));
      const Vectorized<scalar_t> kZeroVec(static_cast<scalar_t>(0));
      cpu_kernel_vec(
          iter,
          [alpha, beta, gamma](scalar_t dy, scalar_t x) -> scalar_t {
            const scalar_t inner = std::exp(-static_cast<scalar_t>(gamma) * x);
            return dy * static_cast<scalar_t>(alpha) * std::exp(-static_cast<scalar_t>(beta) * inner) * (static_cast<scalar_t>(1) + static_cast<scalar_t>(beta) * static_cast<scalar_t>(gamma) * x * inner);
          },
          [kAlphaVec, kBetaVec, kGammaVec, kOneVec, kZeroVec](Vectorized<scalar_t> dy_vec, Vectorized<scalar_t> x_vec) -> Vectorized<scalar_t> {
            const auto inner = (x_vec * kGammaVec).neg().exp();
            return dy_vec * kAlphaVec * (kBetaVec * inner).neg().exp() * (kOneVec + kBetaVec * kGammaVec * x_vec * inner);
          });
    });
  }
}


} // extern "C"
