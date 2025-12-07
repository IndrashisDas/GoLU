// Check https://github.com/pytorch/pytorch/tree/main/aten/src/ATen/native/mps/operations/Activation.mm for more MPS Kernels of activations

#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/mps/OperationUtils.h>
#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/empty_like.h>
#include <ATen/ops/empty.h>
#endif

using namespace at;
using namespace at::mps;

namespace at::native {

// --- helpers ---------------------------------------------------------------

static inline std::string scalars_key(double a, double b, double g) {
  char buf[128];
  snprintf(buf, sizeof(buf), ":%g:%g:%g", a, b, g);
  return std::string(buf);
}

static inline bool needs_gather(const Tensor& t) {
  return !(t.is_contiguous(MemoryFormat::Contiguous) ||
           t.is_contiguous(MemoryFormat::ChannelsLast) ||
           t.is_contiguous(MemoryFormat::ChannelsLast3d));
}

// --- forward ---------------------------------------------------------------

Tensor golu_forward_mps(const Tensor& self, double alpha, double beta, double gamma) {
  TORCH_CHECK(self.is_mps(), "golu_forward_mps expects an MPS tensor");
  TORCH_CHECK(c10::isFloatingType(self.scalar_type()), "GoLU expects floating dtype");
  if (self.numel() == 0) return at::empty_like(self);

  bool gather = needs_gather(self);
  Tensor out = at::empty_like(self, gather ? MemoryFormat::Contiguous : MemoryFormat::Preserve);

  using CachedGraph = MPSUnaryCachedGraph;
  MPSStream* stream = getCurrentMPSStream();

  @autoreleasepool {
    const auto key = "golu_forward_mps" + getTensorsStringKey({self}) + scalars_key(alpha, beta, gamma);
    auto cached = LookUpOrCreateCachedGraph<CachedGraph>(key, [&](MPSGraph* g, CachedGraph* cg) {
      // placeholders
      MPSGraphTensor* x = mpsGraphRankedPlaceHolder(g, self);

      // constants (typed to match input)
      auto dt = getMPSDataType(self);
      MPSGraphTensor* a = [g constantWithScalar:(float)alpha shape:@[@1] dataType:dt];
      MPSGraphTensor* b = [g constantWithScalar:(float)beta  shape:@[@1] dataType:dt];
      MPSGraphTensor* gm = [g constantWithScalar:(float)gamma shape:@[@1] dataType:dt];

      // e = exp(-gamma * x)
      MPSGraphTensor* gx   = [g multiplicationWithPrimaryTensor:gm secondaryTensor:x name:nil];
      MPSGraphTensor* neg1 = [g constantWithScalar:-1.0f shape:@[@1] dataType:dt];
      MPSGraphTensor* neg_gx = [g multiplicationWithPrimaryTensor:neg1 secondaryTensor:gx name:nil];
      MPSGraphTensor* e    = [g exponentWithTensor:neg_gx name:nil];

      // outer = exp(-beta * e)
      MPSGraphTensor* be   = [g multiplicationWithPrimaryTensor:b secondaryTensor:e name:nil];
      MPSGraphTensor* neg_be = [g multiplicationWithPrimaryTensor:neg1 secondaryTensor:be name:nil];
      MPSGraphTensor* outer = [g exponentWithTensor:neg_be name:nil];

      // y = x * a * outer
      MPSGraphTensor* ax   = [g multiplicationWithPrimaryTensor:a secondaryTensor:x name:nil];
      MPSGraphTensor* y    = [g multiplicationWithPrimaryTensor:ax secondaryTensor:outer name:nil];

      cg->inputTensor_  = x;
      cg->outputTensor_ = y;
    });

    Placeholder xPH(cached->inputTensor_, self, nil, gather);
    Placeholder yPH(cached->outputTensor_, out, nil, false);

    auto feeds = dictionaryFromPlaceholders(xPH);
    runMPSGraph(stream, cached->graph(), feeds, yPH);
  }

  if (gather) {
    Tensor out_final = at::empty_like(self, MemoryFormat::Preserve);
    out_final.copy_(out);
    return out_final;
  }
  return out;
}

// --- backward --------------------------------------------------------------

Tensor golu_backward_mps(const Tensor& grad_output,
                         const Tensor& self,
                         double alpha, double beta, double gamma) {
  TORCH_CHECK(grad_output.is_mps() && self.is_mps(), "golu_backward_mps expects MPS tensors");
  TORCH_CHECK(grad_output.sizes() == self.sizes(), "shape mismatch");
  if (self.numel() == 0) return at::empty_like(self);

  bool gather = needs_gather(self) || needs_gather(grad_output);
  Tensor grad_in = at::empty_like(self, gather ? MemoryFormat::Contiguous : MemoryFormat::Preserve);

  using CachedGraph = MPSUnaryGradCachedGraph;
  MPSStream* stream = getCurrentMPSStream();

  @autoreleasepool {
    const auto key = "golu_backward_mps" + getTensorsStringKey({self, grad_output}) + scalars_key(alpha, beta, gamma);
    auto cached = LookUpOrCreateCachedGraph<CachedGraph>(key, [&](MPSGraph* g, CachedGraph* cg) {
      auto dt = getMPSDataType(self);
      // placeholders
      MPSGraphTensor* dy = mpsGraphRankedPlaceHolder(g, grad_output);
      MPSGraphTensor* x  = mpsGraphRankedPlaceHolder(g, self);

      // constants
      MPSGraphTensor* a  = [g constantWithScalar:(float)alpha shape:@[@1] dataType:dt];
      MPSGraphTensor* b  = [g constantWithScalar:(float)beta  shape:@[@1] dataType:dt];
      MPSGraphTensor* gm = [g constantWithScalar:(float)gamma shape:@[@1] dataType:dt];
      MPSGraphTensor* one = [g constantWithScalar:1.0f shape:@[@1] dataType:dt];
      MPSGraphTensor* neg1 = [g constantWithScalar:-1.0f shape:@[@1] dataType:dt];

      // e = exp(-gamma * x)
      MPSGraphTensor* gx    = [g multiplicationWithPrimaryTensor:gm secondaryTensor:x name:nil];
      MPSGraphTensor* neg_gx = [g multiplicationWithPrimaryTensor:neg1 secondaryTensor:gx name:nil];
      MPSGraphTensor* e     = [g exponentWithTensor:neg_gx name:nil];

      // exp(-beta * e)
      MPSGraphTensor* be    = [g multiplicationWithPrimaryTensor:b secondaryTensor:e name:nil];
      MPSGraphTensor* neg_be = [g multiplicationWithPrimaryTensor:neg1 secondaryTensor:be name:nil];
      MPSGraphTensor* outer = [g exponentWithTensor:neg_be name:nil];

      // (1 + beta * gamma * x * e)
      MPSGraphTensor* bge   = [g multiplicationWithPrimaryTensor:b secondaryTensor:gm name:nil];
      bge = [g multiplicationWithPrimaryTensor:bge secondaryTensor:x name:nil];
      bge = [g multiplicationWithPrimaryTensor:bge secondaryTensor:e name:nil];
      MPSGraphTensor* inner = [g additionWithPrimaryTensor:one secondaryTensor:bge name:nil];

      // dy * alpha * exp(-beta*e) * inner
      MPSGraphTensor* factor = [g multiplicationWithPrimaryTensor:a secondaryTensor:outer name:nil];
      factor = [g multiplicationWithPrimaryTensor:factor secondaryTensor:inner name:nil];
      MPSGraphTensor* dx = [g multiplicationWithPrimaryTensor:dy secondaryTensor:factor name:nil];

      cg->gradOutputTensor_ = dy;
      cg->inputTensor_      = x;
      cg->gradInputTensor_  = dx;
    });

    Placeholder dyPH(cached->gradOutputTensor_, grad_output, nil, gather);
    Placeholder xPH (cached->inputTensor_,      self,         nil, gather);
    Placeholder dxPH(cached->gradInputTensor_,  grad_in,      nil, false);

    auto feeds = dictionaryFromPlaceholders(dyPH, xPH);
    runMPSGraph(stream, cached->graph(), feeds, dxPH);
  }

  if (gather) {
    Tensor grad_final = at::empty_like(self, MemoryFormat::Preserve);
    grad_final.copy_(grad_in);
    return grad_final;
  }
  return grad_in;
}

// --- Optional: register as custom dispatch key "Metal" or behind a custom ns

TORCH_LIBRARY_IMPL(golu, Metal, m) {
  m.impl("golu_forward",  TORCH_FN(golu_forward_mps));
  m.impl("golu_backward", TORCH_FN(golu_backward_mps));
}

} // namespace at::native
