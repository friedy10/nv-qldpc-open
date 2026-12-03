// BP+OSD decoder for (quantum) LDPC codes, CPU and CUDA.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace qldpc {

enum class BpMethod { SumProduct = 0, MinSum = 1 };
enum class OsdMethod { Osd0 = 0, Exhaustive = 1, CombinationSweep = 2 };
enum class Device { Cpu = 0, Cuda = 1 };

struct Config {
  // Prior error probability of every bit, unless error_rate_vec is given.
  double error_rate = 0.001;
  std::vector<double> error_rate_vec; // empty, or one entry per column

  int max_iterations = 30;
  int iter_per_check = 1; // test for convergence every this many iterations
  BpMethod bp_method = BpMethod::SumProduct;
  double scale_factor = 1.0; // min-sum scale; 0 uses 1 - 2^-(iteration+1)
  double clip_value = 0.0;   // clip messages to [-c, c]; 0 disables

  bool use_osd = false;
  OsdMethod osd_method = OsdMethod::Osd0;
  int osd_order = 0;

  Device device = Device::Cpu;
  int batch_size = 0;  // syndromes per GPU launch; 0 picks from a memory budget
  int num_threads = 0; // CPU worker threads; 0 uses hardware concurrency
};

class Decoder {
public:
  // H is a dense row-major m x n matrix; non-zero bytes are ones.
  Decoder(const uint8_t *H, int m, int n, const Config &config);
  ~Decoder();
  Decoder(const Decoder &) = delete;
  Decoder &operator=(const Decoder &) = delete;

  int num_checks() const;
  int num_bits() const;

  // syndromes: batch x m bytes. errors: batch x n bytes. converged and
  // iterations: batch entries each (either may be null). `converged` reports
  // whether BP alone reproduced the syndrome.
  void decode_batch(const uint8_t *syndromes, size_t batch, uint8_t *errors, uint8_t *converged,
                    int32_t *iterations);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// True when this build has the CUDA backend and a device is visible.
bool cuda_available();

} // namespace qldpc
