// BP+OSD decoder for (quantum) LDPC codes, CPU and CUDA.
#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace qldpc {

// MinSumMemory: min-sum with memory strength gamma0 for every variable.
// MinSumDisorderedMemory: min-sum with a per-variable memory strength;
// with composition = 1 this is Relay-BP.
enum class BpMethod { SumProduct = 0, MinSum = 1, MinSumMemory = 2, MinSumDisorderedMemory = 3 };
enum class RelayStop { All = 0, FirstConv = 1, NConv = 2 };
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

  // Memory BP and Relay-BP (bp_method MinSumMemory / MinSumDisorderedMemory).
  double gamma0 = std::numeric_limits<double>::quiet_NaN(); // required by method 2 and relay
  std::vector<double> gamma_dist;                // [min, max] for random per-variable gammas
  std::vector<std::vector<double>> explicit_gammas; // rows of per-variable gammas
  int composition = 0;   // 1: sequential relay (Relay-BP)
  int relay_pre_iter = 0;
  int relay_num_sets = 1;
  RelayStop relay_stop = RelayStop::All;
  int relay_stop_nconv = 1;
  uint64_t bp_seed = 42; // seeds std::mt19937_64 for gamma_dist
  // Memory BP / Relay-BP on the GPU: true (default) sums each variable's
  // messages in a fixed order, so results are reproducible and identical to
  // the CPU backend. false accumulates them with floating-point atomics:
  // not reproducible run to run, and on an A30 it measured slower.
  bool deterministic = true;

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
