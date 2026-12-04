// Streaming (real-time) decoding: measurements arrive in pieces, detectors
// are formed from them, and observable corrections accumulate across decodes.
//
// The interface and semantics follow CUDA-Q QEC's real-time decoding API
// (enqueue_syndromes / get_corrections / reset_decoder, configured with
// H_sparse, O_sparse and D_sparse), so configurations written for it work
// here unchanged.
#pragma once
#include "qldpc/decoder.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace qldpc {

// Sparse matrices are flattened row by row, each row terminated by -1.
struct StreamConfig {
  int64_t id = 0;
  int block_size = 0;    // columns of H: error mechanisms
  int syndrome_size = 0; // rows of H: detectors
  std::vector<int64_t> H_sparse; // detectors x mechanisms
  std::vector<int64_t> O_sparse; // observables x mechanisms
  std::vector<int64_t> D_sparse; // detectors x measurements
  Config decoder;
};

// Time spent on the most recent completed window, in microseconds.
struct StreamTiming {
  double detectors = 0; // finishing the detector bits after the last measurement
  double decode = 0;    // BP (+ OSD)
  double corrections = 0; // folding the decoded errors into the observables
  double queued = 0;    // async only: time between window completion and decode start
};

class StreamDecoder {
public:
  // With `async`, a completed window is decoded on a worker thread and
  // enqueue() returns at once; get_corrections() waits for pending decodes.
  // The first enqueue of a window wakes the worker, which then spins for up
  // to `spin_us` microseconds waiting for the window to complete, and
  // get_corrections() spins as long for a pending decode (0: both sleep, and
  // each decode pays for thread wake-ups).
  StreamDecoder(const StreamConfig &config, bool async, int spin_us = 200);
  ~StreamDecoder();
  StreamDecoder(const StreamDecoder &) = delete;
  StreamDecoder &operator=(const StreamDecoder &) = delete;

  size_t measurements_per_decode() const;
  size_t num_observables() const;

  // Appends measurement bits. Returns true when they complete a window,
  // which is then decoded. Bits that would overflow the window are rejected
  // with std::length_error and leave the state unchanged.
  bool enqueue(const uint8_t *bits, size_t length);

  // Copies the accumulated corrections (one byte per observable).
  void get_corrections(uint8_t *out, size_t length, bool reset);

  // Drops buffered measurements, pending decodes and corrections.
  void reset();

  // Blocks until every completed window has been decoded.
  void wait() const;

  StreamTiming last_timing() const;
  uint64_t decodes() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Process-wide decoders addressed by id, as in CUDA-Q QEC. Ids must be
// 0 .. count-1 with no duplicates.
void configure_decoders(const std::vector<StreamConfig> &configs, bool async = true,
                        int spin_us = 200);
void finalize_decoders();
bool enqueue_syndromes(uint64_t decoder_id, const uint8_t *bits, size_t length, uint64_t tag = 0);
void get_corrections(uint64_t decoder_id, uint8_t *out, size_t length, bool reset);
void reset_decoder(uint64_t decoder_id);
StreamDecoder &stream_decoder(uint64_t decoder_id);

} // namespace qldpc
