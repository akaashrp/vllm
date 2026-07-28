#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <unistd.h>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace vllm::scheduler_sim {

namespace {

struct MsgpackValue {
  enum class Kind { Null, Bool, Int, UInt, Double, String, Array, Map };

  Kind kind = Kind::Null;
  bool bool_value = false;
  int64_t int_value = 0;
  uint64_t uint_value = 0;
  double double_value = 0.0;
  std::string string_value;
  std::vector<MsgpackValue> array_value;
  std::vector<std::pair<std::string, MsgpackValue>> map_value;

  static MsgpackValue Null() { return {}; }
  static MsgpackValue FromBool(bool value) {
    MsgpackValue out;
    out.kind = Kind::Bool;
    out.bool_value = value;
    return out;
  }
  static MsgpackValue FromInt(int64_t value) {
    MsgpackValue out;
    out.kind = Kind::Int;
    out.int_value = value;
    return out;
  }
  static MsgpackValue FromUInt(uint64_t value) {
    MsgpackValue out;
    out.kind = Kind::UInt;
    out.uint_value = value;
    return out;
  }
  static MsgpackValue FromDouble(double value) {
    MsgpackValue out;
    out.kind = Kind::Double;
    out.double_value = value;
    return out;
  }
  static MsgpackValue FromString(std::string value) {
    MsgpackValue out;
    out.kind = Kind::String;
    out.string_value = std::move(value);
    return out;
  }
  static MsgpackValue FromArray(std::vector<MsgpackValue> values) {
    MsgpackValue out;
    out.kind = Kind::Array;
    out.array_value = std::move(values);
    return out;
  }
  static MsgpackValue FromMap(
      std::vector<std::pair<std::string, MsgpackValue>> entries) {
    MsgpackValue out;
    out.kind = Kind::Map;
    out.map_value = std::move(entries);
    return out;
  }
};

class MsgpackParser {
 public:
  MsgpackParser(const char* data, size_t length)
      : data_(reinterpret_cast<const uint8_t*>(data)), size_(length) {}

  MsgpackValue parse() {
    MsgpackValue value = parse_value();
    if (offset_ != size_) {
      throw std::runtime_error("Unexpected bytes after msgpack payload");
    }
    return value;
  }

 private:
  MsgpackValue parse_value() {
    uint8_t prefix = read_byte();
    if (prefix <= 0x7f) {
      return MsgpackValue::FromUInt(prefix);
    }
    if (prefix >= 0xe0) {
      return MsgpackValue::FromInt(static_cast<int8_t>(prefix));
    }
    if ((prefix & 0xe0) == 0xa0) {
      const size_t size = prefix & 0x1f;
      return MsgpackValue::FromString(read_string(size));
    }
    if ((prefix & 0xf0) == 0x80) {
      const size_t size = prefix & 0x0f;
      return parse_map(size);
    }
    if ((prefix & 0xf0) == 0x90) {
      const size_t size = prefix & 0x0f;
      return parse_array(size);
    }

    switch (prefix) {
      case 0xc0:
        return MsgpackValue::Null();
      case 0xc2:
        return MsgpackValue::FromBool(false);
      case 0xc3:
        return MsgpackValue::FromBool(true);
      case 0xcc:
        return MsgpackValue::FromUInt(read_unsigned(1));
      case 0xcd:
        return MsgpackValue::FromUInt(read_unsigned(2));
      case 0xce:
        return MsgpackValue::FromUInt(read_unsigned(4));
      case 0xcf:
        return MsgpackValue::FromUInt(read_unsigned(8));
      case 0xd0:
        return MsgpackValue::FromInt(read_signed(1));
      case 0xd1:
        return MsgpackValue::FromInt(read_signed(2));
      case 0xd2:
        return MsgpackValue::FromInt(read_signed(4));
      case 0xd3:
        return MsgpackValue::FromInt(read_signed(8));
      case 0xca:
        return MsgpackValue::FromDouble(read_float32());
      case 0xcb:
        return MsgpackValue::FromDouble(read_float64());
      case 0xd9:
        return MsgpackValue::FromString(read_string(read_unsigned(1)));
      case 0xda:
        return MsgpackValue::FromString(read_string(read_unsigned(2)));
      case 0xdb:
        return MsgpackValue::FromString(read_string(read_unsigned(4)));
      case 0xdc:
        return parse_array(read_unsigned(2));
      case 0xdd:
        return parse_array(read_unsigned(4));
      case 0xde:
        return parse_map(read_unsigned(2));
      case 0xdf:
        return parse_map(read_unsigned(4));
      default:
        break;
    }
    throw std::runtime_error("Unsupported msgpack prefix: " +
                             std::to_string(prefix));
  }

  MsgpackValue parse_array(size_t length) {
    std::vector<MsgpackValue> elements;
    elements.reserve(length);
    for (size_t i = 0; i < length; ++i) {
      elements.emplace_back(parse_value());
    }
    return MsgpackValue::FromArray(std::move(elements));
  }

  MsgpackValue parse_map(size_t length) {
    std::vector<std::pair<std::string, MsgpackValue>> entries;
    entries.reserve(length);
    for (size_t i = 0; i < length; ++i) {
      MsgpackValue key = parse_value();
      if (key.kind != MsgpackValue::Kind::String) {
        throw std::runtime_error("Expected string key in msgpack map");
      }
      entries.emplace_back(std::move(key.string_value), parse_value());
    }
    return MsgpackValue::FromMap(std::move(entries));
  }

  uint8_t read_byte() {
    if (offset_ >= size_) {
      throw std::runtime_error("Unexpected end of msgpack payload");
    }
    return data_[offset_++];
  }

  uint64_t read_unsigned(size_t num_bytes) {
    if (num_bytes == 0 || num_bytes > sizeof(uint64_t)) {
      throw std::runtime_error("Invalid msgpack integer length");
    }
    if (offset_ + num_bytes > size_) {
      throw std::runtime_error("Unexpected end of msgpack payload");
    }
    uint64_t value = 0;
    for (size_t i = 0; i < num_bytes; ++i) {
      value = (value << 8) | data_[offset_ + i];
    }
    offset_ += num_bytes;
    return value;
  }

  static int64_t sign_extend(uint64_t value, size_t bits) {
    const uint64_t mask = uint64_t{1} << (bits - 1);
    if (value & mask) {
      const uint64_t extend = (~uint64_t{0}) << bits;
      return static_cast<int64_t>(value | extend);
    }
    return static_cast<int64_t>(value);
  }

  int64_t read_signed(size_t num_bytes) {
    uint64_t raw = read_unsigned(num_bytes);
    size_t bits = num_bytes * 8;
    return sign_extend(raw, bits);
  }

  std::string read_string(size_t length) {
    if (offset_ + length > size_) {
      throw std::runtime_error("Unexpected end of msgpack payload");
    }
    std::string out(reinterpret_cast<const char*>(data_ + offset_), length);
    offset_ += length;
    return out;
  }

  double read_float32() {
    uint32_t bits = static_cast<uint32_t>(read_unsigned(4));
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return static_cast<double>(value);
  }

  double read_float64() {
    uint64_t bits = read_unsigned(8);
    double value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  const uint8_t* data_;
  size_t size_;
  size_t offset_ = 0;
};

struct KVCacheSpecNative {
  int64_t block_size = 0;
};

struct KVCacheGroupSpecNative {
  std::vector<std::string> layer_names;
  KVCacheSpecNative kv_cache_spec;
};

struct SchedulerConfigSnapshotNative {
  int64_t max_num_batched_tokens = 0;
  int64_t max_num_seqs = 0;
  int64_t max_model_len = 0;
  int64_t long_prefill_token_threshold = 0;
  bool chunked_prefill_enabled = false;
  std::string policy;
  std::string batch_time_feature_set = "legacy";
};

struct SchedulerKVCacheSnapshotNative {
  int64_t num_gpu_blocks = 0;
  int64_t block_size = 0;
  std::vector<KVCacheGroupSpecNative> kv_cache_groups;
  double kv_cache_usage = 0.0;
  int64_t kv_cache_total_blocks = 0;
  int64_t kv_cache_free_blocks = 0;
};

struct SchedulerParallelSnapshotNative {
  int64_t decode_context_parallel_size = 1;
};

struct InflightBatchSnapshotNative {
  int64_t batch_prefill_tokens = 0;
  int64_t batch_prefill_tokens_sq = 0;
  int64_t batch_decode_tokens = 0;
  int64_t batch_total_context_len = 0;
  int64_t batch_sq_sum_context_len = 0;
  int64_t batch_prefill_x_processed_ctx_sum = 0;
  std::vector<int64_t> projected_output_request_indices;
};

struct RequestStateSnapshotNative {
  std::string request_id;
  std::string status;
  int64_t priority = 0;
  double arrival_time = 0.0;
  int64_t num_prompt_tokens = 0;
  int64_t num_computed_tokens = 0;
  int64_t num_output_target_tokens = 0;
  int64_t num_prompt_processed_tokens = 0;
  int64_t num_output_processed_tokens = 0;
  int64_t max_tokens = 0;
  int64_t num_preemptions = 0;
  int64_t num_cached_tokens = 0;
  bool is_long_prompt = false;
  std::vector<int64_t> kv_block_counts;
};

struct SchedulerStateSnapshotNative {
  int64_t version = 0;
  double created_at = 0.0;
  int64_t num_running = 0;
  int64_t num_waiting = 0;
  std::vector<std::string> running_request_ids;
  std::vector<std::string> waiting_request_ids;
  std::unordered_map<std::string, RequestStateSnapshotNative> requests;
  SchedulerConfigSnapshotNative config;
  SchedulerKVCacheSnapshotNative kv_cache_config;
  SchedulerParallelSnapshotNative parallel_config;
  int64_t resident_set_size = 0;
  int64_t waiting_set_size = 0;
  int64_t prefill_backlog_running_tokens = 0;
  int64_t prefill_backlog_running_sq_sum_tokens = 0;
  int64_t prefill_backlog_waiting_tokens = 0;
  int64_t prefill_backlog_waiting_sq_sum_tokens = 0;
  int64_t prefill_backlog_total_tokens = 0;
  int64_t prefill_backlog_total_sq_sum_tokens = 0;
  int64_t decode_backlog_total_tokens = 0;
  int64_t running_context_length_sum_snapshot = 0;
  int64_t running_context_length_sq_sum_snapshot = 0;
  int64_t decode_reserve_tokens = 0;
  std::optional<InflightBatchSnapshotNative> inflight_batch;
  double build_latency_ms = 0.0;
};

struct PendingDispatchNative {
  std::string request_id;
  int64_t prompt_tokens = 0;
  double predicted_output_tokens = 0.0;
  int64_t completion_cap = 0;
  double ready_at_s = 0.0;
};

static int64_t PendingDispatchOutputTarget(
    const SchedulerStateSnapshotNative& snapshot,
    const PendingDispatchNative& pending) {
  const int64_t prompt_tokens = std::max<int64_t>(0, pending.prompt_tokens);
  const int64_t model_cap =
      std::max<int64_t>(1, snapshot.config.max_model_len - prompt_tokens);
  const int64_t request_cap =
      pending.completion_cap > 0
          ? std::min<int64_t>(pending.completion_cap, model_cap)
          : model_cap;
  const int64_t predicted_target =
      pending.predicted_output_tokens > 0.0
          ? static_cast<int64_t>(std::ceil(pending.predicted_output_tokens))
          : 1;
  return std::min<int64_t>(
      request_cap,
      std::max<int64_t>(
          1, predicted_target +
                 std::max<int64_t>(1, snapshot.decode_reserve_tokens)));
}

enum class SimulationStopModeNative {
  kDrain,
  kFirstSchedule,
  kPrefillDone,
};

static constexpr char kProbeRequestId[] = "__PROBE__";

class SimRequestState;

struct FutureArrivalNative {
  double ready_time_ms = 0.0;
  double arrival_time_s = 0.0;
  int64_t arrival_order = 0;
  SimRequestState* request = nullptr;
};

class SimRequestState {
 public:
  explicit SimRequestState(const RequestStateSnapshotNative& snapshot)
      : snapshot_(snapshot),
        status_(NormalizeStatus(snapshot.status)),
        num_computed_tokens_(snapshot.num_computed_tokens),
        prefill_processed_(snapshot.num_prompt_processed_tokens),
        decode_processed_(snapshot.num_output_processed_tokens),
        num_preemptions_(snapshot.num_preemptions),
        num_cached_tokens_(snapshot.num_cached_tokens) {}

  const std::string& request_id() const { return snapshot_.request_id; }
  const std::string& status() const { return status_; }
  void set_status(const std::string& status) { status_ = status; }

  int64_t priority() const { return snapshot_.priority; }
  double arrival_time() const { return snapshot_.arrival_time; }

  int64_t num_tokens() const {
    return snapshot_.num_prompt_tokens + decode_processed_;
  }
  int64_t num_prompt_tokens() const { return snapshot_.num_prompt_tokens; }

  int64_t num_computed_tokens() const { return num_computed_tokens_; }
  void set_num_computed_tokens(int64_t value) { num_computed_tokens_ = value; }

  int64_t prefill_remaining() const {
    return std::max<int64_t>(0,
                             snapshot_.num_prompt_tokens - prefill_processed_);
  }

  int64_t decode_remaining() const {
    return std::max<int64_t>(
        0, snapshot_.num_output_target_tokens - decode_processed_);
  }

  int64_t prefill_processed() const { return prefill_processed_; }
  int64_t decode_processed() const { return decode_processed_; }
  int64_t num_cached_tokens() const { return num_cached_tokens_; }
  void set_num_cached_tokens(int64_t value) { num_cached_tokens_ = value; }
  int64_t num_preemptions() const { return num_preemptions_; }
  void increment_preemptions() { ++num_preemptions_; }

  void ensure_decode_backlog() {
    if (prefill_remaining() == 0 && decode_remaining() > 0) {
      int64_t target_prefix = snapshot_.num_prompt_tokens + decode_processed_;
      if (num_computed_tokens_ >= target_prefix) {
        num_computed_tokens_ = target_prefix - 1;
      }
    }
  }

  std::pair<int64_t, int64_t> consume(int64_t num_tokens) {
    int64_t prefill_consumed =
        std::min<int64_t>(num_tokens, prefill_remaining());
    if (prefill_consumed > 0) {
      prefill_processed_ += prefill_consumed;
      num_tokens -= prefill_consumed;
    }
    int64_t decode_consumed = std::min<int64_t>(num_tokens, decode_remaining());
    if (decode_consumed > 0) {
      num_tokens -= decode_consumed;
    }
    int64_t consumed = prefill_consumed + decode_consumed;
    if (consumed > 0) {
      num_computed_tokens_ += consumed;
    }
    return {prefill_consumed, decode_consumed};
  }

  void mark_scheduled(double current_time_ms) {
    if (!first_scheduled_time_ms_) {
      first_scheduled_time_ms_ = current_time_ms;
    }
  }

  void mark_prefill_done(double completed_time_ms) {
    if (!prefill_done_time_ms_) {
      prefill_done_time_ms_ = completed_time_ms;
    }
  }

  void mark_finished(double completed_time_ms) {
    if (!finished_time_ms_) {
      finished_time_ms_ = completed_time_ms;
      status_ = "FINISHED";
    }
  }

  const std::optional<double>& first_scheduled_time_ms() const {
    return first_scheduled_time_ms_;
  }

  const std::optional<double>& prefill_done_time_ms() const {
    return prefill_done_time_ms_;
  }

  bool is_finished() const {
    return prefill_remaining() == 0 && decode_remaining() == 0;
  }

  void set_prefill_processed(int64_t value) { prefill_processed_ = value; }
  void set_decode_processed(int64_t value) { decode_processed_ = value; }
  void add_decode_processed(int64_t delta) { decode_processed_ += delta; }

 private:
  static std::string NormalizeStatus(const std::string& status) {
    if (status.find("WAITING") != std::string::npos) {
      return "WAITING";
    }
    if (status.find("FINISHED") != std::string::npos) {
      return "FINISHED";
    }
    return status;
  }

  RequestStateSnapshotNative snapshot_;
  std::string status_;
  int64_t num_computed_tokens_;
  int64_t prefill_processed_;
  int64_t decode_processed_;
  int64_t num_preemptions_;
  int64_t num_cached_tokens_;
  std::optional<double> first_scheduled_time_ms_;
  std::optional<double> prefill_done_time_ms_;
  std::optional<double> finished_time_ms_;
};

class SimulationContext {
 public:
  explicit SimulationContext(
      const SchedulerStateSnapshotNative& snapshot,
      const std::vector<PendingDispatchNative>& pending_dispatches = {},
      std::optional<int64_t> probe_prompt_tokens = std::nullopt,
      double simulation_timestamp = 0.0,
      double probe_ready_delay_ms = 0.0,
      bool collect_diagnostics = false)
      : snapshot_(snapshot),
        kv_free_blocks_(snapshot.kv_cache_config.kv_cache_free_blocks),
        current_time_ms_(0.0),
        total_prefill_tokens_(0),
        total_decode_tokens_(0),
        num_batches_(0) {
    requests_.reserve(snapshot.requests.size() + pending_dispatches.size() +
                      (probe_prompt_tokens.has_value() ? 1 : 0));
    for (const auto& entry : snapshot.requests) {
      requests_.emplace(entry.first, SimRequestState(entry.second));
      kv_allocations_[entry.first] =
          entry.second.kv_block_counts.empty()
              ? std::vector<int64_t>(num_kv_groups(), 0)
              : entry.second.kv_block_counts;
    }
    for (const auto& req_id : snapshot.running_request_ids) {
      auto* req = find_request(req_id);
      if (req) {
        running_.push_back(req);
      }
    }
    for (const auto& req_id : snapshot.waiting_request_ids) {
      auto* req = find_request(req_id);
      if (req) {
        waiting_.push_back(req);
      }
    }
    running_at_snapshot_ = snapshot.running_request_ids.size();
    queued_at_snapshot_ =
        static_cast<int64_t>(snapshot.waiting_request_ids.size());

    int64_t arrival_order = 0;
    bool has_timestamped_pending = false;
    for (const auto& pending : pending_dispatches) {
      if (snapshot.requests.find(pending.request_id) !=
          snapshot.requests.end()) {
        observed_pending_request_ids_.push_back(pending.request_id);
        continue;
      }
      const bool is_timestamped = pending.ready_at_s > 0.0;
      const double ready_at_s =
          is_timestamped ? pending.ready_at_s : simulation_timestamp;
      const double ready_time_ms =
          std::max(0.0, (ready_at_s - simulation_timestamp) * 1000.0);
      RequestStateSnapshotNative request =
          BuildSyntheticRequest(pending.request_id, pending.prompt_tokens,
                                pending.predicted_output_tokens,
                                pending.completion_cap, ready_at_s);
      if (!is_timestamped) {
        add_waiting_request(std::move(request));
      } else {
        has_timestamped_pending = true;
        add_future_request(std::move(request), ready_time_ms, ready_at_s,
                           arrival_order);
      }
      ++arrival_order;
      ++overlay_request_count_;
      if (collect_diagnostics) {
        overlay_request_ids_.push_back(pending.request_id);
      }
      ++queued_at_snapshot_;
    }
    if (probe_prompt_tokens.has_value()) {
      probe_request_id_ = std::string(kProbeRequestId);
      probe_ready_delay_ms = std::max(0.0, probe_ready_delay_ms);
      const double probe_ready_at_s =
          simulation_timestamp + probe_ready_delay_ms / 1000.0;
      RequestStateSnapshotNative probe = BuildSyntheticRequest(
          kProbeRequestId, *probe_prompt_tokens, 0.0, 1, probe_ready_at_s);
      probe.num_output_target_tokens = 1;
      probe.max_tokens = 1;
      if (probe_ready_delay_ms <= 0.0 && !has_timestamped_pending) {
        add_waiting_request(std::move(probe));
      } else {
        add_future_request(std::move(probe), probe_ready_delay_ms,
                           probe_ready_at_s, arrival_order);
      }
    }
    std::stable_sort(
        future_arrivals_.begin(), future_arrivals_.end(),
        [](const FutureArrivalNative& lhs, const FutureArrivalNative& rhs) {
          if (lhs.arrival_time_s != rhs.arrival_time_s) {
            return lhs.arrival_time_s < rhs.arrival_time_s;
          }
          return lhs.arrival_order < rhs.arrival_order;
        });
  }

  const SchedulerStateSnapshotNative& snapshot() const { return snapshot_; }

  std::vector<SimRequestState*>& running() { return running_; }
  const std::vector<SimRequestState*>& running() const { return running_; }

  std::deque<SimRequestState*>& waiting() { return waiting_; }
  const std::deque<SimRequestState*>& waiting() const { return waiting_; }

  double& current_time_ms() { return current_time_ms_; }
  double current_time_ms() const { return current_time_ms_; }
  int64_t& total_prefill_tokens() { return total_prefill_tokens_; }
  int64_t total_prefill_tokens_value() const { return total_prefill_tokens_; }
  int64_t& total_decode_tokens() { return total_decode_tokens_; }
  int64_t total_decode_tokens_value() const { return total_decode_tokens_; }
  int64_t& num_batches() { return num_batches_; }
  int64_t num_batches_value() const { return num_batches_; }

  int64_t running_at_snapshot() const { return running_at_snapshot_; }
  int64_t queued_at_snapshot() const { return queued_at_snapshot_; }
  const std::optional<std::string>& probe_request_id() const {
    return probe_request_id_;
  }
  const std::vector<std::string>& overlay_request_ids() const {
    return overlay_request_ids_;
  }
  std::vector<std::string> take_observed_pending_request_ids() {
    return std::move(observed_pending_request_ids_);
  }
  int64_t overlay_request_count() const { return overlay_request_count_; }

  bool has_pending_requests() const {
    if (!running_.empty() || !waiting_.empty()) {
      return true;
    }
    return next_future_arrival_index_ < future_arrivals_.size();
  }

  void release_ready_arrivals() {
    while (next_future_arrival_index_ < future_arrivals_.size()) {
      const FutureArrivalNative& arrival =
          future_arrivals_[next_future_arrival_index_];
      if (arrival.ready_time_ms > current_time_ms_) {
        break;
      }
      waiting_.push_back(arrival.request);
      ++next_future_arrival_index_;
    }
  }

  std::optional<double> next_arrival_time_ms() const {
    if (next_future_arrival_index_ >= future_arrivals_.size()) {
      return std::nullopt;
    }
    return future_arrivals_[next_future_arrival_index_].ready_time_ms;
  }

  int64_t visible_running_size() const {
    int64_t total = 0;
    for (const SimRequestState* request : running_) {
      if (request == nullptr) {
        continue;
      }
      if (probe_request_id_ && request->request_id() == *probe_request_id_) {
        continue;
      }
      ++total;
    }
    return total;
  }

  int64_t visible_waiting_size() const {
    int64_t total = 0;
    for (const SimRequestState* request : waiting_) {
      if (request == nullptr) {
        continue;
      }
      if (probe_request_id_ && request->request_id() == *probe_request_id_) {
        continue;
      }
      ++total;
    }
    return total;
  }

  SimRequestState* get_request(const std::string& request_id) {
    return find_request(request_id);
  }

  void materialize_projected_outputs(
      std::vector<std::string>* materialized = nullptr,
      std::vector<std::string>* finished = nullptr) {
    if (!snapshot_.inflight_batch.has_value()) {
      return;
    }
    for (int64_t index :
         snapshot_.inflight_batch->projected_output_request_indices) {
      if (index < 0 ||
          static_cast<size_t>(index) >= snapshot_.running_request_ids.size()) {
        throw std::runtime_error(
            "Inflight projected-output request index is out of range");
      }
      const std::string& request_id =
          snapshot_.running_request_ids[static_cast<size_t>(index)];
      SimRequestState* request = find_request(request_id);
      if (request == nullptr || request->decode_remaining() <= 0) {
        continue;
      }
      request->add_decode_processed(1);
      if (materialized != nullptr) {
        materialized->push_back(request_id);
      }
      if (request->is_finished()) {
        request->mark_finished(current_time_ms_);
        free_request_blocks(*request);
        running_.erase(std::remove(running_.begin(), running_.end(), request),
                       running_.end());
        if (finished != nullptr) {
          finished->push_back(request_id);
        }
      }
    }
  }

  int64_t num_kv_groups() const {
    return static_cast<int64_t>(
        snapshot_.kv_cache_config.kv_cache_groups.size());
  }

  int64_t block_size() const { return snapshot_.kv_cache_config.block_size; }

  const std::vector<int64_t>& allocated_blocks(
      const SimRequestState& req) const {
    auto it = kv_allocations_.find(req.request_id());
    if (it == kv_allocations_.end()) {
      static const std::vector<int64_t> kEmpty;
      return kEmpty;
    }
    return it->second;
  }

  void free_request_blocks(SimRequestState& req) {
    auto& current = kv_allocations_[req.request_id()];
    int64_t reclaimed = 0;
    for (int64_t blocks : current) {
      reclaimed += blocks;
    }
    kv_free_blocks_ += reclaimed;
    current.assign(num_kv_groups(), 0);
  }

  std::vector<std::vector<int64_t>> create_empty_block_list() const {
    return std::vector<std::vector<int64_t>>(num_kv_groups());
  }

  std::pair<std::vector<std::vector<int64_t>>, int64_t> get_computed_blocks(
      SimRequestState& /*req*/) {
    return {create_empty_block_list(), 0};
  }

  std::vector<int64_t>& get_blocks(const std::string& request_id) {
    auto it = kv_allocations_.find(request_id);
    if (it == kv_allocations_.end()) {
      auto inserted = kv_allocations_.emplace(
          request_id, std::vector<int64_t>(num_kv_groups(), 0));
      return inserted.first->second;
    }
    return it->second;
  }

  std::optional<std::vector<int64_t>> allocate_slots(
      SimRequestState& req, int64_t num_new_tokens,
      int64_t /*num_new_computed_tokens*/ = 0,
      const std::vector<std::vector<int64_t>>* /*new_computed_blocks*/ =
          nullptr,
      int64_t /*num_lookahead_tokens*/ = 0, bool /*delay_cache_blocks*/ = false,
      int64_t /*num_encoder_tokens*/ = 0) {
    int64_t block_size = this->block_size();
    if (block_size <= 0) {
      return std::nullopt;
    }
    auto& current_blocks = get_blocks(req.request_id());
    int64_t total_tokens_after = req.num_computed_tokens() + num_new_tokens;
    int64_t group_count = num_kv_groups();
    size_t required_size = static_cast<size_t>(group_count);
    ensure_block_scratch(required_size);
    auto& required = block_requirement_scratch_;
    auto& additional = block_additional_scratch_;
    std::fill_n(required.begin(), required_size, int64_t{0});
    std::fill_n(additional.begin(), required_size, int64_t{0});
    for (int64_t i = 0; i < group_count; ++i) {
      size_t idx = static_cast<size_t>(i);
      required[idx] = (total_tokens_after + block_size - 1) / block_size;
    }
    int64_t additional_total = 0;
    for (int64_t i = 0; i < group_count; ++i) {
      size_t idx = static_cast<size_t>(i);
      additional[idx] =
          std::max<int64_t>(0, required[idx] - current_blocks[idx]);
      additional_total += additional[idx];
    }
    if (additional_total > kv_free_blocks_) {
      return std::nullopt;
    }
    kv_free_blocks_ -= additional_total;
    for (int64_t i = 0; i < group_count; ++i) {
      size_t idx = static_cast<size_t>(i);
      current_blocks[idx] += additional[idx];
    }
    return current_blocks;
  }

  bool can_allocate_slots(SimRequestState& req, int64_t num_new_tokens) {
    int64_t block_size = this->block_size();
    if (block_size <= 0) {
      return false;
    }
    const auto& current_blocks = get_blocks(req.request_id());
    int64_t total_tokens_after = req.num_computed_tokens() + num_new_tokens;
    int64_t group_count = num_kv_groups();
    size_t required_size = static_cast<size_t>(group_count);
    ensure_block_scratch(required_size);
    auto& required = block_requirement_scratch_;
    std::fill_n(required.begin(), required_size, int64_t{0});
    int64_t additional_total = 0;
    for (int64_t i = 0; i < group_count; ++i) {
      size_t idx = static_cast<size_t>(i);
      required[idx] = (total_tokens_after + block_size - 1) / block_size;
      additional_total +=
          std::max<int64_t>(0, required[idx] - current_blocks[idx]);
    }
    if (additional_total > kv_free_blocks_) {
      return false;
    }
    return true;
  }

 private:
  RequestStateSnapshotNative BuildSyntheticRequest(
      const std::string& request_id, int64_t prompt_tokens,
      double predicted_output_tokens, int64_t completion_cap,
      double arrival_time) const {
    RequestStateSnapshotNative request;
    request.request_id = request_id;
    request.status = "WAITING";
    request.priority = 0;
    request.arrival_time = arrival_time;
    request.num_prompt_tokens = std::max<int64_t>(0, prompt_tokens);
    request.num_computed_tokens = 0;
    request.num_prompt_processed_tokens = 0;
    request.num_output_processed_tokens = 0;
    request.num_preemptions = 0;
    request.num_cached_tokens = 0;
    request.is_long_prompt =
        snapshot_.config.long_prefill_token_threshold > 0 &&
        request.num_prompt_tokens >
            snapshot_.config.long_prefill_token_threshold;
    const int64_t model_cap = std::max<int64_t>(
        1, snapshot_.config.max_model_len - request.num_prompt_tokens);
    request.max_tokens =
        completion_cap > 0 ? std::min(completion_cap, model_cap) : model_cap;
    PendingDispatchNative pending{
        request_id,
        request.num_prompt_tokens,
        predicted_output_tokens,
        completion_cap,
        arrival_time,
    };
    request.num_output_target_tokens =
        PendingDispatchOutputTarget(snapshot_, pending);
    request.kv_block_counts.assign(
        snapshot_.kv_cache_config.kv_cache_groups.size(), 0);
    return request;
  }

  SimRequestState* register_synthetic_request(
      RequestStateSnapshotNative request) {
    const std::string request_id = request.request_id;
    auto [it, inserted] =
        requests_.emplace(request_id, SimRequestState(request));
    if (!inserted) {
      throw std::runtime_error("Duplicate simulated request ID: " + request_id);
    }
    kv_allocations_.emplace(request_id,
                            std::vector<int64_t>(num_kv_groups(), 0));
    return &it->second;
  }

  void add_waiting_request(RequestStateSnapshotNative request) {
    waiting_.push_back(register_synthetic_request(std::move(request)));
  }

  void add_future_request(RequestStateSnapshotNative request,
                          double ready_time_ms, double arrival_time_s,
                          int64_t arrival_order) {
    SimRequestState* simulated =
        register_synthetic_request(std::move(request));
    future_arrivals_.push_back(FutureArrivalNative{
        std::max(0.0, ready_time_ms), arrival_time_s, arrival_order,
        simulated});
  }

  SimRequestState* find_request(const std::string& request_id) {
    auto it = requests_.find(request_id);
    if (it == requests_.end()) {
      return nullptr;
    }
    return &it->second;
  }

  const SchedulerStateSnapshotNative& snapshot_;
  std::unordered_map<std::string, SimRequestState> requests_;
  std::vector<SimRequestState*> running_;
  std::deque<SimRequestState*> waiting_;
  std::unordered_map<std::string, std::vector<int64_t>> kv_allocations_;
  int64_t kv_free_blocks_;
  double current_time_ms_;
  int64_t total_prefill_tokens_;
  int64_t total_decode_tokens_;
  int64_t num_batches_;
  int64_t queued_at_snapshot_ = 0;
  int64_t running_at_snapshot_ = 0;
  std::optional<std::string> probe_request_id_;
  int64_t overlay_request_count_ = 0;
  std::vector<std::string> overlay_request_ids_;
  std::vector<std::string> observed_pending_request_ids_;
  std::vector<FutureArrivalNative> future_arrivals_;
  size_t next_future_arrival_index_ = 0;
  std::vector<int64_t> block_requirement_scratch_;
  std::vector<int64_t> block_additional_scratch_;

  void ensure_block_scratch(size_t count) {
    if (block_requirement_scratch_.size() < count) {
      block_requirement_scratch_.resize(count);
    }
    if (block_additional_scratch_.size() < count) {
      block_additional_scratch_.resize(count);
    }
  }
};

struct SimulationMetadataNative {
  int64_t num_batches = 0;
  int64_t num_running = 0;
  int64_t num_waiting = 0;
  int64_t running_at_snapshot = 0;
  int64_t queued_at_snapshot = 0;
  int64_t total_prefill_tokens = 0;
  int64_t total_decode_tokens = 0;
  double estimated_wait_ms = 0.0;
};

struct SimulationDiagnosticsNative {
  double inflight_full_batch_ms = 0.0;
  double inflight_residual_batch_ms = 0.0;
  std::vector<std::string> overlay_request_ids;
  std::vector<std::string> materialized_projected_output_request_ids;
  std::vector<std::string> projected_finished_request_ids;
};

struct SimulationRunNative {
  SimulationMetadataNative metadata;
  int64_t effective_num_requests = 0;
  std::vector<std::string> observed_pending_request_ids;
  SimulationDiagnosticsNative diagnostics;
};

struct SimulationOutcome {
  int64_t snapshot_version = 0;
  double snapshot_timestamp = 0.0;
  double simulation_timestamp = 0.0;
  int64_t num_requests = 0;
  double snapshot_build_latency_ms = 0.0;
  double simulation_latency_ms = 0.0;
  SimulationMetadataNative metadata;
};

constexpr char kSnapshotShmMagic[] = "VLLMSHM1";
constexpr uint32_t kSnapshotShmVersion = 1;
constexpr uint32_t kSnapshotShmHeaderSize = 112;
constexpr int kSnapshotShmReadMaxRetries = 32;
constexpr int64_t kDefaultSnapshotWatcherPollIntervalMs = 1;

struct SnapshotShmHeaderNative {
  uint64_t sequence = 0;
  uint64_t snapshot_version = 0;
  double created_at = 0.0;
  uint64_t payload_size = 0;
  double prefill_backlog_total_tokens = 0.0;
  double build_latency_ms = 0.0;
};

template <typename T>
static T ReadUnalignedLittleEndian(const char* data) {
  T value;
  std::memcpy(&value, data, sizeof(T));
  return value;
}

static SnapshotShmHeaderNative DecodeSnapshotShmHeaderNative(
    const char* data,
    size_t size) {
  if (size < kSnapshotShmHeaderSize) {
    throw std::runtime_error("Snapshot SHM header is truncated");
  }
  if (std::memcmp(data, kSnapshotShmMagic, sizeof(kSnapshotShmMagic) - 1) != 0) {
    throw std::runtime_error("Snapshot SHM magic mismatch");
  }
  const uint32_t version = ReadUnalignedLittleEndian<uint32_t>(data + 8);
  if (version != kSnapshotShmVersion) {
    throw std::runtime_error("Snapshot SHM version mismatch");
  }
  const uint32_t header_size =
      ReadUnalignedLittleEndian<uint32_t>(data + 12);
  if (header_size != kSnapshotShmHeaderSize) {
    throw std::runtime_error("Snapshot SHM header size mismatch");
  }

  SnapshotShmHeaderNative header;
  header.sequence = ReadUnalignedLittleEndian<uint64_t>(data + 16);
  header.snapshot_version = ReadUnalignedLittleEndian<uint64_t>(data + 24);
  header.created_at = ReadUnalignedLittleEndian<double>(data + 32);
  header.payload_size = ReadUnalignedLittleEndian<uint64_t>(data + 40);
  header.prefill_backlog_total_tokens =
      ReadUnalignedLittleEndian<double>(data + 48);
  header.build_latency_ms = ReadUnalignedLittleEndian<double>(data + 56);
  return header;
}

static std::optional<std::string> ReadSnapshotPayloadFromMappedShm(
    const char* base,
    size_t mapping_size,
    SnapshotShmHeaderNative* header_out) {
  if (mapping_size < kSnapshotShmHeaderSize) {
    throw std::runtime_error("Snapshot SHM mapping is smaller than header");
  }
  std::array<char, kSnapshotShmHeaderSize> header_before{};
  std::array<char, kSnapshotShmHeaderSize> header_after{};
  for (int attempt = 0; attempt < kSnapshotShmReadMaxRetries; ++attempt) {
    std::memcpy(header_before.data(), base, kSnapshotShmHeaderSize);
    SnapshotShmHeaderNative parsed_before =
        DecodeSnapshotShmHeaderNative(header_before.data(), header_before.size());
    if ((parsed_before.sequence & 1U) != 0U) {
      continue;
    }
    if (parsed_before.payload_size >
        static_cast<uint64_t>(mapping_size - kSnapshotShmHeaderSize)) {
      throw std::runtime_error("Snapshot SHM payload size is out of bounds");
    }
    std::string payload(parsed_before.payload_size, '\0');
    if (!payload.empty()) {
      std::memcpy(payload.data(), base + kSnapshotShmHeaderSize, payload.size());
    }
    std::memcpy(header_after.data(), base, kSnapshotShmHeaderSize);
    if (std::memcmp(header_before.data(), header_after.data(),
                    kSnapshotShmHeaderSize) != 0) {
      continue;
    }
    SnapshotShmHeaderNative parsed_after =
        DecodeSnapshotShmHeaderNative(header_after.data(), header_after.size());
    if ((parsed_after.sequence & 1U) != 0U) {
      continue;
    }
    if (header_out != nullptr) {
      *header_out = parsed_after;
    }
    return payload;
  }
  return std::nullopt;
}

static std::optional<SnapshotShmHeaderNative> ReadSnapshotHeaderFromMappedShm(
    const char* base,
    size_t mapping_size) {
  if (mapping_size < kSnapshotShmHeaderSize) {
    throw std::runtime_error("Snapshot SHM mapping is smaller than header");
  }
  std::array<char, kSnapshotShmHeaderSize> header_before{};
  std::array<char, kSnapshotShmHeaderSize> header_after{};
  for (int attempt = 0; attempt < kSnapshotShmReadMaxRetries; ++attempt) {
    std::memcpy(header_before.data(), base, kSnapshotShmHeaderSize);
    SnapshotShmHeaderNative parsed_before =
        DecodeSnapshotShmHeaderNative(header_before.data(), header_before.size());
    if ((parsed_before.sequence & 1U) != 0U) {
      continue;
    }
    std::memcpy(header_after.data(), base, kSnapshotShmHeaderSize);
    if (std::memcmp(header_before.data(), header_after.data(),
                    kSnapshotShmHeaderSize) != 0) {
      continue;
    }
    SnapshotShmHeaderNative parsed_after =
        DecodeSnapshotShmHeaderNative(header_after.data(), header_after.size());
    if ((parsed_after.sequence & 1U) != 0U) {
      continue;
    }
    return parsed_after;
  }
  return std::nullopt;
}

struct SnapshotShmMapping {
  int fd = -1;
  size_t size = 0;
  char* ptr = nullptr;

  SnapshotShmMapping() = default;
  SnapshotShmMapping(const SnapshotShmMapping&) = delete;
  SnapshotShmMapping& operator=(const SnapshotShmMapping&) = delete;

  SnapshotShmMapping(SnapshotShmMapping&& other) noexcept
      : fd(other.fd), size(other.size), ptr(other.ptr) {
    other.fd = -1;
    other.size = 0;
    other.ptr = nullptr;
  }

  SnapshotShmMapping& operator=(SnapshotShmMapping&& other) noexcept {
    if (this == &other) {
      return *this;
    }
    close();
    fd = other.fd;
    size = other.size;
    ptr = other.ptr;
    other.fd = -1;
    other.size = 0;
    other.ptr = nullptr;
    return *this;
  }

  ~SnapshotShmMapping() { close(); }

  void close() {
    if (ptr != nullptr) {
      ::munmap(ptr, size);
      ptr = nullptr;
    }
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
    size = 0;
  }
};

static std::string NormalizeSnapshotShmName(const std::string& name) {
  if (name.empty()) {
    throw std::runtime_error("snapshot SHM name must be non-empty");
  }
  if (name.front() == '/') {
    return name;
  }
  return "/" + name;
}

static std::optional<SnapshotShmMapping> TryOpenSnapshotShmMapping(
    const std::string& shm_name,
    size_t expected_size_bytes) {
  const std::string normalized_name = NormalizeSnapshotShmName(shm_name);
  const int fd = ::shm_open(normalized_name.c_str(), O_RDONLY, 0);
  if (fd < 0) {
    if (errno == ENOENT) {
      return std::nullopt;
    }
    throw std::runtime_error("Failed to open snapshot SHM " + normalized_name +
                             ": " + std::strerror(errno));
  }
  struct stat statbuf;
  if (::fstat(fd, &statbuf) != 0) {
    const int saved_errno = errno;
    ::close(fd);
    throw std::runtime_error("Failed to stat snapshot SHM " + normalized_name +
                             ": " + std::strerror(saved_errno));
  }
  if (statbuf.st_size < static_cast<off_t>(kSnapshotShmHeaderSize)) {
    ::close(fd);
    throw std::runtime_error("Snapshot SHM region is smaller than header");
  }
  if (expected_size_bytes > 0 &&
      static_cast<size_t>(statbuf.st_size) < expected_size_bytes) {
    ::close(fd);
    throw std::runtime_error("Snapshot SHM region is smaller than expected");
  }
  void* mapped = ::mmap(nullptr, static_cast<size_t>(statbuf.st_size), PROT_READ,
                        MAP_SHARED, fd, 0);
  if (mapped == MAP_FAILED) {
    const int saved_errno = errno;
    ::close(fd);
    throw std::runtime_error("Failed to mmap snapshot SHM " + normalized_name +
                             ": " + std::strerror(saved_errno));
  }

  SnapshotShmMapping mapping;
  mapping.fd = fd;
  mapping.size = static_cast<size_t>(statbuf.st_size);
  mapping.ptr = static_cast<char*>(mapped);
  return mapping;
}

static py::dict MetadataToPyDict(
    const SimulationMetadataNative& metadata) {
  py::dict dict;
  dict["num_batches"] = metadata.num_batches;
  dict["num_running"] = metadata.num_running;
  dict["num_waiting"] = metadata.num_waiting;
  dict["running_at_snapshot"] = metadata.running_at_snapshot;
  dict["queued_at_snapshot"] = metadata.queued_at_snapshot;
  dict["total_prefill_tokens"] = metadata.total_prefill_tokens;
  dict["total_decode_tokens"] = metadata.total_decode_tokens;
  dict["estimated_wait_ms"] = metadata.estimated_wait_ms;
  return dict;
}

static py::dict DiagnosticsToPyDict(
    const SimulationDiagnosticsNative& diagnostics) {
  py::dict dict;
  dict["inflight_full_batch_ms"] = diagnostics.inflight_full_batch_ms;
  dict["inflight_residual_batch_ms"] = diagnostics.inflight_residual_batch_ms;
  dict["overlay_count"] =
      static_cast<int64_t>(diagnostics.overlay_request_ids.size());
  dict["overlay_request_ids"] = diagnostics.overlay_request_ids;
  dict["materialized_projected_output_request_ids"] =
      diagnostics.materialized_projected_output_request_ids;
  dict["projected_finished_request_ids"] =
      diagnostics.projected_finished_request_ids;
  return dict;
}

static std::vector<PendingDispatchNative> ParsePendingDispatches(
    const py::iterable& values) {
  std::vector<PendingDispatchNative> pending;
  std::unordered_set<std::string> request_ids;
  for (const py::handle& item : values) {
    py::tuple descriptor = py::cast<py::tuple>(item);
    if (descriptor.size() != 4 && descriptor.size() != 5) {
      throw std::runtime_error(
          "Pending dispatch descriptors must contain four or five fields");
    }
    PendingDispatchNative parsed;
    parsed.request_id = py::cast<std::string>(descriptor[0]);
    parsed.prompt_tokens = py::cast<int64_t>(descriptor[1]);
    parsed.predicted_output_tokens = py::cast<double>(descriptor[2]);
    parsed.completion_cap = py::cast<int64_t>(descriptor[3]);
    if (descriptor.size() == 5) {
      parsed.ready_at_s = py::cast<double>(descriptor[4]);
    }
    if (parsed.request_id.empty()) {
      throw std::runtime_error("Pending dispatch request ID must not be empty");
    }
    if (parsed.prompt_tokens < 0 || parsed.completion_cap <= 0 ||
        !std::isfinite(parsed.predicted_output_tokens) ||
        !std::isfinite(parsed.ready_at_s) || parsed.ready_at_s < 0.0) {
      throw std::runtime_error("Invalid pending dispatch descriptor");
    }
    if (!request_ids.insert(parsed.request_id).second) {
      throw std::runtime_error("Duplicate pending dispatch request ID: " +
                               parsed.request_id);
    }
    pending.push_back(std::move(parsed));
  }
  return pending;
}

static SimulationStopModeNative ParseStopMode(
    std::optional<std::string> stop_mode,
    SimulationStopModeNative default_mode) {
  if (!stop_mode.has_value()) {
    return default_mode;
  }
  std::string normalized = *stop_mode;
  std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (normalized == "drain") {
    return SimulationStopModeNative::kDrain;
  }
  if (normalized == "first_schedule") {
    return SimulationStopModeNative::kFirstSchedule;
  }
  if (normalized == "prefill_done") {
    return SimulationStopModeNative::kPrefillDone;
  }
  throw std::runtime_error("Unknown simulation stop mode: " + *stop_mode);
}

template <typename Container>
void RemoveAll(Container& container,
               const std::vector<SimRequestState*>& targets) {
  if (targets.empty()) {
    return;
  }
  thread_local std::vector<SimRequestState*> removal_scratch;
  removal_scratch.assign(targets.begin(), targets.end());
  std::sort(removal_scratch.begin(), removal_scratch.end());

  container.erase(std::remove_if(container.begin(), container.end(),
                                 [&](SimRequestState* item) {
                                   return std::binary_search(
                                       removal_scratch.begin(),
                                       removal_scratch.end(), item);
                                 }),
                  container.end());
}

struct BatchBuildOutput {
  std::vector<SimRequestState*> batch_requests;
  std::vector<int64_t> batch_tokens;
  int64_t sum_context_length = 0;
  int64_t sum_sq_tokens = 0;
  int64_t prefill_x_processed_ctx_sum = 0;
};

static BatchBuildOutput BuildNextBatch(SimulationContext& state,
                                       bool use_prefill_cross_term) {
  const auto& config = state.snapshot().config;
  BatchBuildOutput output;
  auto& batch_requests = output.batch_requests;
  auto& batch_tokens = output.batch_tokens;

  std::vector<SimRequestState*> scheduled_new_reqs;
  std::vector<SimRequestState*> scheduled_resumed_reqs;
  std::vector<SimRequestState*> scheduled_running_reqs;
  std::vector<SimRequestState*> preempted_reqs;
  std::vector<std::pair<SimRequestState*, std::vector<int64_t>>>
      req_to_new_blocks;
  const size_t prealloc =
      static_cast<size_t>(std::max<int64_t>(int64_t{0}, config.max_num_seqs));
  req_to_new_blocks.reserve(prealloc);
  std::vector<int64_t> scheduled_token_counts;
  scheduled_token_counts.reserve(prealloc);

  int64_t token_budget = config.max_num_batched_tokens;
  size_t req_index = 0;
  auto& running = state.running();

  while (req_index < running.size()) {
    SimRequestState* request = running[req_index];
    request->ensure_decode_backlog();

    if (token_budget <= 0) {
      break;
    }
    if (request->is_finished()) {
      ++req_index;
      continue;
    }

    int64_t num_new_tokens =
        request->num_tokens() - request->num_computed_tokens();
    if (num_new_tokens <= 0) {
      throw std::runtime_error(
          "Request has no new tokens to schedule");
    }

    if (config.long_prefill_token_threshold > 0 &&
        config.long_prefill_token_threshold < num_new_tokens) {
      num_new_tokens = config.long_prefill_token_threshold;
    }

    int64_t remaining_model_budget =
        config.max_model_len - request->num_computed_tokens();
    num_new_tokens = std::min<int64_t>(
        num_new_tokens, std::min(token_budget, remaining_model_budget));

    if (num_new_tokens <= 0) {
      ++req_index;
      continue;
    }

    std::optional<std::vector<int64_t>> new_blocks;
    while (true) {
      new_blocks = state.allocate_slots(*request, num_new_tokens);
      if (new_blocks.has_value()) {
        break;
      }

      SimRequestState* preempted_req = nullptr;
      if (config.policy == "priority") {
        throw std::runtime_error(
            "Priority scheduling not implemented yet");
      } else {
        if (running.empty()) {
          break;
        }
        preempted_req = running.back();
        running.pop_back();
      }

      state.free_request_blocks(*preempted_req);
      preempted_req->set_status("PREEMPTED");
      preempted_req->set_num_computed_tokens(0);
      preempted_req->set_prefill_processed(0);
      preempted_req->increment_preemptions();

      if (config.policy == "priority") {
        throw std::runtime_error(
            "Priority scheduling not implemented yet");
      } else {
        state.waiting().push_front(preempted_req);
      }

      preempted_reqs.push_back(preempted_req);
      if (preempted_req == request) {
        break;
      }
    }

    if (!new_blocks.has_value()) {
      break;
    }

    scheduled_running_reqs.push_back(request);
    req_to_new_blocks.emplace_back(request, std::move(*new_blocks));
    scheduled_token_counts.push_back(num_new_tokens);
    token_budget -= num_new_tokens;
    ++req_index;

    batch_requests.push_back(request);
    batch_tokens.push_back(num_new_tokens);
    int64_t request_tokens = request->num_tokens();
    output.sum_context_length += request_tokens;
    output.sum_sq_tokens += request_tokens * request_tokens;
    if (use_prefill_cross_term) {
      const int64_t processed_ctx = std::min(
          request->num_prompt_tokens(), request->num_computed_tokens());
      const int64_t prefill_tokens = std::max<int64_t>(
          0, std::min(request->num_prompt_tokens(),
                      request->num_computed_tokens() + num_new_tokens) -
                 processed_ctx);
      output.prefill_x_processed_ctx_sum += prefill_tokens * processed_ctx;
    }
  }

  std::deque<SimRequestState*> skipped_waiting_requests;

  if (preempted_reqs.empty()) {
    while (!state.waiting().empty()) {
      if (token_budget <= 0) {
        break;
      }
      if (static_cast<int64_t>(state.running().size()) >=
          config.max_num_seqs) {
        break;
      }

      SimRequestState* request = nullptr;
      if (config.policy == "priority") {
        throw std::runtime_error(
            "Priority scheduling not implemented yet");
      } else {
        request = state.waiting().front();
      }
      request->ensure_decode_backlog();

      std::vector<std::vector<int64_t>> new_computed_blocks;
      int64_t num_new_local_computed_tokens = 0;
      int64_t num_computed_tokens = 0;
      if (request->num_computed_tokens() == 0) {
        auto computed = state.get_computed_blocks(*request);
        new_computed_blocks = std::move(computed.first);
        num_new_local_computed_tokens = computed.second;
        num_computed_tokens = num_new_local_computed_tokens;
      } else {
        new_computed_blocks = state.create_empty_block_list();
        num_new_local_computed_tokens = 0;
        num_computed_tokens = request->num_computed_tokens();
      }

      int64_t num_new_tokens =
          request->num_tokens() - num_computed_tokens;
      if (config.long_prefill_token_threshold > 0 &&
          config.long_prefill_token_threshold < num_new_tokens) {
        num_new_tokens = config.long_prefill_token_threshold;
      }

      if (!config.chunked_prefill_enabled &&
          num_new_tokens > token_budget) {
        if (config.policy == "priority") {
          throw std::runtime_error(
              "Priority scheduling not implemented yet");
        } else {
          state.waiting().pop_front();
          skipped_waiting_requests.push_front(request);
        }
        continue;
      }

      num_new_tokens = std::min<int64_t>(num_new_tokens, token_budget);
      if (num_new_tokens <= 0) {
        break;
      }

      auto new_blocks =
          state.allocate_slots(*request, num_new_tokens,
                               num_new_local_computed_tokens,
                               &new_computed_blocks);
      if (!new_blocks.has_value()) {
        break;
      }

      if (config.policy == "priority") {
        throw std::runtime_error(
            "Priority scheduling not implemented yet");
      } else {
        request = state.waiting().front();
        state.waiting().pop_front();
      }

      state.running().push_back(request);

      if (request->status() == "WAITING") {
        scheduled_new_reqs.push_back(request);
      } else if (request->status() == "PREEMPTED") {
        scheduled_resumed_reqs.push_back(request);
      } else {
        throw std::runtime_error("Invalid request status: " +
                                 request->status());
      }

      req_to_new_blocks.emplace_back(request,
                                     state.get_blocks(request->request_id()));
      scheduled_token_counts.push_back(num_new_tokens);
      token_budget -= num_new_tokens;
      request->set_status("RUNNING");
      request->set_num_computed_tokens(num_computed_tokens);
      if (request->num_cached_tokens() < 0) {
        request->set_num_cached_tokens(num_computed_tokens);
      }

      batch_requests.push_back(request);
      batch_tokens.push_back(num_new_tokens);
      int64_t request_tokens = request->num_tokens();
      output.sum_context_length += request_tokens;
      output.sum_sq_tokens += request_tokens * request_tokens;
      if (use_prefill_cross_term) {
        const int64_t processed_ctx = std::min(
            request->num_prompt_tokens(), request->num_computed_tokens());
        const int64_t prefill_tokens = std::max<int64_t>(
            0, std::min(request->num_prompt_tokens(),
                        request->num_computed_tokens() + num_new_tokens) -
                   processed_ctx);
        output.prefill_x_processed_ctx_sum += prefill_tokens * processed_ctx;
      }
    }
  }

  if (!skipped_waiting_requests.empty()) {
    if (config.policy == "priority") {
      throw std::runtime_error(
          "Priority scheduling not implemented yet");
    } else {
      for (SimRequestState* req : skipped_waiting_requests) {
        state.waiting().push_front(req);
      }
    }
  }

  int64_t total_num_scheduled_tokens = 0;
  for (int64_t tokens : scheduled_token_counts) {
    total_num_scheduled_tokens += tokens;
  }
  if (total_num_scheduled_tokens > config.max_num_batched_tokens) {
    throw std::runtime_error(
        "Scheduled tokens exceed max_num_batched_tokens");
  }
  if (token_budget < 0) {
    throw std::runtime_error("Token budget went negative");
  }
  size_t scheduled_total =
      scheduled_new_reqs.size() + scheduled_resumed_reqs.size() +
      scheduled_running_reqs.size();
  if (scheduled_total > state.running().size()) {
    throw std::runtime_error(
        "Scheduled requests exceed running queue length");
  }

  return output;
}

struct ApplyBatchOutput {
  int64_t total_prefill = 0;
  int64_t total_prefill_sq_sum = 0;
  int64_t total_decode = 0;
  std::vector<SimRequestState*> prefill_done;
  std::vector<SimRequestState*> finished;
};

static ApplyBatchOutput ApplyBatchResultNative(
    SimulationContext& state,
    const std::vector<SimRequestState*>& batch_requests,
    const std::vector<int64_t>& batch_tokens) {
  ApplyBatchOutput result;
  const auto& config = state.snapshot().config;

  std::vector<SimRequestState*> stopped_running_reqs;
  std::vector<SimRequestState*> stopped_preempted_reqs;

  for (size_t i = 0; i < batch_requests.size(); ++i) {
    SimRequestState* request = batch_requests[i];
    int64_t num_tokens_scheduled = batch_tokens[i];
    if (num_tokens_scheduled <= 0 || request == nullptr) {
      continue;
    }

    int64_t prefill_before = request->prefill_remaining();
    int64_t decode_before = request->decode_remaining();
    auto consumed = request->consume(num_tokens_scheduled);
    int64_t consumed_prefill = consumed.first;
    int64_t consumed_decode = consumed.second;
    result.total_prefill += consumed_prefill;
    result.total_prefill_sq_sum += consumed_prefill * consumed_prefill;
    result.total_decode += consumed_decode;

    int64_t emitted_decode = consumed_decode;
    if (prefill_before > 0 && request->prefill_remaining() == 0 &&
        decode_before > 0) {
      emitted_decode += 1;
    }

    if (emitted_decode > 0) {
      emitted_decode =
          std::min<int64_t>(emitted_decode, request->decode_remaining());
      request->add_decode_processed(emitted_decode);
    }

    if (prefill_before > 0 && request->prefill_remaining() == 0) {
      result.prefill_done.push_back(request);
    }
    if (decode_before > 0 && request->is_finished()) {
      std::string status_before_stop = request->status();
      state.free_request_blocks(*request);
      request->set_status("FINISHED");
      if (status_before_stop == "RUNNING") {
        stopped_running_reqs.push_back(request);
      } else {
        stopped_preempted_reqs.push_back(request);
      }
    }
  }

  if (!stopped_running_reqs.empty()) {
    RemoveAll(state.running(), stopped_running_reqs);
  }
  if (!stopped_preempted_reqs.empty()) {
    RemoveAll(state.waiting(), stopped_preempted_reqs);
  }

  result.finished = stopped_running_reqs;
  result.finished.insert(result.finished.end(),
                         stopped_preempted_reqs.begin(),
                         stopped_preempted_reqs.end());

  (void)config;
  return result;
}

static double EstimateBatchTime(int64_t num_prefill_tokens,
                                int64_t num_prefill_sq_sum,
                                int64_t num_decode_tokens,
                                int64_t sum_context_length,
                                int64_t context_feature_value,
                                double intercept,
                                double prefill_coeff,
                                double prefill_sq_coeff,
                                double decode_coeff,
                                double sum_coeff,
                                double context_feature_coeff) {
  if (num_prefill_tokens <= 0 && num_decode_tokens <= 0) {
    throw std::runtime_error("Batch must have at least one token");
  }
  return (intercept + (prefill_coeff * num_prefill_tokens) +
          (prefill_sq_coeff * num_prefill_sq_sum) +
          (decode_coeff * num_decode_tokens) +
          (sum_coeff * sum_context_length) +
          (context_feature_coeff * context_feature_value)) *
         1000;
}

static bool UsesPrefillCrossTerm(const std::string& feature_set) {
  if (feature_set == "legacy") {
    return false;
  }
  if (feature_set == "cross_term") {
    return true;
  }
  throw std::runtime_error("Unsupported batch-time feature set: " +
                           feature_set);
}

static SimulationRunNative RunSimulationNative(
    const SchedulerStateSnapshotNative& snapshot, double intercept,
    double prefill_coeff, double prefill_sq_coeff, double decode_coeff,
    double sum_coeff, double sum_sq_coeff,
    std::optional<int64_t> prompt_tokens_override = std::nullopt,
    SimulationStopModeNative stop_mode = SimulationStopModeNative::kDrain,
    const std::vector<PendingDispatchNative>& pending_dispatches = {},
    std::optional<double> simulation_now = std::nullopt,
    double probe_ready_delay_ms = 0.0,
    bool collect_diagnostics = false) {
  if (!simulation_now.has_value()) {
    simulation_now = std::chrono::duration<double>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
  }
  SimulationContext state(
      snapshot, pending_dispatches, prompt_tokens_override, *simulation_now,
      probe_ready_delay_ms, collect_diagnostics);
  SimulationRunNative result;
  const bool use_prefill_cross_term =
      UsesPrefillCrossTerm(snapshot.config.batch_time_feature_set);
  result.effective_num_requests = static_cast<int64_t>(
      snapshot.requests.size() + state.overlay_request_count());
  result.observed_pending_request_ids =
      state.take_observed_pending_request_ids();
  if (collect_diagnostics) {
    result.diagnostics.overlay_request_ids = state.overlay_request_ids();
  }

  if (snapshot.inflight_batch.has_value()) {
    const auto& inflight = *snapshot.inflight_batch;
    const double full_batch_ms = std::max(
        0.0,
        EstimateBatchTime(
            inflight.batch_prefill_tokens, inflight.batch_prefill_tokens_sq,
            inflight.batch_decode_tokens, inflight.batch_total_context_len,
            use_prefill_cross_term
                ? inflight.batch_prefill_x_processed_ctx_sum
                : inflight.batch_sq_sum_context_len,
            intercept, prefill_coeff,
            prefill_sq_coeff, decode_coeff, sum_coeff, sum_sq_coeff));
    const double elapsed_ms =
        std::max(0.0, (*simulation_now - snapshot.created_at -
                       snapshot.build_latency_ms / 1000.0) *
                          1000.0);
    const double residual_ms = std::max(0.0, full_batch_ms - elapsed_ms);
    if (collect_diagnostics) {
      result.diagnostics.inflight_full_batch_ms = full_batch_ms;
      result.diagnostics.inflight_residual_batch_ms = residual_ms;
    }
    state.current_time_ms() = residual_ms;
    state.materialize_projected_outputs(
        collect_diagnostics
            ? &result.diagnostics.materialized_projected_output_request_ids
            : nullptr,
        collect_diagnostics
            ? &result.diagnostics.projected_finished_request_ids
            : nullptr);
  }

  const std::optional<std::string>& probe_request_id = state.probe_request_id();
  SimRequestState* probe_request = probe_request_id.has_value()
                                       ? state.get_request(*probe_request_id)
                                       : nullptr;
  int idle_ticks = 0;
  const int max_idle_ticks = 4;

  while (true) {
    state.release_ready_arrivals();
    auto batch = BuildNextBatch(state, use_prefill_cross_term);
    if (batch.batch_requests.empty()) {
      std::optional<double> next_arrival_time_ms =
          state.next_arrival_time_ms();
      if (next_arrival_time_ms.has_value()) {
        state.current_time_ms() =
            std::max(state.current_time_ms(), *next_arrival_time_ms);
        continue;
      }
      if (stop_mode == SimulationStopModeNative::kDrain &&
          !state.has_pending_requests()) {
        break;
      }
      idle_ticks += 1;
      if (idle_ticks >= max_idle_ticks) {
        throw std::runtime_error(
            "Simulation stalled: no requests can be scheduled");
      }
      continue;
    }
    idle_ticks = 0;

    double start_time = state.current_time_ms();
    bool contains_probe = false;
    for (SimRequestState* req : batch.batch_requests) {
      if (req != nullptr) {
        req->mark_scheduled(start_time);
        contains_probe = contains_probe || req == probe_request;
      }
    }
    if (contains_probe &&
        stop_mode == SimulationStopModeNative::kFirstSchedule) {
      break;
    }

    auto apply_result =
        ApplyBatchResultNative(state, batch.batch_requests, batch.batch_tokens);
    double batch_time = EstimateBatchTime(
        apply_result.total_prefill, apply_result.total_prefill_sq_sum,
        apply_result.total_decode, batch.sum_context_length,
        use_prefill_cross_term ? batch.prefill_x_processed_ctx_sum
                               : batch.sum_sq_tokens,
        intercept, prefill_coeff, prefill_sq_coeff,
        decode_coeff, sum_coeff, sum_sq_coeff);
    double end_time = start_time + batch_time;

    for (SimRequestState* req : apply_result.prefill_done) {
      req->mark_prefill_done(end_time);
    }
    for (SimRequestState* req : apply_result.finished) {
      req->mark_finished(end_time);
    }

    state.total_prefill_tokens() += apply_result.total_prefill;
    state.total_decode_tokens() += apply_result.total_decode;
    state.current_time_ms() = end_time;
    state.num_batches() += 1;
    if (probe_request != nullptr &&
        stop_mode == SimulationStopModeNative::kPrefillDone &&
        probe_request->prefill_done_time_ms().has_value()) {
      break;
    }
    if (stop_mode == SimulationStopModeNative::kDrain &&
        !state.has_pending_requests()) {
      break;
    }
  }

  SimulationMetadataNative& metadata = result.metadata;
  metadata.num_batches = state.num_batches_value();
  metadata.num_running = state.visible_running_size();
  metadata.num_waiting = state.visible_waiting_size();
  metadata.running_at_snapshot = state.running_at_snapshot();
  metadata.queued_at_snapshot = state.queued_at_snapshot();
  metadata.total_prefill_tokens = state.total_prefill_tokens_value();
  metadata.total_decode_tokens = state.total_decode_tokens_value();
  if (probe_request != nullptr) {
    if (stop_mode == SimulationStopModeNative::kFirstSchedule) {
      metadata.estimated_wait_ms =
          probe_request->first_scheduled_time_ms().value_or(0.0);
    } else {
      metadata.estimated_wait_ms =
          probe_request->prefill_done_time_ms().value_or(
              state.current_time_ms());
    }
  } else {
    metadata.estimated_wait_ms = state.current_time_ms();
  }
  return result;
}

static const MsgpackValue& RequireKind(const MsgpackValue& value,
                                       MsgpackValue::Kind kind,
                                       const char* context) {
  if (value.kind != kind) {
    throw std::runtime_error(std::string("Expected ") + context);
  }
  return value;
}

static const MsgpackValue& GetMapValue(const MsgpackValue& map,
                                       const std::string& key) {
  RequireKind(map, MsgpackValue::Kind::Map, "map");
  for (const auto& entry : map.map_value) {
    if (entry.first == key) {
      return entry.second;
    }
  }
  throw std::runtime_error("Missing key in snapshot: " + key);
}

static const MsgpackValue* FindMapValue(const MsgpackValue& map,
                                        const std::string& key) {
  RequireKind(map, MsgpackValue::Kind::Map, "map");
  for (const auto& entry : map.map_value) {
    if (entry.first == key) {
      return &entry.second;
    }
  }
  return nullptr;
}

static int64_t ToInt(const MsgpackValue& value, const char* field) {
  switch (value.kind) {
    case MsgpackValue::Kind::Int:
      return value.int_value;
    case MsgpackValue::Kind::UInt:
      return static_cast<int64_t>(value.uint_value);
    case MsgpackValue::Kind::Double:
      return static_cast<int64_t>(value.double_value);
    default:
      throw std::runtime_error(std::string("Expected integer for ") + field);
  }
}

static double ToDouble(const MsgpackValue& value, const char* field) {
  switch (value.kind) {
    case MsgpackValue::Kind::Double:
      return value.double_value;
    case MsgpackValue::Kind::Int:
      return static_cast<double>(value.int_value);
    case MsgpackValue::Kind::UInt:
      return static_cast<double>(value.uint_value);
    default:
      throw std::runtime_error(std::string("Expected float for ") + field);
  }
}

static bool ToBool(const MsgpackValue& value, const char* field) {
  if (value.kind == MsgpackValue::Kind::Bool) {
    return value.bool_value;
  }
  if (value.kind == MsgpackValue::Kind::Int) {
    return value.int_value != 0;
  }
  if (value.kind == MsgpackValue::Kind::UInt) {
    return value.uint_value != 0;
  }
  throw std::runtime_error(std::string("Expected bool for ") + field);
}

static std::string ToString(const MsgpackValue& value, const char* field) {
  if (value.kind != MsgpackValue::Kind::String) {
    throw std::runtime_error(std::string("Expected string for ") + field);
  }
  return value.string_value;
}

static std::vector<std::string> ToStringVector(const MsgpackValue& value,
                                               const char* field) {
  RequireKind(value, MsgpackValue::Kind::Array, field);
  std::vector<std::string> out;
  out.reserve(value.array_value.size());
  for (const auto& element : value.array_value) {
    out.emplace_back(ToString(element, field));
  }
  return out;
}

static std::vector<int64_t> ToIntVector(const MsgpackValue& value,
                                        const char* field) {
  RequireKind(value, MsgpackValue::Kind::Array, field);
  std::vector<int64_t> out;
  out.reserve(value.array_value.size());
  for (const auto& element : value.array_value) {
    out.emplace_back(ToInt(element, field));
  }
  return out;
}

static KVCacheSpecNative ParseKVCacheSpec(const MsgpackValue& value) {
  RequireKind(value, MsgpackValue::Kind::Map, "kv_cache_spec");
  KVCacheSpecNative spec;
  spec.block_size = ToInt(GetMapValue(value, "block_size"), "block_size");
  return spec;
}

static KVCacheGroupSpecNative ParseKVGroup(const MsgpackValue& value) {
  RequireKind(value, MsgpackValue::Kind::Map, "kv_cache_group");
  KVCacheGroupSpecNative group;
  group.layer_names =
      ToStringVector(GetMapValue(value, "layer_names"), "layer_names");
  group.kv_cache_spec =
      ParseKVCacheSpec(GetMapValue(value, "kv_cache_spec"));
  return group;
}

static SchedulerConfigSnapshotNative ParseConfig(const MsgpackValue& value) {
  RequireKind(value, MsgpackValue::Kind::Map, "config");
  SchedulerConfigSnapshotNative config;
  config.max_num_batched_tokens =
      ToInt(GetMapValue(value, "max_num_batched_tokens"),
            "max_num_batched_tokens");
  config.max_num_seqs =
      ToInt(GetMapValue(value, "max_num_seqs"), "max_num_seqs");
  config.max_model_len =
      ToInt(GetMapValue(value, "max_model_len"), "max_model_len");
  config.long_prefill_token_threshold =
      ToInt(GetMapValue(value, "long_prefill_token_threshold"),
            "long_prefill_token_threshold");
  config.chunked_prefill_enabled =
      ToBool(GetMapValue(value, "chunked_prefill_enabled"),
             "chunked_prefill_enabled");
  config.policy = ToString(GetMapValue(value, "policy"), "policy");
  if (const auto* field = FindMapValue(value, "batch_time_feature_set")) {
    config.batch_time_feature_set =
        ToString(*field, "batch_time_feature_set");
  }
  return config;
}

static SchedulerKVCacheSnapshotNative ParseKVConfig(const MsgpackValue& value) {
  RequireKind(value, MsgpackValue::Kind::Map, "kv_cache_config");
  SchedulerKVCacheSnapshotNative kv;
  kv.num_gpu_blocks =
      ToInt(GetMapValue(value, "num_gpu_blocks"), "num_gpu_blocks");
  kv.block_size = ToInt(GetMapValue(value, "block_size"), "block_size");
  const auto& groups_value = GetMapValue(value, "kv_cache_groups");
  RequireKind(groups_value, MsgpackValue::Kind::Array, "kv_cache_groups");
  for (const auto& entry : groups_value.array_value) {
    kv.kv_cache_groups.emplace_back(ParseKVGroup(entry));
  }
  kv.kv_cache_usage =
      ToDouble(GetMapValue(value, "kv_cache_usage"), "kv_cache_usage");
  kv.kv_cache_total_blocks =
      ToInt(GetMapValue(value, "kv_cache_total_blocks"),
            "kv_cache_total_blocks");
  kv.kv_cache_free_blocks =
      ToInt(GetMapValue(value, "kv_cache_free_blocks"), "kv_cache_free_blocks");
  return kv;
}

static SchedulerParallelSnapshotNative ParseParallelConfig(
    const MsgpackValue& value) {
  RequireKind(value, MsgpackValue::Kind::Map, "parallel_config");
  SchedulerParallelSnapshotNative parallel;
  parallel.decode_context_parallel_size =
      ToInt(GetMapValue(value, "decode_context_parallel_size"),
            "decode_context_parallel_size");
  return parallel;
}

static InflightBatchSnapshotNative ParseInflightBatch(
    const MsgpackValue& value) {
  RequireKind(value, MsgpackValue::Kind::Map, "inflight_batch");
  InflightBatchSnapshotNative batch;
  batch.batch_prefill_tokens =
      ToInt(GetMapValue(value, "batch_prefill_tokens"), "batch_prefill_tokens");
  batch.batch_prefill_tokens_sq = ToInt(
      GetMapValue(value, "batch_prefill_tokens_sq"), "batch_prefill_tokens_sq");
  batch.batch_decode_tokens =
      ToInt(GetMapValue(value, "batch_decode_tokens"), "batch_decode_tokens");
  batch.batch_total_context_len = ToInt(
      GetMapValue(value, "batch_total_context_len"), "batch_total_context_len");
  batch.batch_sq_sum_context_len =
      ToInt(GetMapValue(value, "batch_sq_sum_context_len"),
            "batch_sq_sum_context_len");
  if (const auto* field =
          FindMapValue(value, "batch_prefill_x_processed_ctx_sum")) {
    batch.batch_prefill_x_processed_ctx_sum =
        ToInt(*field, "batch_prefill_x_processed_ctx_sum");
  }
  batch.projected_output_request_indices =
      ToIntVector(GetMapValue(value, "projected_output_request_indices"),
                  "projected_output_request_indices");
  return batch;
}

static RequestStateSnapshotNative ParseRequestSnapshot(
    const std::string& req_id, const MsgpackValue& value) {
  RequireKind(value, MsgpackValue::Kind::Map, "request");
  RequestStateSnapshotNative req;
  req.request_id = req_id;
  req.status = ToString(GetMapValue(value, "status"), "status");
  req.priority = ToInt(GetMapValue(value, "priority"), "priority");
  req.arrival_time =
      ToDouble(GetMapValue(value, "arrival_time"), "arrival_time");
  req.num_prompt_tokens =
      ToInt(GetMapValue(value, "num_prompt_tokens"), "num_prompt_tokens");
  req.num_computed_tokens =
      ToInt(GetMapValue(value, "num_computed_tokens"), "num_computed_tokens");
  req.num_output_target_tokens = ToInt(
      GetMapValue(value, "num_output_target_tokens"),
      "num_output_target_tokens");
  req.num_prompt_processed_tokens =
      ToInt(GetMapValue(value, "num_prompt_processed_tokens"),
            "num_prompt_processed_tokens");
  req.num_output_processed_tokens =
      ToInt(GetMapValue(value, "num_output_processed_tokens"),
            "num_output_processed_tokens");
  req.max_tokens = ToInt(GetMapValue(value, "max_tokens"), "max_tokens");
  req.num_preemptions =
      ToInt(GetMapValue(value, "num_preemptions"), "num_preemptions");
  req.num_cached_tokens =
      ToInt(GetMapValue(value, "num_cached_tokens"), "num_cached_tokens");
  req.is_long_prompt =
      ToBool(GetMapValue(value, "is_long_prompt"), "is_long_prompt");
  req.kv_block_counts =
      ToIntVector(GetMapValue(value, "kv_block_counts"), "kv_block_counts");
  return req;
}

static SchedulerStateSnapshotNative ParseSchedulerSnapshot(
    const MsgpackValue& value) {
  RequireKind(value, MsgpackValue::Kind::Map, "scheduler_snapshot");
  SchedulerStateSnapshotNative snapshot;
  snapshot.version = ToInt(GetMapValue(value, "version"), "version");
  snapshot.created_at =
    ToDouble(GetMapValue(value, "created_at"), "created_at");
  snapshot.num_running = ToInt(GetMapValue(value, "num_running"), "num_running");
  snapshot.num_waiting = ToInt(GetMapValue(value, "num_waiting"), "num_waiting");
  snapshot.running_request_ids =
      ToStringVector(GetMapValue(value, "running_request_ids"),
                     "running_request_ids");
  snapshot.waiting_request_ids =
      ToStringVector(GetMapValue(value, "waiting_request_ids"),
                     "waiting_request_ids");

  const auto& reqs = GetMapValue(value, "requests");
  RequireKind(reqs, MsgpackValue::Kind::Map, "requests");
  for (const auto& entry : reqs.map_value) {
    snapshot.requests.emplace(entry.first,
                              ParseRequestSnapshot(entry.first, entry.second));
  }

  snapshot.config = ParseConfig(GetMapValue(value, "config"));
  snapshot.kv_cache_config =
      ParseKVConfig(GetMapValue(value, "kv_cache_config"));
  snapshot.parallel_config =
      ParseParallelConfig(GetMapValue(value, "parallel_config"));
  if (const auto* field = FindMapValue(value, "resident_set_size")) {
    snapshot.resident_set_size = ToInt(*field, "resident_set_size");
  }
  if (const auto* field = FindMapValue(value, "waiting_set_size")) {
    snapshot.waiting_set_size = ToInt(*field, "waiting_set_size");
  }
  if (const auto* field =
          FindMapValue(value, "prefill_backlog_running_tokens")) {
    snapshot.prefill_backlog_running_tokens =
        ToInt(*field, "prefill_backlog_running_tokens");
  }
  if (const auto* field =
          FindMapValue(value, "prefill_backlog_running_sq_sum_tokens")) {
    snapshot.prefill_backlog_running_sq_sum_tokens =
        ToInt(*field, "prefill_backlog_running_sq_sum_tokens");
  }
  if (const auto* field =
          FindMapValue(value, "prefill_backlog_waiting_tokens")) {
    snapshot.prefill_backlog_waiting_tokens =
        ToInt(*field, "prefill_backlog_waiting_tokens");
  }
  if (const auto* field =
          FindMapValue(value, "prefill_backlog_waiting_sq_sum_tokens")) {
    snapshot.prefill_backlog_waiting_sq_sum_tokens =
        ToInt(*field, "prefill_backlog_waiting_sq_sum_tokens");
  }
  if (const auto* field =
          FindMapValue(value, "prefill_backlog_total_tokens")) {
    snapshot.prefill_backlog_total_tokens =
        ToInt(*field, "prefill_backlog_total_tokens");
  }
  if (const auto* field =
          FindMapValue(value, "prefill_backlog_total_sq_sum_tokens")) {
    snapshot.prefill_backlog_total_sq_sum_tokens =
        ToInt(*field, "prefill_backlog_total_sq_sum_tokens");
  }
  if (const auto* field =
          FindMapValue(value, "decode_backlog_total_tokens")) {
    snapshot.decode_backlog_total_tokens =
        ToInt(*field, "decode_backlog_total_tokens");
  }
  if (const auto* field =
          FindMapValue(value, "running_context_length_sum_snapshot")) {
    snapshot.running_context_length_sum_snapshot =
        ToInt(*field, "running_context_length_sum_snapshot");
  }
  if (const auto* field =
          FindMapValue(value, "running_context_length_sq_sum_snapshot")) {
    snapshot.running_context_length_sq_sum_snapshot =
        ToInt(*field, "running_context_length_sq_sum_snapshot");
  }
  if (const auto* field = FindMapValue(value, "decode_reserve_tokens")) {
    snapshot.decode_reserve_tokens = ToInt(*field, "decode_reserve_tokens");
  }
  if (const auto* field = FindMapValue(value, "inflight_batch");
      field != nullptr && field->kind != MsgpackValue::Kind::Null) {
    snapshot.inflight_batch = ParseInflightBatch(*field);
  }
  snapshot.build_latency_ms =
      ToDouble(GetMapValue(value, "build_latency_ms"), "build_latency_ms");
  return snapshot;
}

static py::list ToPyList(const std::vector<std::string>& values) {
  py::list result;
  for (const auto& value : values) {
    result.append(value);
  }
  return result;
}

static py::list ToPyIntList(const std::vector<int64_t>& values) {
  py::list result;
  for (const auto& value : values) {
    result.append(value);
  }
  return result;
}

static py::dict ToPyDict(const KVCacheGroupSpecNative& group) {
  py::dict dict;
  dict["layer_names"] = ToPyList(group.layer_names);
  py::dict spec;
  spec["block_size"] = group.kv_cache_spec.block_size;
  dict["kv_cache_spec"] = spec;
  return dict;
}

static py::dict ToPyDict(const SchedulerConfigSnapshotNative& config) {
  py::dict dict;
  dict["max_num_batched_tokens"] = config.max_num_batched_tokens;
  dict["max_num_seqs"] = config.max_num_seqs;
  dict["max_model_len"] = config.max_model_len;
  dict["long_prefill_token_threshold"] =
      config.long_prefill_token_threshold;
  dict["chunked_prefill_enabled"] = config.chunked_prefill_enabled;
  dict["policy"] = config.policy;
  dict["batch_time_feature_set"] = config.batch_time_feature_set;
  return dict;
}

static py::dict ToPyDict(const SchedulerKVCacheSnapshotNative& kv) {
  py::dict dict;
  dict["num_gpu_blocks"] = kv.num_gpu_blocks;
  dict["block_size"] = kv.block_size;
  py::list groups;
  for (const auto& group : kv.kv_cache_groups) {
    groups.append(ToPyDict(group));
  }
  dict["kv_cache_groups"] = groups;
  dict["kv_cache_usage"] = kv.kv_cache_usage;
  dict["kv_cache_total_blocks"] = kv.kv_cache_total_blocks;
  dict["kv_cache_free_blocks"] = kv.kv_cache_free_blocks;
  return dict;
}

static py::dict ToPyDict(const SchedulerParallelSnapshotNative& parallel) {
  py::dict dict;
  dict["decode_context_parallel_size"] = parallel.decode_context_parallel_size;
  return dict;
}

static py::dict ToPyDict(const InflightBatchSnapshotNative& batch) {
  py::dict dict;
  dict["batch_prefill_tokens"] = batch.batch_prefill_tokens;
  dict["batch_prefill_tokens_sq"] = batch.batch_prefill_tokens_sq;
  dict["batch_decode_tokens"] = batch.batch_decode_tokens;
  dict["batch_total_context_len"] = batch.batch_total_context_len;
  dict["batch_sq_sum_context_len"] = batch.batch_sq_sum_context_len;
  dict["batch_prefill_x_processed_ctx_sum"] =
      batch.batch_prefill_x_processed_ctx_sum;
  dict["projected_output_request_indices"] =
      ToPyIntList(batch.projected_output_request_indices);
  return dict;
}

static py::dict ToPyDict(const RequestStateSnapshotNative& req) {
  py::dict dict;
  dict["request_id"] = req.request_id;
  dict["status"] = req.status;
  dict["priority"] = req.priority;
  dict["arrival_time"] = req.arrival_time;
  dict["num_prompt_tokens"] = req.num_prompt_tokens;
  dict["num_computed_tokens"] = req.num_computed_tokens;
  dict["num_output_target_tokens"] = req.num_output_target_tokens;
  dict["num_prompt_processed_tokens"] = req.num_prompt_processed_tokens;
  dict["num_output_processed_tokens"] = req.num_output_processed_tokens;
  dict["max_tokens"] = req.max_tokens;
  dict["num_preemptions"] = req.num_preemptions;
  dict["num_cached_tokens"] = req.num_cached_tokens;
  dict["is_long_prompt"] = req.is_long_prompt;
  dict["kv_block_counts"] = ToPyIntList(req.kv_block_counts);
  return dict;
}

static py::dict ToPyDict(const SchedulerStateSnapshotNative& snapshot) {
  py::dict dict;
  dict["version"] = snapshot.version;
  dict["created_at"] = snapshot.created_at;
  dict["num_running"] = snapshot.num_running;
  dict["num_waiting"] = snapshot.num_waiting;
  dict["running_request_ids"] = ToPyList(snapshot.running_request_ids);
  dict["waiting_request_ids"] = ToPyList(snapshot.waiting_request_ids);
  py::dict requests;
  for (const auto& entry : snapshot.requests) {
    requests[py::str(entry.first)] = ToPyDict(entry.second);
  }
  dict["requests"] = requests;
  dict["config"] = ToPyDict(snapshot.config);
  dict["kv_cache_config"] = ToPyDict(snapshot.kv_cache_config);
  dict["parallel_config"] = ToPyDict(snapshot.parallel_config);
  dict["resident_set_size"] = snapshot.resident_set_size;
  dict["waiting_set_size"] = snapshot.waiting_set_size;
  dict["prefill_backlog_running_tokens"] =
      snapshot.prefill_backlog_running_tokens;
  dict["prefill_backlog_running_sq_sum_tokens"] =
      snapshot.prefill_backlog_running_sq_sum_tokens;
  dict["prefill_backlog_waiting_tokens"] =
      snapshot.prefill_backlog_waiting_tokens;
  dict["prefill_backlog_waiting_sq_sum_tokens"] =
      snapshot.prefill_backlog_waiting_sq_sum_tokens;
  dict["prefill_backlog_total_tokens"] = snapshot.prefill_backlog_total_tokens;
  dict["prefill_backlog_total_sq_sum_tokens"] =
      snapshot.prefill_backlog_total_sq_sum_tokens;
  dict["decode_backlog_total_tokens"] = snapshot.decode_backlog_total_tokens;
  dict["running_context_length_sum_snapshot"] =
      snapshot.running_context_length_sum_snapshot;
  dict["running_context_length_sq_sum_snapshot"] =
      snapshot.running_context_length_sq_sum_snapshot;
  dict["decode_reserve_tokens"] = snapshot.decode_reserve_tokens;
  if (snapshot.inflight_batch.has_value()) {
    dict["inflight_batch"] = ToPyDict(*snapshot.inflight_batch);
  } else {
    dict["inflight_batch"] = py::none();
  }
  dict["build_latency_ms"] = snapshot.build_latency_ms;
  return dict;
}

}  // namespace

// Placeholder worker that mirrors the Python surface without any logic.
class SchedulerSimulationWorkerStub {
 public:
  SchedulerSimulationWorkerStub(double interval_s,
                                double intercept,
                                double prefill_coeff,
                                double decode_coeff,
                                double sum_coeff,
                                double prefill_sq_coeff = 0.0,
                                double sum_sq_coeff = 0.0)
      : interval_s_(interval_s),
        intercept_(intercept),
        prefill_coeff_(prefill_coeff),
        decode_coeff_(decode_coeff),
        sum_coeff_(sum_coeff),
        prefill_sq_coeff_(prefill_sq_coeff),
        sum_sq_coeff_(sum_sq_coeff) {}

  ~SchedulerSimulationWorkerStub() { StopAllThreads(); }

  void start() { StartThread(); }
  void stop() { StopAllThreads(); }

  void update_snapshot(py::bytes snapshot_bytes) {
    std::string latest_snapshot_bytes = snapshot_bytes;
    MsgpackParser parser(latest_snapshot_bytes.data(),
                         latest_snapshot_bytes.size());
    auto parsed_snapshot =
        std::make_shared<SchedulerStateSnapshotNative>(
            ParseSchedulerSnapshot(parser.parse()));
    PublishParsedSnapshot(parsed_snapshot, std::move(latest_snapshot_bytes));
  }

  void start_snapshot_shm_watcher(const std::string& shm_name,
                                  int64_t expected_size_bytes = 0,
                                  int64_t poll_interval_ms =
                                      kDefaultSnapshotWatcherPollIntervalMs) {
    StartSnapshotWatcher(shm_name, expected_size_bytes, poll_interval_ms);
  }

  py::object latest_result() const { return latest_result_summary(); }

  py::object latest_snapshot() const {
    std::string snapshot_bytes;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!has_snapshot_) {
        return py::none();
      }
      snapshot_bytes = latest_snapshot_bytes_;
    }
    if (snapshot_bytes.empty()) {
      return py::none();
    }
    return py::bytes(snapshot_bytes);
  }

  py::object parsed_snapshot() const {
    std::shared_ptr<const SchedulerStateSnapshotNative> snapshot;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      snapshot = parsed_snapshot_;
    }
    if (!snapshot) {
      return py::none();
    }
    return ToPyDict(*snapshot);
  }

  py::object latest_parsed_snapshot_summary() const {
    std::shared_ptr<const SchedulerStateSnapshotNative> snapshot;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      snapshot = parsed_snapshot_;
    }
    if (!snapshot) {
      return py::none();
    }
    return py::make_tuple(snapshot->version, snapshot->created_at,
                          static_cast<int64_t>(snapshot->requests.size()),
                          snapshot->build_latency_ms);
  }

  py::object snapshot_summary_on_latest_snapshot(
      py::iterable pending_dispatches, int64_t minimum_snapshot_version,
      int64_t timeout_ms) {
    auto pending = ParsePendingDispatches(pending_dispatches);
    std::shared_ptr<const SchedulerStateSnapshotNative> snapshot;
    std::vector<std::string> observed;
    int64_t effective_num_requests = 0;
    int64_t pending_overlay_count = 0;
    int64_t pending_prefill_backlog_tokens = 0;
    int64_t pending_decode_backlog_tokens = 0;
    {
      py::gil_scoped_release release;
      snapshot = WaitForParsedSnapshot(minimum_snapshot_version, timeout_ms);
      if (snapshot) {
        effective_num_requests =
            static_cast<int64_t>(snapshot->requests.size());
        for (const auto& descriptor : pending) {
          if (snapshot->requests.find(descriptor.request_id) !=
              snapshot->requests.end()) {
            observed.push_back(descriptor.request_id);
          } else {
            ++effective_num_requests;
            ++pending_overlay_count;
            pending_prefill_backlog_tokens +=
                std::max<int64_t>(0, descriptor.prompt_tokens);
            pending_decode_backlog_tokens +=
                PendingDispatchOutputTarget(*snapshot, descriptor);
          }
        }
      }
    }
    if (!snapshot) {
      return py::none();
    }
    py::dict backlog;
    backlog["prefill_backlog_snapshot_tokens"] =
        snapshot->prefill_backlog_total_tokens;
    backlog["decode_backlog_snapshot_tokens"] =
        snapshot->decode_backlog_total_tokens;
    backlog["pending_prefill_backlog_tokens"] =
        pending_prefill_backlog_tokens;
    backlog["pending_decode_backlog_tokens"] =
        pending_decode_backlog_tokens;
    backlog["prefill_backlog_total_tokens"] =
        snapshot->prefill_backlog_total_tokens +
        pending_prefill_backlog_tokens;
    backlog["decode_backlog_total_tokens"] =
        snapshot->decode_backlog_total_tokens +
        pending_decode_backlog_tokens;
    backlog["pending_overlay_count"] = pending_overlay_count;
    backlog["decode_reserve_tokens"] = snapshot->decode_reserve_tokens;
    return py::make_tuple(snapshot->version, snapshot->created_at,
                          effective_num_requests, snapshot->build_latency_ms,
                          backlog, observed);
  }

  py::dict run_simulation_for_test(
      py::bytes snapshot_bytes,
      std::optional<int64_t> prompt_tokens = std::nullopt,
      std::optional<std::string> stop_mode = std::nullopt,
      py::iterable pending_dispatches = py::tuple(),
      std::optional<double> simulation_now = std::nullopt,
      double probe_ready_delay_ms = 0.0) const {
    std::string buffer = snapshot_bytes;
    auto pending = ParsePendingDispatches(pending_dispatches);
    MsgpackParser parser(buffer.data(), buffer.size());
    auto snapshot = ParseSchedulerSnapshot(parser.parse());
    try {
      auto parsed_stop_mode =
          ParseStopMode(stop_mode, prompt_tokens.has_value()
                                       ? SimulationStopModeNative::kPrefillDone
                                       : SimulationStopModeNative::kDrain);
      SimulationRunNative result;
      {
        py::gil_scoped_release release;
        result = RunSimulationNative(snapshot, intercept_, prefill_coeff_,
                                     prefill_sq_coeff_, decode_coeff_,
                                     sum_coeff_, sum_sq_coeff_, prompt_tokens,
                                     parsed_stop_mode, pending, simulation_now,
                                     probe_ready_delay_ms, true);
      }
      py::dict output = MetadataToPyDict(result.metadata);
      output.attr("update")(DiagnosticsToPyDict(result.diagnostics));
      output["effective_num_requests"] = result.effective_num_requests;
      output["observed_pending_request_ids"] =
          result.observed_pending_request_ids;
      return output;
    } catch (const std::exception& e) {
      throw std::runtime_error(std::string("Scheduler simulation failed: ") +
                               e.what());
    } catch (...) {
      throw std::runtime_error(
          "Scheduler simulation failed with an unknown error");
    }
  }

  py::object run_simulation_on_latest_snapshot(
      int64_t prompt_tokens, std::optional<std::string> stop_mode,
      py::iterable pending_dispatches, int64_t minimum_snapshot_version,
      int64_t timeout_ms, double probe_ready_delay_ms = 0.0) {
    if (prompt_tokens < 0) {
      throw std::runtime_error("prompt_tokens must be >= 0");
    }

    auto pending = ParsePendingDispatches(pending_dispatches);
    std::shared_ptr<const SchedulerStateSnapshotNative> snapshot;
    SimulationRunNative result;
    double simulation_timestamp = 0.0;
    double sim_latency_ms = 0.0;
    try {
      auto parsed_stop_mode =
          ParseStopMode(stop_mode, SimulationStopModeNative::kPrefillDone);
      {
        py::gil_scoped_release release;
        snapshot = WaitForParsedSnapshot(minimum_snapshot_version, timeout_ms);
        if (snapshot) {
          auto run_start = std::chrono::steady_clock::now();
          simulation_timestamp =
              std::chrono::duration<double>(run_start.time_since_epoch())
                  .count();
          result = RunSimulationNative(
              *snapshot, intercept_, prefill_coeff_, prefill_sq_coeff_,
              decode_coeff_, sum_coeff_, sum_sq_coeff_, prompt_tokens,
              parsed_stop_mode, pending, simulation_timestamp,
              probe_ready_delay_ms);
          auto run_end = std::chrono::steady_clock::now();
          sim_latency_ms =
              std::chrono::duration<double, std::milli>(run_end - run_start)
                  .count();
        }
      }
    } catch (const std::exception& e) {
      throw std::runtime_error(std::string("Scheduler simulation failed: ") +
                               e.what());
    } catch (...) {
      throw std::runtime_error(
          "Scheduler simulation failed with an unknown error");
    }
    if (!snapshot) {
      return py::none();
    }

    py::dict metadata_dict = MetadataToPyDict(result.metadata);
    return py::make_tuple(snapshot->version, snapshot->created_at,
                          simulation_timestamp, result.effective_num_requests,
                          snapshot->build_latency_ms, sim_latency_ms,
                          metadata_dict, result.observed_pending_request_ids);
  }

  void clear_latest_snapshot() {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_snapshot_bytes_.clear();
    has_snapshot_ = false;
    parsed_snapshot_.reset();
    pending_snapshot_.reset();
    pending_info_.reset();
  }
  void clear_latest_result() {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_outcome_.reset();
  }
  py::object latest_result_summary() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!latest_outcome_) {
      return py::none();
    }
    const auto& outcome = *latest_outcome_;
    py::dict metadata = MetadataToPyDict(outcome.metadata);
    return py::make_tuple(outcome.snapshot_version, outcome.snapshot_timestamp,
                          outcome.simulation_timestamp, outcome.num_requests,
                          outcome.snapshot_build_latency_ms,
                          outcome.simulation_latency_ms, metadata);
  }

 private:
  std::shared_ptr<const SchedulerStateSnapshotNative> WaitForParsedSnapshot(
      int64_t minimum_snapshot_version, int64_t timeout_ms) {
    if (minimum_snapshot_version < 0 || timeout_ms < 0) {
      throw std::runtime_error(
          "Snapshot version and timeout must be nonnegative");
    }
    std::unique_lock<std::mutex> lock(mutex_);
    auto ready = [&] {
      return parsed_snapshot_ != nullptr &&
             parsed_snapshot_->version >= minimum_snapshot_version;
    };
    if (!ready()) {
      if (minimum_snapshot_version == 0 && timeout_ms == 0) {
        return nullptr;
      }
      if (!cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), ready)) {
        throw std::runtime_error(
            "Timed out waiting for the parsed scheduler snapshot to catch up");
      }
    }
    return parsed_snapshot_;
  }

  struct PendingInfo {
    int64_t version = 0;
    double snapshot_timestamp = 0.0;
    int64_t num_requests = 0;
    double build_latency_ms = 0.0;
  };

  static PendingInfo BuildPendingInfo(
      const SchedulerStateSnapshotNative& snapshot) {
    PendingInfo info;
    info.version = snapshot.version;
    info.snapshot_timestamp = snapshot.created_at;
    info.num_requests = static_cast<int64_t>(snapshot.requests.size());
    info.build_latency_ms = snapshot.build_latency_ms;
    return info;
  }

  void PublishParsedSnapshot(
      std::shared_ptr<const SchedulerStateSnapshotNative> parsed_snapshot,
      std::string latest_snapshot_bytes) {
    PendingInfo info = BuildPendingInfo(*parsed_snapshot);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      latest_snapshot_bytes_ = std::move(latest_snapshot_bytes);
      has_snapshot_ = true;
      parsed_snapshot_ = std::move(parsed_snapshot);
      pending_snapshot_ = parsed_snapshot_;
      pending_info_ = info;
    }
    cv_.notify_all();
  }

  void StartThread() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (worker_started_) {
      return;
    }
    stop_flag_ = false;
    worker_thread_ =
        std::thread(&SchedulerSimulationWorkerStub::RunLoop, this);
    worker_started_ = true;
  }

  void StopSimulationThread() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!worker_started_) {
        return;
      }
      stop_flag_ = true;
    }
    cv_.notify_all();
    if (worker_thread_.joinable()) {
      worker_thread_.join();
    }
    std::lock_guard<std::mutex> lock(mutex_);
    worker_started_ = false;
    stop_flag_ = false;
  }

  void StartSnapshotWatcher(const std::string& shm_name,
                           int64_t expected_size_bytes,
                           int64_t poll_interval_ms) {
    const int64_t normalized_expected_size =
        std::max<int64_t>(0, expected_size_bytes);
    const int64_t normalized_poll_interval =
        std::max<int64_t>(1, poll_interval_ms);
    const std::string normalized_name = NormalizeSnapshotShmName(shm_name);

    bool restart_required = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (watcher_started_) {
        restart_required =
            watcher_shm_name_ != normalized_name ||
            watcher_expected_size_bytes_ !=
                static_cast<size_t>(normalized_expected_size) ||
            watcher_poll_interval_ms_ != normalized_poll_interval;
        if (!restart_required) {
          return;
        }
      }
    }
    if (restart_required) {
      StopSnapshotWatcher();
    }

    {
      std::lock_guard<std::mutex> lock(mutex_);
      watcher_stop_flag_ = false;
      watcher_shm_name_ = normalized_name;
      watcher_expected_size_bytes_ =
          static_cast<size_t>(normalized_expected_size);
      watcher_poll_interval_ms_ = normalized_poll_interval;
      watcher_thread_ = std::thread(
          &SchedulerSimulationWorkerStub::RunSnapshotWatcherLoop, this);
      watcher_started_ = true;
    }
  }

  void StopSnapshotWatcher() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!watcher_started_) {
        return;
      }
      watcher_stop_flag_ = true;
    }
    cv_.notify_all();
    if (watcher_thread_.joinable()) {
      watcher_thread_.join();
    }
    std::lock_guard<std::mutex> lock(mutex_);
    watcher_started_ = false;
    watcher_stop_flag_ = false;
    watcher_shm_name_.clear();
    watcher_expected_size_bytes_ = 0;
    watcher_poll_interval_ms_ = kDefaultSnapshotWatcherPollIntervalMs;
  }

  void StopAllThreads() {
    StopSnapshotWatcher();
    StopSimulationThread();
  }

  bool WaitForWatcherPollInterval(int64_t poll_interval_ms) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(
        lock, std::chrono::milliseconds(std::max<int64_t>(1, poll_interval_ms)),
        [&] { return watcher_stop_flag_; });
  }

  void RunSnapshotWatcherLoop() {
    std::optional<SnapshotShmMapping> mapping;
    uint64_t last_parsed_version = 0;
    bool has_parsed_version = false;
    while (true) {
      std::string shm_name;
      size_t expected_size_bytes = 0;
      int64_t poll_interval_ms = kDefaultSnapshotWatcherPollIntervalMs;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (watcher_stop_flag_) {
          break;
        }
        shm_name = watcher_shm_name_;
        expected_size_bytes = watcher_expected_size_bytes_;
        poll_interval_ms = watcher_poll_interval_ms_;
      }

      try {
        if (!mapping) {
          mapping = TryOpenSnapshotShmMapping(shm_name, expected_size_bytes);
          if (!mapping.has_value()) {
            if (WaitForWatcherPollInterval(poll_interval_ms)) {
              break;
            }
            continue;
          }
          has_parsed_version = false;
          last_parsed_version = 0;
        }

        std::optional<SnapshotShmHeaderNative> latest_header =
            ReadSnapshotHeaderFromMappedShm(mapping->ptr, mapping->size);
        if (!latest_header.has_value()) {
          if (WaitForWatcherPollInterval(poll_interval_ms)) {
            break;
          }
          continue;
        }
        if (latest_header->snapshot_version == 0) {
          if (WaitForWatcherPollInterval(poll_interval_ms)) {
            break;
          }
          continue;
        }

        if (has_parsed_version &&
            latest_header->snapshot_version == last_parsed_version) {
          if (WaitForWatcherPollInterval(poll_interval_ms)) {
            break;
          }
          continue;
        }

        SnapshotShmHeaderNative header;
        std::optional<std::string> payload = ReadSnapshotPayloadFromMappedShm(
            mapping->ptr, mapping->size, &header);
        if (!payload.has_value()) {
          if (WaitForWatcherPollInterval(poll_interval_ms)) {
            break;
          }
          continue;
        }
        if (header.snapshot_version == 0 || payload->empty()) {
          if (WaitForWatcherPollInterval(poll_interval_ms)) {
            break;
          }
          continue;
        }
        if (has_parsed_version && header.snapshot_version == last_parsed_version) {
          if (WaitForWatcherPollInterval(poll_interval_ms)) {
            break;
          }
          continue;
        }

        MsgpackParser parser(payload->data(), payload->size());
        auto parsed_snapshot =
            std::make_shared<SchedulerStateSnapshotNative>(
                ParseSchedulerSnapshot(parser.parse()));
        PublishParsedSnapshot(parsed_snapshot, std::move(*payload));
        last_parsed_version = header.snapshot_version;
        has_parsed_version = true;
        continue;
      } catch (const std::exception& e) {
        std::fprintf(stderr,
                     "[scheduler_sim] Snapshot watcher failed for %s: %s\n",
                     shm_name.c_str(), e.what());
        std::fflush(stderr);
        mapping.reset();
      } catch (...) {
        std::fprintf(
            stderr,
            "[scheduler_sim] Snapshot watcher failed for %s with an unknown error\n",
            shm_name.c_str());
        std::fflush(stderr);
        mapping.reset();
      }

      if (WaitForWatcherPollInterval(poll_interval_ms)) {
        break;
      }
    }
  }

  void RunLoop() {
    while (true) {
      std::shared_ptr<const SchedulerStateSnapshotNative> snapshot;
      PendingInfo info;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] {
          return stop_flag_ || static_cast<bool>(pending_snapshot_);
        });
        if (stop_flag_) {
          break;
        }
        snapshot = pending_snapshot_;
        pending_snapshot_.reset();
        info = pending_info_.value();
        pending_info_.reset();
      }

      auto run_start = std::chrono::steady_clock::now();
      double simulation_timestamp =
          std::chrono::duration<double>(run_start.time_since_epoch()).count();

      SimulationMetadataNative metadata;
      bool simulation_ok = true;
      try {
        metadata = RunSimulationNative(*snapshot, intercept_, prefill_coeff_,
                                       prefill_sq_coeff_, decode_coeff_,
                                       sum_coeff_, sum_sq_coeff_)
                       .metadata;
      } catch (const std::exception& e) {
        simulation_ok = false;
        std::fprintf(
            stderr,
            "[scheduler_sim] Simulation failed for snapshot v%lld: %s\n",
            static_cast<long long>(info.version), e.what());
        std::fflush(stderr);
      } catch (...) {
        simulation_ok = false;
        std::fprintf(stderr,
                     "[scheduler_sim] Simulation failed for snapshot v%lld "
                     "with an unknown error\n",
                     static_cast<long long>(info.version));
        std::fflush(stderr);
      }
      if (!simulation_ok) {
        continue;
      }
      auto run_end = std::chrono::steady_clock::now();
      double sim_latency_ms =
          std::chrono::duration<double, std::milli>(run_end - run_start)
              .count();

      SimulationOutcome outcome;
      outcome.snapshot_version = info.version;
      outcome.snapshot_timestamp = info.snapshot_timestamp;
      outcome.simulation_timestamp = simulation_timestamp;
      outcome.num_requests = info.num_requests;
      outcome.snapshot_build_latency_ms = info.build_latency_ms;
      outcome.simulation_latency_ms = sim_latency_ms;
      outcome.metadata = metadata;

      {
        std::lock_guard<std::mutex> lock(mutex_);
        latest_outcome_ = outcome;
      }
    }
  }

  double interval_s_;
  double intercept_;
  double prefill_coeff_;
  double decode_coeff_;
  double sum_coeff_;
  double prefill_sq_coeff_;
  double sum_sq_coeff_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  bool has_snapshot_ = false;
  std::string latest_snapshot_bytes_;
  std::shared_ptr<const SchedulerStateSnapshotNative> parsed_snapshot_;
  bool stop_flag_ = false;
  bool worker_started_ = false;
  std::thread worker_thread_;
  bool watcher_stop_flag_ = false;
  bool watcher_started_ = false;
  std::thread watcher_thread_;
  std::string watcher_shm_name_;
  size_t watcher_expected_size_bytes_ = 0;
  int64_t watcher_poll_interval_ms_ = kDefaultSnapshotWatcherPollIntervalMs;
  std::shared_ptr<const SchedulerStateSnapshotNative> pending_snapshot_;
  std::optional<PendingInfo> pending_info_;
  std::optional<SimulationOutcome> latest_outcome_;
};

}  // namespace vllm::scheduler_sim

PYBIND11_MODULE(_scheduler_sim, m) {
  py::class_<vllm::scheduler_sim::SchedulerSimulationWorkerStub>(
      m, "SchedulerSimulationWorker")
      .def(py::init<double, double, double, double, double, double, double>(),
           py::arg("interval_s"),
           py::arg("intercept"),
           py::arg("prefill_coeff"),
           py::arg("decode_coeff"),
           py::arg("sum_coeff"),
           py::arg("prefill_sq_coeff") = 0.0,
           py::arg("sum_sq_coeff") = 0.0)
      .def("start", &vllm::scheduler_sim::SchedulerSimulationWorkerStub::start)
      .def("stop", &vllm::scheduler_sim::SchedulerSimulationWorkerStub::stop)
      .def("update_snapshot",
           &vllm::scheduler_sim::SchedulerSimulationWorkerStub::update_snapshot,
           py::arg("snapshot_bytes"))
      .def("start_snapshot_shm_watcher",
           &vllm::scheduler_sim::SchedulerSimulationWorkerStub::
               start_snapshot_shm_watcher,
           py::arg("shm_name"),
           py::arg("expected_size_bytes") = 0,
           py::arg("poll_interval_ms") = 1)
      .def("latest_result",
           &vllm::scheduler_sim::SchedulerSimulationWorkerStub::latest_result)
      .def("latest_snapshot",
           &vllm::scheduler_sim::SchedulerSimulationWorkerStub::latest_snapshot)
      .def("parsed_snapshot",
           &vllm::scheduler_sim::SchedulerSimulationWorkerStub::parsed_snapshot)
      .def("latest_parsed_snapshot_summary",
           &vllm::scheduler_sim::SchedulerSimulationWorkerStub::
               latest_parsed_snapshot_summary)
      .def("snapshot_summary_on_latest_snapshot",
           &vllm::scheduler_sim::SchedulerSimulationWorkerStub::
               snapshot_summary_on_latest_snapshot,
           py::arg("pending_dispatches") = py::tuple(),
           py::arg("minimum_snapshot_version") = 0, py::arg("timeout_ms") = 0)
      .def("run_simulation_for_test",
           &vllm::scheduler_sim::SchedulerSimulationWorkerStub::
               run_simulation_for_test,
           py::arg("snapshot_bytes"), py::arg("prompt_tokens") = py::none(),
           py::arg("stop_mode") = py::none(),
           py::arg("pending_dispatches") = py::tuple(),
           py::arg("simulation_now") = py::none(),
           py::arg("probe_ready_delay_ms") = 0.0)
      .def("run_simulation_on_latest_snapshot",
           &vllm::scheduler_sim::SchedulerSimulationWorkerStub::
               run_simulation_on_latest_snapshot,
           py::arg("prompt_tokens"), py::arg("stop_mode") = py::none(),
           py::arg("pending_dispatches") = py::tuple(),
           py::arg("minimum_snapshot_version") = 0,
           py::arg("timeout_ms") = 0,
           py::arg("probe_ready_delay_ms") = 0.0)
      .def("latest_result_summary",
           &vllm::scheduler_sim::SchedulerSimulationWorkerStub::
               latest_result_summary)
      .def("clear_latest_snapshot",
           &vllm::scheduler_sim::SchedulerSimulationWorkerStub::
               clear_latest_snapshot)
      .def("clear_latest_result",
           &vllm::scheduler_sim::SchedulerSimulationWorkerStub::
               clear_latest_result);
}
