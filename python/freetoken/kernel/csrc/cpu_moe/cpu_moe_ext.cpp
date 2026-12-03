// CPU-compute MoE executor for the cpu and hybrid MoE strategies, and its Python binding.
//
// Decode ships activations to the CPU, computes the routed experts here (reading
// the pinned host expert banks at full RAM bandwidth), and ships the results back.
// One task (one MoE layer) is in flight at a time: submit() wakes the persistent worker
// pool, the pool runs pass 1 (gate_up) and pass 2 (down), and sync() waits for it.
// The GPU rings a doorbell to submit and waits on it to sync (GpuSync, gpu_sync.h), so the
// whole decode step stays in one CUDA graph; cudaLaunchHostFunc nodes are the fallback.
//
// Weight formats live in kernels/, one file each behind the MoeFormat interface (format.h).
// Compute is FP32-accumulate; the intermediate is stored bf16 to match the GPU decode path.

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <freetoken/hip_compat.h>
#include <torch/extension.h>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#define CPU_MOE_HAS_AFFINITY 1
#else
#define CPU_MOE_HAS_AFFINITY 0
#endif

#include "format.h"
#include "gpu_sync.h"
#include "gpu_sync_io.h"

namespace freetoken::cpu_moe {

std::unique_ptr<MoeFormat> make_bf16_format(const MoeParams& p, const FormatArgs& a);
std::unique_ptr<MoeFormat> make_nvfp4_format(const MoeParams& p, const FormatArgs& a);
std::unique_ptr<MoeFormat> make_mxfp4_format(const MoeParams& p, const FormatArgs& a);
std::unique_ptr<MoeFormat> make_ds_fp4_format(const MoeParams& p, const FormatArgs& a);
std::unique_ptr<MoeFormat> make_q4_0_format(const MoeParams& p, const FormatArgs& a);
std::unique_ptr<MoeFormat> make_fp8_block_format(const MoeParams& p, const FormatArgs& a);

namespace {

inline void pin_this_thread(int cpu) {
#if CPU_MOE_HAS_AFFINITY
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
  (void)cpu;
#endif
}

inline int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// True once the process's main thread has exited while other threads live on (a zombie leader).
// Nothing is left to serve, and spinning pool threads would otherwise burn their cores forever.
inline bool leader_gone() {
  char buf[512];
  FILE* f = std::fopen("/proc/self/stat", "r");
  if (f == nullptr) return false;
  const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
  std::fclose(f);
  buf[n] = 0;
  const char* p = std::strrchr(buf, ')');
  return p != nullptr && p[1] == ' ' && (p[2] == 'Z' || p[2] == 'X');
}

inline void cpu_relax() {
#if CPU_MOE_X86
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

constexpr int kMaxTopK = 64;

// One MoE layer on the first num_tokens rows of the pinned IO.
// It is also the doorbell word the GPU writes, a constant baked into each captured graph; num_tokens >= 1 keeps it nonzero, since 0 means no doorbell.
struct MoeTask {
  uint64_t layer : 32;
  uint64_t num_tokens : 32;
};
static_assert(sizeof(MoeTask) == sizeof(uint64_t), "MoeTask must pack into one 64-bit word");

inline uint64_t to_word(MoeTask t) {
  uint64_t w;
  std::memcpy(&w, &t, sizeof(w));
  return w;
}

inline MoeTask from_word(uint64_t w) {
  MoeTask t;
  std::memcpy(&t, &w, sizeof(t));
  return t;
}

// Every weight format this module serves, keyed by the name cpu_executor.py passes; weight_formats() exports the names.
const std::pair<const char*, std::unique_ptr<MoeFormat> (*)(const MoeParams&, const FormatArgs&)> kFormats[] = {
    {"bf16", make_bf16_format},     {"nvfp4", make_nvfp4_format}, {"mxfp4_triton", make_mxfp4_format},
    {"ds_fp4", make_ds_fp4_format}, {"q4_0", make_q4_0_format},   {"fp8_block", make_fp8_block_format},
};

std::unique_ptr<MoeFormat> make_format(const std::string& name, const MoeParams& p, const FormatArgs& a) {
  for (const auto& [n, make] : kFormats)
    if (name == n) return make(p, a);
  throw std::invalid_argument("unknown CPU MoE weight format " + name);
}

struct CpuMoeExecutor {
  // A host-function callback gets one pointer, so it carries the executor with the task.
  struct HostTask {
    CpuMoeExecutor* exec;
    MoeTask task;
  };

  const int num_layers, num_experts;
  const bool apply_on_input;
  MoeParams params;  // the format keeps a reference; declared before fmt
  std::unique_ptr<MoeFormat> fmt;
  bool preps_inter = false;
  bool rounds_routes = false;
  int n_iblk = 0, n_hblk = 0;  // kRowBlock blocks per intermediate row and per output row

  // Pinned IO shared by every layer and batch size (one task in flight): [max_tokens, H] x and y, [max_tokens, top_k] ids and w.
  const bf16_t* io_x;
  const int32_t* io_ids;
  const float* io_w;
  bf16_t* io_y;
  AlignedVector<bf16_t> g_scratch;   // [max_tokens * top_k * I] intermediate

  // Worker pool.
  int num_threads;
  std::vector<int> core_ids;          // worker tid -> logical CPU to pin to (may be empty)
  std::vector<std::thread> workers;
  std::mutex task_mtx;
  std::condition_variable task_cv;
  std::mutex sync_mtx;
  std::condition_variable sync_cv;

  // Straggler eviction. One worker whose core another process shares gets descheduled for a whole
  // timeslice (~3 ms) now and then, and every barrier waits for it. Each task records when the
  // workers arrive; a worker that is repeatedly late is taken out of the pool (the others claim its
  // items) and retried after a probation that doubles each time it is evicted again.
  struct alignas(64) Member {
    std::atomic<bool> active{true};
    std::atomic<int> stall_us{0};  // test hook: stand in for a descheduled worker
    std::atomic<int64_t> arr1{0}, arr2{0};  // arrival at the pass barrier / at the end of the task
    uint64_t join_gen = 0;  // generation an evicted worker rejoins after (written before `active`)
    int64_t strikes = 0 /* lost ns */, rejoin_ns = 0, probation_ms = 2000, last_rejoin_ns = 0;
  };
  // Tunable through FREETOKEN_CPU_MOE_LATE_NS / _EVICT_NS / _ALLOWANCE_SHIFT.
  int64_t kLateNs = 150'000;       // arriving this long after the median counts as lost time
  int64_t kEvictNs = 4'000'000;    // lost time a worker may bank before it is evicted
  int64_t kAllowanceShift = 5;     // each task forgives 1/32 of its length: a worker costing under ~3% of the pool is kept
  static constexpr int64_t kColdGapNs = 2'000'000;  // a task this long after the last one measures wake latency, not contention
  std::unique_ptr<Member[]> members;
  std::atomic<int> task_threads{0};  // workers taking part in the current task, fixed at submit
  std::atomic<int64_t> demotions{0};
  std::mutex inactive_mtx;
  std::condition_variable inactive_cv;
  bool evict_enabled = true;
  int64_t task_start_ns = 0, last_end_ns = 0;
  std::vector<int64_t> scratch1, scratch2;

  std::atomic<bool> stop{false};  // spinning workers read it without the lock
  uint64_t cur_gen = 0;
  MoeTask cur_task{};
  // Separate cache lines: idle workers poll `submitted` while busy workers hit p1_next/p2_next.
  alignas(64) std::atomic<uint64_t> submitted{0};
  alignas(64) std::atomic<uint64_t> completed{0};

  // Spin-then-park waits. Off unless the Python wrapper finds spare CPUs for the spinners.
  static constexpr auto kSpinWindow = std::chrono::milliseconds(50);
  std::atomic<bool> spin_wait{false};
  bool coord_pinned = false;

  // Work split of the current task.
  alignas(64) std::atomic<int64_t> p1_next{0};
  std::atomic<int64_t> p2_next{0};
  std::atomic<int64_t> prt_next{0};  // intermediate-row prep phase (prep_inter)
  int64_t p1_total = 0, p2_total = 0, prt_total = 0;
  // NUMA groups. With more than one, group g owns the g-th slice of every expert's intermediate rows (pass 1) and of every
  // output row (pass 2): its pages sit on its node and its threads run those blocks first, so the reads stay node-local and
  // every group has the same share of work whatever the routing. A thread whose own slice is done takes blocks of the others.
  struct alignas(64) GroupQueue {
    std::atomic<int64_t> p1_next{0}, p2_next{0};
    int64_t p1_total = 0, p2_total = 0;
    int ib0 = 0, nib = 0, hb0 = 0, nhb = 0;  // block ranges
  };
  int num_groups = 1;
  std::vector<int> thread_group;  // worker tid -> group
  std::unique_ptr<GroupQueue[]> gq;
  // K-split formats (fmt->splits_k()): every group runs every block over its slice of K; the partials are added afterwards.
  bool k_split = false;
  std::vector<float> kpart1, kpart2;  // [group][max_tokens * top_k][2I] gate/up dots, [group][max_tokens * top_k][H] down outputs
  alignas(64) std::atomic<int64_t> fin1_next{0};
  std::atomic<int64_t> fin2_next{0};
  std::atomic<int> done_count{0};
  std::atomic<int> bar_count{0};
  std::atomic<int> bar_sense{0};

  // ---- Flag-based GPU<->CPU handshake (replaces the per-layer cudaLaunchHostFunc pair) ----
  // The GPU rings the doorbell with a task word at submit; this coordinator thread busy-polls it, runs the task on the worker pool, and completes it, which the GPU waits on at sync.
  // This removes the ~2x30-50us host-func dispatch round trips per MoE layer per decode step that otherwise idle the GPU (~6 ms/step on a 75-layer model).
  std::unique_ptr<GpuSync> gpu_sync;
  std::unique_ptr<KernelIo> kernel_io;  // replaces the copies around the doorbell once enable_kernel_io() runs
  std::thread coord_thread;
  std::atomic<bool> coord_stop{false};
  // Inline coordinator: worker 0 polls the doorbell itself when it has nothing to do and the last worker of a doorbell task rings
  // done, so no thread or core is set aside for the handshake (a dedicated coordinator costs one worker per TP rank).
  std::atomic<bool> inline_coord{false};
  std::atomic<bool> doorbell_task{false};  // the task in flight came from the doorbell; its last worker answers it
  std::atomic<int64_t> flag_served{0};  // completed doorbells (tests, watchdog)
  std::map<uint64_t, HostTask> host_tasks;  // host-function userData, keyed by doorbell word (graph-stable)

  CpuMoeExecutor(int num_threads_, int num_layers_, int num_experts_, int top_k_,
                 int hidden_size, int inter_size, int max_tokens_, int activation_id,
                 int apply_router_weight_on_input, const std::string& weight_format,
                 std::map<std::string, uint64_t> banks, std::map<std::string, int64_t> options,
                 double swiglu_alpha_, double swiglu_limit_,
                 std::vector<int> core_ids_, uintptr_t x_ptr, uintptr_t ids_ptr, uintptr_t w_ptr,
                 uintptr_t y_ptr, std::vector<int> thread_groups_ = {})
      : num_layers(num_layers_),
        num_experts(num_experts_),
        apply_on_input(apply_router_weight_on_input != 0),
        params{top_k_, max_tokens_, hidden_size, inter_size, activation_id, static_cast<float>(swiglu_alpha_),
               static_cast<float>(swiglu_limit_)},
        io_x(reinterpret_cast<const bf16_t*>(x_ptr)),
        io_ids(reinterpret_cast<const int32_t*>(ids_ptr)),
        io_w(reinterpret_cast<const float*>(w_ptr)),
        io_y(reinterpret_cast<bf16_t*>(y_ptr)),
        num_threads(num_threads_ > 0 ? num_threads_ : 1),
        core_ids(std::move(core_ids_)) {
    if (params.top_k > kMaxTopK) throw std::invalid_argument("CPU MoE supports top_k <= " + std::to_string(kMaxTopK));
    fmt = make_format(weight_format, params, FormatArgs{weight_format, std::move(banks), std::move(options)});
    preps_inter = fmt->preps_inter();
    rounds_routes = fmt->rounds_routes();
    n_iblk = (params.I + kRowBlock - 1) / kRowBlock;
    n_hblk = (params.H + kRowBlock - 1) / kRowBlock;
    g_scratch.assign(static_cast<size_t>(params.max_tokens) * params.top_k * params.I, 0);
    if (!thread_groups_.empty()) {
      if (static_cast<int>(thread_groups_.size()) != num_threads) throw std::invalid_argument("thread_groups needs one entry per worker");
      num_groups = *std::max_element(thread_groups_.begin(), thread_groups_.end()) + 1;
      if (num_groups > 32) throw std::invalid_argument("CPU MoE supports at most 32 NUMA groups");
    }
    if (num_groups > 1) {
      thread_group = std::move(thread_groups_);
      gq = std::make_unique<GroupQueue[]>(num_groups);
      for (int g = 0; g < num_groups; ++g) {
        gq[g].ib0 = static_cast<int>(static_cast<int64_t>(g) * n_iblk / num_groups);
        gq[g].nib = static_cast<int>(static_cast<int64_t>(g + 1) * n_iblk / num_groups) - gq[g].ib0;
        gq[g].hb0 = static_cast<int>(static_cast<int64_t>(g) * n_hblk / num_groups);
        gq[g].nhb = static_cast<int>(static_cast<int64_t>(g + 1) * n_hblk / num_groups) - gq[g].hb0;
      }
      k_split = fmt->splits_k();
      if (k_split) {
        const size_t routes = static_cast<size_t>(params.max_tokens) * params.top_k;
        kpart1.assign(num_groups * routes * 2 * params.I, 0.0f);
        kpart2.assign(num_groups * routes * params.H, 0.0f);
      }
    }
    members = std::make_unique<Member[]>(num_threads);
    task_threads.store(num_threads);
    scratch1.resize(num_threads);
    scratch2.resize(num_threads);
    if (const char* e = std::getenv("FREETOKEN_CPU_MOE_EVICT")) evict_enabled = std::atoi(e) != 0;
    if (const char* e = std::getenv("FREETOKEN_CPU_MOE_LATE_NS")) kLateNs = std::atoll(e);
    if (const char* e = std::getenv("FREETOKEN_CPU_MOE_EVICT_NS")) kEvictNs = std::atoll(e);
    if (const char* e = std::getenv("FREETOKEN_CPU_MOE_ALLOWANCE_SHIFT")) kAllowanceShift = std::atoll(e);
    for (int t = 0; t < num_threads; ++t)
      workers.emplace_back([this, t] { worker_loop(t); });
  }

  void pin_self(int tid) {
    if (!core_ids.empty()) pin_this_thread(core_ids[tid % static_cast<int>(core_ids.size())]);
  }

  ~CpuMoeExecutor() {
    coord_stop.store(true);
    if (coord_thread.joinable()) coord_thread.join();
    {
      std::lock_guard<std::mutex> lk(task_mtx);
      stop = true;
    }
    task_cv.notify_all();
    {
      std::lock_guard<std::mutex> lk(inactive_mtx);
    }
    inactive_cv.notify_all();
    for (auto& th : workers)
      if (th.joinable()) th.join();
    // a replay caught mid-shutdown must not stall until the watchdog fires
    if (inline_coord.load() && gpu_sync) gpu_sync->cpu_done();
  }

  MoeTask task(int layer_id, int num_tokens) const {
    if (layer_id < 0 || layer_id >= num_layers || num_tokens < 1 || num_tokens > params.max_tokens)
      throw std::out_of_range("CPU MoE task (layer " + std::to_string(layer_id) + ", " +
                              std::to_string(num_tokens) + " tokens) is outside the executor's layers or IO");
    return MoeTask{static_cast<uint64_t>(layer_id), static_cast<uint64_t>(num_tokens)};
  }

  std::string isa_name() const { return fmt->isa_name(); }

  // Whether any route of the task names an expert; do_pass1 and do_pass2 skip the others.
  bool has_routes(const MoeTask& t) const {
    const int64_t n = static_cast<int64_t>(t.num_tokens) * params.top_k;
    for (int64_t i = 0; i < n; ++i)
      if (io_ids[i] >= 0 && io_ids[i] < num_experts) return true;
    return false;
  }

  void barrier(int& local_sense) {
    local_sense ^= 1;
    if (bar_count.fetch_add(1) + 1 == task_threads.load(std::memory_order_relaxed)) {
      bar_count.store(0);
      bar_sense.store(local_sense);
    } else {
      while (bar_sense.load() != local_sense) cpu_relax();
    }
  }

  // Pass 1 item p = one kRowBlock block of one (token, route)'s intermediate row.
  void do_pass1(const MoeTask& t, int64_t p) { do_pass1_item(t, p / n_iblk, p % n_iblk); }

  void do_pass1_item(const MoeTask& t, int64_t tk, int64_t ib) {
    const int top_k = params.top_k, H = params.H, I = params.I;
    const int k = static_cast<int>(tk % top_k);
    const int tok = static_cast<int>(tk / top_k);
    const int e = io_ids[static_cast<size_t>(tok) * top_k + k];
    if (e < 0 || e >= num_experts) return;
    const float w_in = apply_on_input ? io_w[static_cast<size_t>(tok) * top_k + k] : 1.0f;
    const int i0 = static_cast<int>(ib) * kRowBlock;
    const int i1 = std::min(I, i0 + kRowBlock);
    fmt->gate_up(static_cast<int>(t.layer), e, tok, i0, i1, io_x + (size_t)tok * H, w_in,
                 g_scratch.data() + ((size_t)tok * top_k + k) * I);
  }

  // Pass 2 item p = one kRowBlock block of one token's output row, summed over its routes.
  void do_pass2(const MoeTask& t, int64_t p) {
    const int top_k = params.top_k, H = params.H, I = params.I;
    const int64_t hb = p % n_hblk;
    const int tok = static_cast<int>(p / n_hblk);
    const int h0 = static_cast<int>(hb) * kRowBlock;
    const int h1 = std::min(H, h0 + kRowBlock);
    DownRoute routes[kMaxTopK];
    float w_out[kMaxTopK];
    int n = 0;
    for (int k = 0; k < top_k; ++k) {
      const int e = io_ids[static_cast<size_t>(tok) * top_k + k];
      if (e < 0 || e >= num_experts) continue;
      const size_t r = (size_t)tok * top_k + k;
      routes[n] = {e, static_cast<int64_t>(r), g_scratch.data() + r * I};
      w_out[n] = apply_on_input ? 1.0f : io_w[r];
      ++n;
    }
    float part[kMaxTopK * kRowBlock];
    if (n > 0) fmt->down(static_cast<int>(t.layer), h0, h1, routes, n, part);
    bf16_t* y_row = io_y + (size_t)tok * H;
    for (int h = h0; h < h1; ++h) {
      float acc = 0.0f;
      for (int j = 0; j < n; ++j) {
        const float v = part[j * kRowBlock + h - h0] * w_out[j];
        acc += rounds_routes ? bf16_to_f32(f32_to_bf16(v)) : v;
      }
      y_row[h] = f32_to_bf16(acc);
    }
  }

  // Resets the group queues for a task of `nt` tokens; runs in submit, before the workers wake.
  void plan_groups(int nt) {
    for (int g = 0; g < num_groups; ++g) {
      gq[g].p1_next.store(0, std::memory_order_relaxed);
      gq[g].p2_next.store(0, std::memory_order_relaxed);
      gq[g].p1_total = static_cast<int64_t>(nt) * params.top_k * (k_split ? n_iblk : gq[g].nib);
      gq[g].p2_total = static_cast<int64_t>(nt) * (k_split ? n_hblk : gq[g].nhb);
    }
    fin1_next.store(0, std::memory_order_relaxed);
    fin2_next.store(0, std::memory_order_relaxed);
  }

  // K-split pass 1, partial: group g's slice of K for block ib of route r, into kpart1[g].
  void do_pass1_k(const MoeTask& t, int g, int64_t r, int64_t ib) {
    const int top_k = params.top_k, H = params.H;
    const int e = io_ids[r];
    if (e < 0 || e >= num_experts) return;
    const int i0 = static_cast<int>(ib) * kRowBlock, i1 = std::min(params.I, i0 + kRowBlock);
    const size_t routes = static_cast<size_t>(params.max_tokens) * top_k;
    float* out = kpart1.data() + (g * routes + r) * 2 * params.I + 2 * i0;
    fmt->gate_up_partial(static_cast<int>(t.layer), e, i0, i1, io_x + (size_t)(r / top_k) * H, g, num_groups, out);
  }

  // K-split pass 1, finish: add the groups' dots, then bias and activation into the intermediate row.
  void do_pass1_fin(const MoeTask& t, int64_t r, int64_t ib) {
    const int top_k = params.top_k, I = params.I;
    const int e = io_ids[r];
    if (e < 0 || e >= num_experts) return;
    const int i0 = static_cast<int>(ib) * kRowBlock, i1 = std::min(I, i0 + kRowBlock);
    const size_t routes = static_cast<size_t>(params.max_tokens) * top_k;
    float sum[2 * kRowBlock];
    for (int c = 0; c < 2 * (i1 - i0); ++c) {
      float a = 0.0f;
      for (int g = 0; g < num_groups; ++g) a += kpart1[(g * routes + r) * 2 * I + 2 * i0 + c];
      sum[c] = a;
    }
    fmt->gate_up_finish(static_cast<int>(t.layer), e, i0, i1, sum, g_scratch.data() + r * I);
  }

  void token_routes(int tok, DownRoute* routes, float* w_out, int& n) const {
    const int top_k = params.top_k, I = params.I;
    n = 0;
    for (int k = 0; k < top_k; ++k) {
      const int e = io_ids[static_cast<size_t>(tok) * top_k + k];
      if (e < 0 || e >= num_experts) continue;
      const size_t r = (size_t)tok * top_k + k;
      routes[n] = {e, static_cast<int64_t>(r), g_scratch.data() + r * I};
      w_out[n] = apply_on_input ? 1.0f : io_w[r];
      ++n;
    }
  }

  // K-split pass 2, partial: group g's slice of the intermediate rows for block hb of token tok, per route, into kpart2[g].
  void do_pass2_k(const MoeTask& t, int g, int tok, int64_t hb) {
    DownRoute routes[kMaxTopK];
    float w_out[kMaxTopK], part[kMaxTopK * kRowBlock];
    int n;
    token_routes(tok, routes, w_out, n);
    if (n == 0) return;
    const int H = params.H, h0 = static_cast<int>(hb) * kRowBlock, h1 = std::min(H, h0 + kRowBlock);
    fmt->down_partial(static_cast<int>(t.layer), h0, h1, routes, n, g, num_groups, part);
    const size_t nroutes = static_cast<size_t>(params.max_tokens) * params.top_k;
    for (int j = 0; j < n; ++j)
      std::memcpy(kpart2.data() + (g * nroutes + routes[j].r) * H + h0, part + j * kRowBlock, sizeof(float) * (h1 - h0));
  }

  // K-split pass 2, finish: add the groups' outputs per route, then the same router-weighted sum as do_pass2.
  void do_pass2_fin(const MoeTask& t, int tok, int64_t hb) {
    DownRoute routes[kMaxTopK];
    float w_out[kMaxTopK], part[kMaxTopK * kRowBlock];
    int n;
    token_routes(tok, routes, w_out, n);
    const int H = params.H, h0 = static_cast<int>(hb) * kRowBlock, h1 = std::min(H, h0 + kRowBlock);
    const size_t nroutes = static_cast<size_t>(params.max_tokens) * params.top_k;
    for (int j = 0; j < n; ++j)
      for (int c = 0; c < h1 - h0; ++c) {
        float a = 0.0f;
        for (int g = 0; g < num_groups; ++g) a += kpart2[(g * nroutes + routes[j].r) * H + h0 + c];
        part[j * kRowBlock + c] = a;
      }
    if (n > 0) fmt->down_finish(static_cast<int>(t.layer), h0, h1, routes, n, part);
    bf16_t* y_row = io_y + (size_t)tok * H;
    for (int h = h0; h < h1; ++h) {
      float acc = 0.0f;
      for (int j = 0; j < n; ++j) {
        const float v = part[j * kRowBlock + h - h0] * w_out[j];
        acc += rounds_routes ? bf16_to_f32(f32_to_bf16(v)) : v;
      }
      y_row[h] = f32_to_bf16(acc);
    }
  }

  void run_task_body_k_split(const MoeTask& t, int tid) {
    int local_sense = 0;
    const int own = thread_group[tid];
    const int nt = static_cast<int>(t.num_tokens);
    for (int i = 0; i < num_groups; ++i) {
      const int g = (own + i) % num_groups;
      GroupQueue& q = gq[g];
      for (;;) {
        const int64_t p = q.p1_next.fetch_add(1, std::memory_order_relaxed);
        if (p >= q.p1_total) break;
        do_pass1_k(t, g, p / n_iblk, p % n_iblk);
      }
    }
    members[tid].arr1.store(now_ns(), std::memory_order_relaxed);
    barrier(local_sense);
    const int64_t fin1_total = static_cast<int64_t>(nt) * params.top_k * n_iblk;
    for (;;) {
      const int64_t p = fin1_next.fetch_add(1, std::memory_order_relaxed);
      if (p >= fin1_total) break;
      do_pass1_fin(t, p / n_iblk, p % n_iblk);
    }
    barrier(local_sense);
    for (int i = 0; i < num_groups; ++i) {
      const int g = (own + i) % num_groups;
      GroupQueue& q = gq[g];
      for (;;) {
        const int64_t p = q.p2_next.fetch_add(1, std::memory_order_relaxed);
        if (p >= q.p2_total) break;
        do_pass2_k(t, g, static_cast<int>(p / n_hblk), p % n_hblk);
      }
    }
    barrier(local_sense);
    const int64_t fin2_total = static_cast<int64_t>(nt) * n_hblk;
    for (;;) {
      const int64_t p = fin2_next.fetch_add(1, std::memory_order_relaxed);
      if (p >= fin2_total) break;
      do_pass2_fin(t, static_cast<int>(p / n_hblk), p % n_hblk);
    }
  }

  // The own group's slice first, then the others' (starting with the next one).
  void run_task_body_grouped(const MoeTask& t, int tid) {
    int local_sense = 0;
    const int own = thread_group[tid];
    for (int i = 0; i < num_groups; ++i) {
      GroupQueue& q = gq[(own + i) % num_groups];
      for (;;) {
        const int64_t p = q.p1_next.fetch_add(1, std::memory_order_relaxed);
        if (p >= q.p1_total) break;
        do_pass1_item(t, p / q.nib, q.ib0 + p % q.nib);
      }
    }
    members[tid].arr1.store(now_ns(), std::memory_order_relaxed);
    barrier(local_sense);
    if (preps_inter) {
      for (;;) {
        int64_t r = prt_next.fetch_add(1, std::memory_order_relaxed);
        if (r >= prt_total) break;
        fmt->prep_inter(r, g_scratch.data() + (size_t)r * params.I);
      }
      barrier(local_sense);
    }
    for (int i = 0; i < num_groups; ++i) {
      GroupQueue& q = gq[(own + i) % num_groups];
      for (;;) {
        const int64_t p = q.p2_next.fetch_add(1, std::memory_order_relaxed);
        if (p >= q.p2_total) break;
        do_pass2(t, (p / q.nhb) * n_hblk + q.hb0 + p % q.nhb);
      }
    }
  }

  void run_task_body(const MoeTask& t, int tid) {
    if (num_groups > 1) return k_split ? run_task_body_k_split(t, tid) : run_task_body_grouped(t, tid);
    int local_sense = 0;
    for (;;) {
      int64_t p = p1_next.fetch_add(1, std::memory_order_relaxed);
      if (p >= p1_total) break;
      do_pass1(t, p);
    }
    members[tid].arr1.store(now_ns(), std::memory_order_relaxed);
    barrier(local_sense);
    // Prepare the intermediate rows (per token,route) for the down GEMV, see prep_inter.
    // Needs all of pass1 done (a full row spans every iblk).
    if (preps_inter) {
      for (;;) {
        int64_t r = prt_next.fetch_add(1, std::memory_order_relaxed);
        if (r >= prt_total) break;
        fmt->prep_inter(r, g_scratch.data() + (size_t)r * params.I);
      }
      barrier(local_sense);
    }
    for (;;) {
      int64_t p = p2_next.fetch_add(1, std::memory_order_relaxed);
      if (p >= p2_total) break;
      do_pass2(t, p);
    }
  }

  // Tasks arrive once per MoE layer, sub-ms apart. Spinning skips a futex wakeup per worker per layer; parking after kSpinWindow keeps an idle server off the CPU.
  void worker_loop(int tid) {
    pin_self(tid);
    Member& me = members[tid];
    uint64_t my_gen = 0;
    using wclk = std::chrono::steady_clock;
    auto last_active = wclk::now();
    for (;;) {
      if (!me.active.load(std::memory_order_acquire)) {
        // Evicted: sleep until a probation ends. Not counted in task_threads, so no task waits for us.
        std::unique_lock<std::mutex> lk(inactive_mtx);
        while (!stop.load() && !me.active.load(std::memory_order_acquire)) {
          if (inactive_cv.wait_for(lk, std::chrono::seconds(1)) == std::cv_status::timeout && tid == 0 && leader_gone()) _exit(1);
        }
        if (stop.load()) return;
        my_gen = me.join_gen;
        last_active = wclk::now();
        continue;
      }
      const bool poller = tid == 0 && inline_coord.load(std::memory_order_acquire);
      uint64_t gen = submitted.load(std::memory_order_acquire);
      if (gen == my_gen && (poller || spin_wait.load(std::memory_order_relaxed))) {
        unsigned polls = 0;
        while (gen == my_gen) {
          cpu_relax();
          if (stop.load(std::memory_order_relaxed)) return;
          if (poller && poll_doorbell()) last_active = wclk::now();
          if ((++polls & 1023u) == 0 && wclk::now() - last_active > kSpinWindow) break;
          gen = submitted.load(std::memory_order_acquire);
        }
      }
      if (gen == my_gen) {
        std::unique_lock<std::mutex> lk(task_mtx);
        // Idle: a poller still looks at the doorbell, backing off from 100 us to 2 ms; the first layer after a long idle waits for that.
        auto doze = std::chrono::microseconds(100);
        while (!stop.load() && cur_gen == my_gen) {
          // re-read: the inline coordinator may be switched on while worker 0 is already parked here
          if (tid == 0 && inline_coord.load(std::memory_order_acquire)) {
            lk.unlock();
            const bool rang = poll_doorbell();
            lk.lock();
            if (rang) {
              last_active = wclk::now();
              doze = std::chrono::microseconds(100);
              continue;
            }
            task_cv.wait_for(lk, doze);
            doze = std::min(doze * 2, std::chrono::microseconds(2000));
            if (doze == std::chrono::microseconds(2000) && tid == 0 && leader_gone()) _exit(1);
          } else if (task_cv.wait_for(lk, std::chrono::seconds(1)) == std::cv_status::timeout && tid == 0 && leader_gone()) {
            _exit(1);
          }
        }
        if (stop.load()) return;
        gen = cur_gen;
      }
      my_gen = gen;
      // The eviction that precedes this generation happened before its release store, so it is visible here.
      if (!me.active.load(std::memory_order_acquire)) continue;
      // submit() writes cur_task before the release store to `submitted`.
      if (const int stall = me.stall_us.load(std::memory_order_relaxed)) {
        const int64_t until = now_ns() + static_cast<int64_t>(stall) * 1000;
        while (now_ns() < until) cpu_relax();
      }
      run_task_body(cur_task, tid);
      last_active = wclk::now();
      me.arr2.store(now_ns(), std::memory_order_relaxed);
      if (done_count.fetch_add(1) + 1 == task_threads.load(std::memory_order_relaxed)) {
        evaluate_stragglers();
        completed.store(my_gen, std::memory_order_release);
        if (doorbell_task.exchange(false, std::memory_order_acq_rel)) {
          gpu_sync->cpu_done();  // release: every worker's y stores are visible before the GPU sees done
          flag_served.fetch_add(1, std::memory_order_relaxed);
        }
        {
          std::lock_guard<std::mutex> lk(sync_mtx);
        }
        sync_cv.notify_all();
      }
    }
  }

  // Inline coordinator, worker 0 only: take a rung doorbell and start its task. A step with no CPU route is answered here without waking the pool.
  bool poll_doorbell() {
    const uint64_t word = gpu_sync->cpu_poll();
    if (word == 0) return false;
    const MoeTask t = from_word(word);
    if (has_routes(t)) {
      doorbell_task.store(true, std::memory_order_release);
      submit(t);
    } else {
      std::memset(io_y, 0, sizeof(bf16_t) * t.num_tokens * params.H);
      gpu_sync->cpu_done();
      flag_served.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
  }

  void start_inline_coordinator() {
    gpu_sync = std::make_unique<GpuSync>();
    coord_pinned = false;
    inline_coord.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(task_mtx);
    }
    task_cv.notify_all();  // worker 0 may be parked in a long wait
  }

  // Runs on the worker that finishes the task last, before the task is reported complete.
  void evaluate_stragglers() {
    const int64_t end = now_ns();
    const bool cold = task_start_ns - last_end_ns > kColdGapNs;
    last_end_ns = end;
    const int active = task_threads.load(std::memory_order_relaxed);
    if (!evict_enabled || cold || active < 3) return;
    int n = 0;
    for (int t = 0; t < num_threads; ++t) {
      if (!members[t].active.load(std::memory_order_relaxed)) continue;
      scratch1[n] = members[t].arr1.load(std::memory_order_relaxed);
      scratch2[n] = members[t].arr2.load(std::memory_order_relaxed);
      ++n;
    }
    auto median = [n](std::vector<int64_t>& v) {
      std::nth_element(v.begin(), v.begin() + n / 2, v.begin() + n);
      return v[n / 2];
    };
    const int64_t med1 = median(scratch1), med2 = median(scratch2);
    int worst = -1;
    int64_t worst_strikes = 0;
    const int64_t forgive = (end - task_start_ns) >> kAllowanceShift;
    for (int t = 0; t < num_threads; ++t) {
      Member& m = members[t];
      if (!m.active.load(std::memory_order_relaxed)) continue;
      const int64_t late = std::max(m.arr1.load(std::memory_order_relaxed) - med1, m.arr2.load(std::memory_order_relaxed) - med2);
      m.strikes = std::max<int64_t>(0, m.strikes + (late > kLateNs ? std::min<int64_t>(late - kLateNs, 10'000'000) : 0) - forgive);
      if (m.strikes >= kEvictNs && m.strikes > worst_strikes && !(t == 0 && inline_coord.load(std::memory_order_relaxed))) {
        worst = t;
        worst_strikes = m.strikes;
      }
    }
    if (worst < 0 || active <= std::max(2, num_threads / 2)) return;
    Member& m = members[worst];
    // evicted again soon after a retry: wait longer before the next one
    m.probation_ms = (end - m.last_rejoin_ns < 10'000'000'000LL) ? std::min<int64_t>(m.probation_ms * 2, 64'000) : 2000;
    m.rejoin_ns = end + m.probation_ms * 1'000'000LL;
    m.strikes = 0;
    m.active.store(false, std::memory_order_release);
    demotions.fetch_add(1, std::memory_order_relaxed);
  }

  void submit(MoeTask t) {
    const int num_tokens = static_cast<int>(t.num_tokens);
    p1_total = static_cast<int64_t>(num_tokens) * params.top_k * n_iblk;
    p2_total = static_cast<int64_t>(num_tokens) * n_hblk;
    prt_total = preps_inter ? static_cast<int64_t>(num_tokens) * params.top_k : 0;
    if (num_groups > 1) plan_groups(num_tokens);
    p1_next.store(0, std::memory_order_relaxed);
    p2_next.store(0, std::memory_order_relaxed);
    prt_next.store(0, std::memory_order_relaxed);
    done_count.store(0, std::memory_order_relaxed);
    bar_count.store(0, std::memory_order_relaxed);
    bar_sense.store(0, std::memory_order_relaxed);
    task_start_ns = now_ns();
    int in_task = 0;
    bool revived = false;
    for (int w = 0; w < num_threads; ++w) {
      Member& m = members[w];
      if (!m.active.load(std::memory_order_relaxed) && task_start_ns >= m.rejoin_ns) {
        m.join_gen = cur_gen;  // the generation before this task: it must take part in this one
        m.last_rejoin_ns = task_start_ns;
        m.active.store(true, std::memory_order_release);
        revived = true;
      }
      in_task += m.active.load(std::memory_order_relaxed) ? 1 : 0;
    }
    task_threads.store(in_task, std::memory_order_relaxed);
    if (revived) {
      {
        std::lock_guard<std::mutex> lk(inactive_mtx);
      }
      inactive_cv.notify_all();
    }
    // Prepare the per-token input once, up front.
    // Single-threaded: tiny for decode, and done before the workers are woken below.
    for (int tok = 0; tok < num_tokens; ++tok) fmt->prep_input(tok, io_x + (size_t)tok * params.H);
    {
      std::lock_guard<std::mutex> lk(task_mtx);
      cur_task = t;
      ++cur_gen;
      submitted.store(cur_gen, std::memory_order_release);
    }
    task_cv.notify_all();
  }

  // Only a coordinator on its own core may spin: host-func callbacks and eager calls share cores with the workers.
  void sync(bool spin = false) {
    const uint64_t target = submitted.load(std::memory_order_acquire);
    if (spin) {
      using sclk = std::chrono::steady_clock;
      const auto t0 = sclk::now();
      unsigned polls = 0;
      while (completed.load(std::memory_order_acquire) < target) {
        cpu_relax();
        if ((++polls & 1023u) == 0 && sclk::now() - t0 > kSpinWindow) break;
      }
      if (completed.load(std::memory_order_acquire) >= target) return;
    }
    std::unique_lock<std::mutex> lk(sync_mtx);
    sync_cv.wait(lk, [&] { return completed.load(std::memory_order_acquire) >= target; });
  }

  void submit_with_cuda_stream(uintptr_t stream, int layer_id, int num_tokens) {
    const MoeTask t = task(layer_id, num_tokens);
    HostTask& h = host_tasks.try_emplace(to_word(t), HostTask{this, t}).first->second;
    cudaLaunchHostFunc(reinterpret_cast<cudaStream_t>(stream), &CpuMoeExecutor::submit_cb, &h);
  }

  void sync_with_cuda_stream(uintptr_t stream) {
    cudaLaunchHostFunc(reinterpret_cast<cudaStream_t>(stream), &CpuMoeExecutor::sync_cb, this);
  }

  // Start the busy-poll coordinator over the doorbell. ``pin_core`` >= 0
  // pins the coordinator to that logical CPU (the worker auto-sizing reserves it), so its
  // polling never migrates onto / contends with a GEMV worker's core.
  void start_flag_coordinator(int pin_core) {
    gpu_sync = std::make_unique<GpuSync>();
    coord_stop.store(false);
    coord_pinned = CPU_MOE_HAS_AFFINITY && pin_core >= 0;
    coord_thread = std::thread([this, pin_core] {
      if (pin_core >= 0) pin_this_thread(pin_core);
      coordinator_loop();
    });
  }

  void flag_signal(uintptr_t stream, int layer_id, int num_tokens) {
    gpu_sync->gpu_submit(stream, to_word(task(layer_id, num_tokens)));
  }
  void flag_wait(uintptr_t stream) { gpu_sync->gpu_wait(stream); }
  void enable_kernel_io() {
    kernel_io = std::make_unique<KernelIo>(gpu_sync->ready_word(), gpu_sync->done_word(), io_x, io_ids, io_w, io_y, params.H,
                                           params.top_k);
  }
  void flag_publish(uintptr_t stream, uintptr_t x, uintptr_t ids, uintptr_t w, int layer_id, int num_tokens) {
    kernel_io->publish(stream, reinterpret_cast<const void*>(x), reinterpret_cast<const int32_t*>(ids),
                       reinterpret_cast<const float*>(w), num_tokens, to_word(task(layer_id, num_tokens)));
  }
  void flag_combine(uintptr_t stream, uintptr_t out, int num_tokens, bool accumulate) {
    kernel_io->combine(stream, reinterpret_cast<void*>(out), num_tokens, accumulate);
  }
  bool flag_pending() const { return gpu_sync && gpu_sync->pending(); }
  // Complete a doorbell the coordinator never answered so the stream can make progress.
  void poison_flag() {
    if (gpu_sync) gpu_sync->cpu_done();
  }

  void coordinator_loop() {
    // Idle backoff (edge-device friendliness): spin hot only while decode traffic is
    // flowing, with a TIME-based hot window (an iteration count varies 2-6x with pause
    // cost, so some configs dozed every token). 50 ms since the last
    // flag comfortably covers intra- and inter-token gaps -- including prefill bursts and
    // --moe-cpu-layers gaps -- so steady decode never
    // sleeps and keeps the ~us-level wakeup. Past it, i.e. the engine is actually idle,
    // escalate to timed sleeps capped at 2 ms: a dozing coordinator costs <0.1% of a
    // core instead of 100%, and the only price is a <=2 ms discovery delay on the FIRST
    // MoE layer after an idle period (irrelevant next to prefill). The clock is sampled
    // every 1024 empty polls (~0.1-1 ms) to keep the hot loop cheap.
    using coord_clock = std::chrono::steady_clock;
    constexpr auto kHotWindow = std::chrono::milliseconds(50);
    constexpr int64_t kSleepCapUs = 2000;
    auto last_active = coord_clock::now();
    unsigned empty_polls = 0;  // unsigned: the hot-phase ++ must not overflow into UB
    int64_t sleep_us = 100;
    bool dozing = false;
    unsigned doze_ticks = 0;
    while (!coord_stop.load(std::memory_order_relaxed)) {
      const uint64_t word = gpu_sync->cpu_poll();
      if (word != 0) {
        const MoeTask t = from_word(word);
        if (has_routes(t)) {
          submit(t);
          sync(coord_pinned && spin_wait.load(std::memory_order_relaxed));
        } else {
          // What the pool would write for a task without routes, minus its fork and join.
          std::memset(io_y, 0, sizeof(bf16_t) * t.num_tokens * params.H);
        }
        // Release: the workers' y stores are visible before the GPU sees done.
        gpu_sync->cpu_done();
        flag_served.fetch_add(1, std::memory_order_relaxed);
        last_active = coord_clock::now();
        empty_polls = 0;
        sleep_us = 100;
        dozing = false;
        continue;
      }
      // Hot phase: pause-spin, consulting the clock only every 1024 empty polls (the
      // amortization must gate the CLOCK, not the sleep -- gating the sleep decision
      // let 1023/1024 idle iterations hot-poll).
      // Doze phase: sleep on EVERY iteration until traffic returns; one wake-up scan
      // (~0.5 us) per 2 ms sleep is ~0.03% duty.
      if (!dozing) {
        if ((++empty_polls & 1023u) != 0 ||
            coord_clock::now() - last_active < kHotWindow) {
          cpu_relax();
          continue;
        }
        dozing = true;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
      sleep_us = std::min<int64_t>(sleep_us * 2, kSleepCapUs);
      if (sleep_us == kSleepCapUs && (++doze_ticks & 511u) == 0 && leader_gone()) _exit(1);
    }
    // Teardown: complete any in-flight wait so a replay caught mid-shutdown does not stall
    // until the watchdog fires. Runs before the destructor's join() returns, while the doorbell is still alive.
    gpu_sync->cpu_done();
  }

  // Eager (non-graph) path: run one task to completion on the pool.
  void run(int layer_id, int num_tokens) {
    submit(task(layer_id, num_tokens));
    sync();
  }

  static void CUDART_CB submit_cb(void* ud) {
    HostTask* h = reinterpret_cast<HostTask*>(ud);
    h->exec->submit(h->task);
  }
  static void CUDART_CB sync_cb(void* ud) { reinterpret_cast<CpuMoeExecutor*>(ud)->sync(); }
};

}  // namespace
}  // namespace freetoken::cpu_moe

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  using freetoken::cpu_moe::CpuMoeExecutor;
  using freetoken::cpu_moe::GpuSync;
  py::class_<CpuMoeExecutor>(m, "CpuMoeExecutor")
      .def(py::init<int, int, int, int, int, int, int, int, int, std::string,
                    std::map<std::string, uint64_t>, std::map<std::string, int64_t>,
                    double, double, std::vector<int>, uintptr_t, uintptr_t, uintptr_t, uintptr_t, std::vector<int>>(),
           py::arg("num_threads"), py::arg("num_layers"), py::arg("num_experts"),
           py::arg("top_k"), py::arg("hidden_size"), py::arg("inter_size"),
           py::arg("max_tokens"), py::arg("activation_id"),
           py::arg("apply_router_weight_on_input"), py::arg("weight_format"),
           py::arg("banks"), py::arg("options"), py::arg("swiglu_alpha"), py::arg("swiglu_limit"),
           py::arg("core_ids"), py::arg("x_ptr"), py::arg("ids_ptr"), py::arg("w_ptr"),
           py::arg("y_ptr"), py::arg("thread_groups") = std::vector<int>{})
      .def("num_groups", [](const CpuMoeExecutor& e) { return e.num_groups; })
      .def("submit_with_cuda_stream", &CpuMoeExecutor::submit_with_cuda_stream,
           py::arg("stream"), py::arg("layer_id"), py::arg("num_tokens"),
           py::call_guard<py::gil_scoped_release>())
      .def("sync_with_cuda_stream", &CpuMoeExecutor::sync_with_cuda_stream,
           py::arg("stream"), py::call_guard<py::gil_scoped_release>())
      .def("run", &CpuMoeExecutor::run, py::arg("layer_id"), py::arg("num_tokens"),
           py::call_guard<py::gil_scoped_release>())
      .def("flag_served", [](const CpuMoeExecutor& e) { return e.flag_served.load(); })
      .def("start_flag_coordinator", &CpuMoeExecutor::start_flag_coordinator, py::arg("pin_core"))
      .def("start_inline_coordinator", &CpuMoeExecutor::start_inline_coordinator)
      .def("inline_coordinator", [](const CpuMoeExecutor& e) { return e.inline_coord.load(); })
      .def("flag_signal", &CpuMoeExecutor::flag_signal, py::arg("stream"), py::arg("layer_id"),
           py::arg("num_tokens"))
      .def("flag_wait", &CpuMoeExecutor::flag_wait, py::arg("stream"))
      .def("flag_pending", &CpuMoeExecutor::flag_pending)
      .def("enable_kernel_io", &CpuMoeExecutor::enable_kernel_io)
      .def("flag_publish", &CpuMoeExecutor::flag_publish, py::arg("stream"), py::arg("x"), py::arg("ids"), py::arg("w"),
           py::arg("layer_id"), py::arg("num_tokens"))
      .def("flag_combine", &CpuMoeExecutor::flag_combine, py::arg("stream"), py::arg("out"), py::arg("num_tokens"),
           py::arg("accumulate"))
      .def("poison_flag", &CpuMoeExecutor::poison_flag)
      .def("isa_name", &CpuMoeExecutor::isa_name)
      .def("set_spin_wait",
           [](CpuMoeExecutor& e, bool v) { e.spin_wait.store(v, std::memory_order_relaxed); },
           py::arg("enabled"))
      .def("get_spin_wait", [](const CpuMoeExecutor& e) { return e.spin_wait.load(); })
      .def("active_threads",
           [](const CpuMoeExecutor& e) {
             int n = 0;
             for (int t = 0; t < e.num_threads; ++t) n += e.members[t].active.load() ? 1 : 0;
             return n;
           })
      .def("demotions", [](const CpuMoeExecutor& e) { return e.demotions.load(); })
      .def("set_evict", [](CpuMoeExecutor& e, bool v) { e.evict_enabled = v; }, py::arg("enabled"))
      .def("set_stall", [](CpuMoeExecutor& e, int tid, int us) { e.members[tid].stall_us.store(us); },
           py::arg("tid"), py::arg("us"));
  m.def("memops_probe", &GpuSync::probe, py::arg("stream"));
  m.def("kernel_io_probe", &freetoken::cpu_moe::KernelIo::probe, py::arg("stream"));
  m.def("host_func_capture_safe", &GpuSync::host_func_capture_safe);
  // ABI capability marker: the highest ActKind this build implements in the
  // GENERIC epilogue. CpuMoeExecutor.__init__ probes it before requesting an act
  // id the epilogue must handle -- a prebuilt .so from before ACT_SWIGLUOAI
  // accepts id 3 without error and silently computes the wrong activation
  // (act_apply falls through to gelu_tanh); the probe turns a stale extension
  // into a loud rebuild instruction instead of wrong model outputs.
  m.def("max_generic_act_id", []() { return static_cast<int>(freetoken::cpu_moe::ACT_SWIGLU_CLAMP); });
  m.def("weight_formats", []() {
    py::list names;
    for (const auto& f : freetoken::cpu_moe::kFormats) names.append(f.first);
    return names;
  });
}
